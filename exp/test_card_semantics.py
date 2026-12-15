from collections import Counter
from functools import partial
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import card_semantics as cards
from deck_pool import Deck
from export_native_policy import export, prepared_inputs
from multideck import deck_tokens
from test_distill_aux import DECKS as PAIRED_DECKS, damage_game
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import DECKS
import train_autostone as auto
import train_distill as distill


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    path = tmp_path / "catalog.json"
    monkeypatch.setattr(cards, "CATALOG", path)
    data = dict(meta="example", cards=[
        dict(id="a", text="<b>Draw</b> $2 cards.", tags=[[48, 1], [202, 5]]),
        dict(id="b", text="draw 2 cards", tags=[[48, 1], [202, 5]]),
        dict(id="c", text="", tags=[[202, 4]])],
        overlay=dict(sourceBuild="build", cards=[
            dict(id="a", snapshot=True, text="Ignored", tags=[[48, 8]]),
            dict(id="other", text="other cards", tags=[[48, 3]])]))
    path.write_text(json.dumps(data))
    return data


@pytest.mark.parametrize("mode", auto.CARD_INITS)
def test_public_bag_keeps_identity_scale_and_shared_random_stream(catalog, mode):
    original = tiny(5, 42, True)
    candidate = tiny(5, 42, True)
    rng = torch.get_rng_state()
    with (patch("torch.load", side_effect=AssertionError("unexpected weights")),
          patch("build_v82_embeddings.urlopen", side_effect=AssertionError("unexpected network"))):
        cards.initialize_cards(candidate, VOCAB, mode, 42)
    assert torch.equal(rng, torch.get_rng_state())
    for k, v in original.state_dict().items():
        if k != "sem_emb":
            assert torch.equal(v, candidate.state_dict()[k]), k
    x, y = original.sem_emb, candidate.sem_emb
    torch.testing.assert_close(y.norm(dim=1), x.norm(dim=1))
    assert torch.equal(x[[0, 4]], y[[0, 4]])
    assert torch.equal(x[3], y[3]) == (mode == "lexical")
    assert not torch.equal(x[1], y[1]) and not torch.equal(y[1], y[2])
    assert cards.features(catalog["cards"][0], mode) == cards.features(catalog["cards"][1], mode)
    catalog["overlay"]["cards"][0].update(tags=[[202, 1]], text="draw")
    catalog["cards"][0].update(name="other", dbf=7, refs=[[199, 10]])
    if mode == "stats":
        catalog["cards"][0]["text"] = "Unrelated change"
    else:
        catalog["cards"][0]["tags"] = [[48, 7]]
    catalog["cards"].reverse()
    cards.CATALOG.write_text(json.dumps(catalog))
    restored = tiny(5, 42, True)
    cards.initialize_cards(restored, dict(reversed(VOCAB.items())), mode, 42)
    assert torch.equal(restored.sem_emb, y)
    with pytest.raises(ValueError, match="No card features"):
        cards.initialize_cards(tiny(2, 42), {"unknown": 1}, mode, 42)


@pytest.mark.parametrize(("mode", "damage_history", "head"), [
    *((mode, None, "flat") for mode in auto.CARD_INITS),
    *(("lexical", history, head) for history in ("public_counts", "recent")
      for head in auto.ACTION_HEADS if head in ("flat", "query"))])
def test_public_card_training_resume_and_export(tmp_path, monkeypatch, catalog, mode, damage_history, head):
    monkeypatch.setattr(distill, "random_model", tiny)
    decks = PAIRED_DECKS if damage_history else DECKS
    monkeypatch.setattr("multideck.load_decks", lambda *_: decks)
    monkeypatch.setattr("export_native_policy.load_decks", lambda *_: decks)
    collector = tmp_path / "collector.pt"
    auto.save_checkpoint(collector, tiny(5, 9), VOCAB)
    assert "card_init" not in torch.load(collector, weights_only=True)["config"]
    shard = tmp_path / "rollout-0.jsonl"
    sample = damage_game() if damage_history else game()
    if not damage_history:
        sample["Steps"] *= 8
    shard.write_text("".join(json.dumps(dict(sample, Seed=s)) + "\n" for s in (1, 2, 10)))

    def run(*options):
        argv = ["train_distill.py", "--collector", str(collector), "--mask-hand-age", "--batch-games", "1",
                "--offline-dirs", str(tmp_path), *options]
        with patch.object(sys, "argv", argv):
            distill.main()

    def fit(name, *options):
        run("--student", "multideck", "--out", str(tmp_path / name), *options)
        return tmp_path / name / "final.pt"

    base = ["--token-init", "both", "--action-head", head, "--public-history", damage_history or "public_counts"]
    if damage_history:
        base.extend(["--aux-task", "damage"])
    opts = [*base, "--card-init", mode]
    other = "lexical" if mode == "stats" else "stats"
    fit("part", *opts, "--max-updates", "1")
    with pytest.raises(ValueError, match="Resume requires"):
        fit("part", *base, "--card-init", other, "--resume")
    old = cards.CATALOG.read_bytes()
    catalog["cards"][0].update(text="Heal", tags=[[48, 9]])
    cards.CATALOG.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="fixed public card vectors"):
        fit("part", *opts, "--resume")
    cards.CATALOG.write_bytes(old)
    full = fit("full", *opts)
    model, _ = auto.load_checkpoint(full, "cpu")
    resumed, _ = auto.load_checkpoint(fit("part", *opts, "--resume"), "cpu")
    torch.testing.assert_close(resumed.state_dict(), model.state_dict(), atol=0, rtol=0)
    assert model.config == resumed.config
    meta = dict(card_init=mode, card_seed=42, card_source="example/build/bag-v1")
    if damage_history:
        meta.update(action_head=head, public_history=damage_history, aux_task="damage", aux_weight=.1,
                    privileged_supervision=False)
    assert meta.items() <= model.config.variants().items()
    for line in (full.parent / "metrics.jsonl").read_text().splitlines():
        assert meta.items() <= json.loads(line).items()
    with pytest.raises(SystemExit):
        fit("bad", *opts, "--aux-task", "opponent-privileged")
    with pytest.raises(SystemExit):
        fit("bad", "--from-collector", "--card-init", mode)
    # 只凭检查点进行评估、导出和接续。不得重新提取特征或读取旧的初始化文件。
    monkeypatch.setattr(cards, "CATALOG", tmp_path / "absent")
    with pytest.raises(ValueError, match="card_init"):
        run("--evaluate", str(full), "--card-init", other)
    run("--evaluate", str(full), "--card-init", mode)
    with pytest.raises(ValueError, match="card initialization"):
        export(full, shard, tmp_path, device="cpu", expect_card_init="none")
    export(full, shard, tmp_path, device="cpu", expect_card_init=mode, expect_student="multideck",
           prepared=bool(damage_history), expect_aux_task="damage" if damage_history else "none")
    files = {"vocab.json": "", "prepared": ""}
    policy = torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=files)
    assert meta.items() <= json.loads(files["vocab.json"]).items()
    if damage_history:
        assert files["prepared"] == f"flat_v1 {damage_history}".encode()
        for method in (policy.forward, policy.values, policy.prepared_policy, policy.prepared_values):
            assert "aux_head" not in str(method.inlined_graph)
    auto.save_checkpoint(collector, model, VOCAB)
    updated, _ = auto.load_checkpoint(fit("next", "--from-collector", "--seed", "43"), "cpu")
    assert updated.config == model.config and torch.equal(updated.sem_emb, model.sem_emb)
    assert not torch.equal(updated.pol_head2.weight, model.pol_head2.weight)


def test_expand_matched_base_replays_the_multideck_random_stream(tmp_path, catalog, monkeypatch):
    monkeypatch.setattr(auto, "AutoConfig", partial(auto.AutoConfig, sem_dim=8, emb_dim=8, d_model=16,
                        n_heads=2, ffn_dim=32, state_layers=1, policy_hidden=16, value_hidden=16))
    base = distill.random_model(5, 42, match_c_init=True)
    deck = distill.random_model(5, 42, True)
    expanded = []
    for name, model in (("base", base), ("deck", deck)):
        cards.initialize_cards(model, VOCAB, "lexical", 42)
        path, out = tmp_path / f"{name}.pt", tmp_path / f"{name}-extra.pt"
        auto.save_checkpoint(path, model, VOCAB)
        cards.extend_checkpoint(path, out)
        loaded, _ = auto.load_checkpoint(out, "cpu")
        assert loaded.config.match_c_init == (name == "base")
        expanded.append(loaded.sem_emb)
    assert torch.equal(*expanded)


def initial_student(mode):
    cfg = tiny(5, 42, True, action_head="flat", public_history="public_counts").config
    torch.manual_seed(42)
    model = auto.AutoStoneNet(5, cfg).eval()
    model.sem_emb[1:].normal_(std=cfg.sem_dim ** -.5)
    if mode:
        cards.initialize_cards(model, VOCAB, mode, 42)
    return model


@pytest.mark.parametrize("mode", auto.CARD_INITS)
def test_missing_cards_have_distinct_ids_and_public_features(tmp_path, catalog, mode):
    catalog["cards"].extend([dict(id="x", text="Draw 2 cards", tags=[[48, 1]]),
                             dict(id="y", text="Heal", tags=[[48, 4]]),
                             dict(id="z", text="", tags=[[48, 0]])])
    cards.CATALOG.write_text(json.dumps(catalog))
    source, out = tmp_path / "student.pt", tmp_path / "extended.pt"
    original = initial_student(mode)
    with torch.no_grad():
        original.card_delta.weight[2].fill_(.37)
    auto.save_checkpoint(source, original, VOCAB, epoch=2)
    rng = torch.get_rng_state()
    with patch("build_v82_embeddings.urlopen", side_effect=AssertionError("unexpected network")):
        report = cards.extend_checkpoint(source, out)
    assert torch.equal(rng, torch.get_rng_state())
    assert report["added"] == 4 and report["random_only"] == int(mode == "lexical")
    model, vocab = auto.load_checkpoint(out, "cpu")
    model.eval()
    assert torch.load(out, weights_only=True)["epoch"] == 2
    assert vocab == VOCAB | {"other": 5, "x": 6, "y": 7, "z": 8}
    assert model.config.card_source == "example/build/bag-v1/append-v1/4"
    assert model.sem_emb[5:].unique(dim=0).size(0) == 4
    assert model.card_delta.weight[5:].count_nonzero() == 0
    for k, before in original.state_dict().items():
        after = model.state_dict()[k]
        assert torch.equal(before, after[:5] if k in ("sem_emb", "card_delta.weight") else after), k

    sample = game()
    step = sample["Steps"][0]

    def batch(ids, decks=DECKS):
        args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=decks)
        return auto.trajectory_batch([sample], ids, "cpu", args, config=model.config)[0][0]

    baseline = batch(VOCAB)
    torch.testing.assert_close(model(baseline), original(baseline), rtol=0, atol=0)
    play = step["Actions"][0]
    step["Actions"] = [dict(play, SourceTokenIdx=-1, SourceCardId=k) for k in ("x", "y")]
    assert prepared_inputs(batch(VOCAB), "public_counts")[0]["duplicate_counts"][0].tolist() == [2, 2]
    inputs = batch(vocab)
    assert prepared_inputs(inputs, "public_counts")[0]["duplicate_counts"][0].tolist() == [1, 1]
    logits = model(inputs)["policy_logits"][0]
    assert torch.isfinite(logits).all() and logits[0] != logits[1]
    # 对调两张新卡的公开特征，固定文档频率、旧词典、随机身份码和所有其余输入。
    x, y = catalog["cards"][-3:-1]
    field = "text" if mode == "lexical" else "tags"
    x[field], y[field] = y[field], x[field]
    cards.CATALOG.write_text(json.dumps(catalog))
    other = tmp_path / "swapped.pt"
    cards.extend_checkpoint(source, other)
    swapped, _ = auto.load_checkpoint(other, "cpu")
    assert torch.equal(model.sem_emb[:6], swapped.sem_emb[:6]) and torch.equal(model.sem_emb[8], swapped.sem_emb[8])
    assert not torch.equal(logits, swapped.eval()(inputs)["policy_logits"][0])
    deck = Deck(2, "MAGE", Counter(a=1, x=1, y=1), Counter({("x", "y"): 1}), Counter({("a", "z"): 1}))
    with pytest.raises(KeyError):
        deck_tokens(deck, VOCAB)
    decks = {"mine": deck_tokens(deck, vocab)}
    step["State"]["OwnDeck"] = [dict(Id="x", Count=1), dict(Id="z", Count=2)]
    step["State"]["Tokens"][0].update(CompIds=["y", "z"], CompRoles=[1, 2])
    expanded = batch(vocab, decks)
    assert expanded["start_cards"][0].tolist() == [[1, 1, 0, 1], [6, 1, 0, 1], [7, 1, 6, 2], [8, 1, 1, 3]]
    assert expanded["deck"][0].tolist() == [6, 8]
    assert expanded["tok_comp_ids"][0, 0].tolist() == [7, 8, 0, 0, 0, 0]
    model(expanded)["policy_logits"][0, 0].backward()
    assert model.card_delta.weight.grad[6:].abs().sum(1).gt(0).all()

    shard = tmp_path / "rollout-0.jsonl"
    sample["Steps"] *= 8
    shard.write_text(json.dumps(sample))
    with patch("export_native_policy.load_decks", return_value=decks):
        export(out, shard, tmp_path, device="cpu", prepared=True, expect_card_init=mode)
    info = {"vocab.json": "", "prepared": ""}
    torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=info)
    meta = json.loads(info["vocab.json"])
    assert info["prepared"] == b"flat_v1 public_counts"
    assert meta["vocab"] == vocab and meta["card_source"] == report["card_source"]
    with pytest.raises(ValueError, match="already covers"):
        cards.extend_checkpoint(out, tmp_path / "again.pt")


def test_extension_rejects_incompatible_sources_without_overwrite(tmp_path, catalog):
    original, out = tmp_path / "student.pt", tmp_path / "extra.pt"
    for student, extra, message in [(initial_student(None), {}, "stats or lexical"),
                                    (initial_student("stats"), {"optimizer": {}}, "final student"),
                                    (initial_student("lexical"), {"unknown_card_id_start": 3}, "final student")]:
        auto.save_checkpoint(original, student, VOCAB, **extra)
        with pytest.raises(ValueError, match=message):
            cards.extend_checkpoint(original, out)
    model = initial_student("lexical")
    auto.save_checkpoint(original, model, VOCAB)
    with pytest.raises(FileExistsError):
        cards.extend_checkpoint(original, original)
    loaded, stored = auto.load_checkpoint(original, "cpu")
    assert stored == VOCAB
    torch.testing.assert_close(model.state_dict(), loaded.state_dict(), rtol=0, atol=0)
    cards.CATALOG.write_text(json.dumps(dict(catalog, meta="different-build")))
    with pytest.raises(ValueError, match="source differs"):
        cards.extend_checkpoint(original, out)
    catalog["cards"][0]["text"] = "Spell"
    cards.CATALOG.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="fixed public card vectors"):
        cards.extend_checkpoint(original, out)
    assert not out.exists()

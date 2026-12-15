import json
import sys
from unittest.mock import patch

import pytest
import torch

import card_semantics as cards
from export_native_policy import export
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


@pytest.mark.parametrize("mode", auto.CARD_INITS)
def test_public_card_training_resume_and_export(tmp_path, monkeypatch, catalog, mode):
    monkeypatch.setattr(distill, "random_model", tiny)
    monkeypatch.setattr("multideck.load_decks", lambda *_: DECKS)
    monkeypatch.setattr("export_native_policy.load_decks", lambda *_: DECKS)
    collector = tmp_path / "collector.pt"
    auto.save_checkpoint(collector, tiny(5, 9), VOCAB)
    assert "card_init" not in torch.load(collector, weights_only=True)["config"]
    shard = tmp_path / "rollout-0.jsonl"
    sample = game()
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

    base = ["--token-init", "both", "--action-head", "flat", "--public-history", "public_counts"]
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
    export(full, shard, tmp_path, device="cpu", expect_card_init=mode, expect_student="multideck")
    files = {"vocab.json": ""}
    torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=files)
    assert meta.items() <= json.loads(files["vocab.json"]).items()
    auto.save_checkpoint(collector, model, VOCAB)
    updated, _ = auto.load_checkpoint(fit("next", "--from-collector", "--seed", "43"), "cpu")
    assert updated.config == model.config and torch.equal(updated.sem_emb, model.sem_emb)
    assert not torch.equal(updated.pol_head2.weight, model.pol_head2.weight)

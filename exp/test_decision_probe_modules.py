"""readquery 离线逐项诊断。只使用合成公开输入与缩宽权重。"""

from collections import Counter
from copy import deepcopy
import json

import pytest
import torch

from decision_probe_modules import ModuleProbe, initial_model, main, masked_main_inputs
from deck_pool import Deck
from distill_data import data_files, file_stamp
from distill_probe import DistillProbe
from test_decision_probe_transfer import rollout
from test_distill_resume import tiny
from test_train_distill import VOCAB
import train_autostone as auto
from transfer_deck_init import initialize_deck_readout
from transfer_v4 import initialize


DECKS = {"other": ((3, 1, 0, 1),), "mine": ((2, 2, 0, 1),)}


def game():
    g = rollout()
    first = g["Steps"][0]
    first["Actions"].append(deepcopy(first["Actions"][0]))
    first["SearchQ"].append(-12.)
    first["SearchVisits"].append(0)
    return g


def models():
    full = tiny(5, 42, True, action_head="query", public_history="recent")
    base = tiny(5, 43)
    base.sem_emb.copy_(full.sem_emb)
    return dict(full=(full, VOCAB, DECKS), collector=(tiny(5, 41), VOCAB, {}), base=(base, VOCAB, {}))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@torch.no_grad()
def test_main_embedding_control_keeps_valid_rows_counts_related_cards_and_dynamic_inputs(device):
    model = models()["full"][0].to(device).eval()
    model.unknown_card_id_start = 4
    cards = torch.tensor([[[1, 1, 0, 1], [2, 2, 0, 1], [3, 1, 1, 2], [2, 1, 1, 3],
                           [4, 1, 0, 1], [0, 0, 0, 0]]], device=device)
    batch = dict(start_cards=cards, start_rows=cards.new_tensor([0]), deck=cards.new_tensor([[1, 2]]),
                 deck_counts=torch.tensor([[2., 1.]], device=device))
    original = cards.clone()
    memory, mask = model.encode_starting_decks(cards)
    control = masked_main_inputs(model, batch)
    assert torch.equal(cards, original) and "start_cards" not in control
    assert all(control[k] is batch[k] for k in ("start_rows", "deck", "deck_counts"))
    assert torch.equal(mask, control["start_mask"]) and mask.tolist() == [[True] * 5 + [False] * 2]
    assert not torch.equal(memory, control["start_memory"])
    changed = cards.clone()
    changed[0, :2, 0] = cards.new_tensor([2, 1])
    same = masked_main_inputs(model, dict(batch, start_cards=changed))
    assert torch.equal(same["start_memory"], control["start_memory"])
    for row, col, value in ((0, 1, 2), (2, 0, 2), (2, 2, 2), (3, 0, 3), (3, 2, 2)):
        changed = cards.clone()
        changed[0, row, col] = value
        other = masked_main_inputs(model, dict(batch, start_cards=changed))
        assert not torch.equal(other["start_memory"], control["start_memory"])
    assert torch.equal(model.encode_starting_decks(cards)[0], memory)


def test_paired_readouts_recover_existing_probe_without_touching_teacher_or_weights():
    spec = models()
    student = spec["full"][0]
    before = deepcopy(student.state_dict())
    probe = ModuleProbe(spec, mask_main_embeddings=True)
    reference = DistillProbe(spec, mask_hand_age=True)
    for g in (game(), dict(game(), Seed=3, Winner=1)):
        probe.add(g)
        reference.add(g)
    report, expected = probe.report(), reference.report()["models"]
    assert report["rows"] == 4 and report["duplicate_rows"] == 2
    assert report["timed_states"] == 6 and report["states"] == 12
    cases, parts = report["cases"], report["path_delta_kl"]
    for name in spec:
        for metric in ("top1", "kl"):
            assert cases[name][metric] == pytest.approx(expected[name][metric])
    for name in ("empty_start", "no_main_embeddings", "empty_remaining", "empty_prefix", "no_recent", "no_query"):
        item = cases[name]
        assert item["kl_from_full"] > 0 and item["forward_us_per_state"] > 0
        assert item["gained"] - item["lost"] == pytest.approx(4 * item["delta_top1"]["mean"])
        assert item["delta_kl"]["ci95"] is not None
    rest = cases["empty_start"]["delta_kl_vs_no_main_embeddings"]
    assert rest["ci95"] is not None
    assert rest["mean"] + cases["no_main_embeddings"]["delta_kl"]["mean"] == pytest.approx(
        cases["empty_start"]["delta_kl"]["mean"])
    assert cases["full"]["values"] == cases["no_query"]["values"]
    assert cases["empty_prefix"]["values"]["opening"] == cases["full"]["values"]["opening"]
    assert sum(parts[k]["mean"] for k in ("learned", "duplicate_split", "backbone")) == pytest.approx(
        parts["total"]["mean"])
    assert student.config.action_head == "query" and student.config.public_history == "recent"
    torch.testing.assert_close(before, student.state_dict(), rtol=0, atol=0)


def test_ignored_metadata_is_inert_and_wrong_cursors_are_rejected():
    g, spec = game(), models()

    def report():
        p = ModuleProbe(spec, mask_main_embeddings=True)
        p.add(g)
        return p.report()

    before = report()
    for step in g["Steps"]:
        step.update(OppHandIds=["a"], OppDeckCounts=[], RootValueLogit=5.)
        step["State"]["Dense128"] = [1.] + [0.] * 83 + [8.] * 5
    for seat in (1, 2):
        for event in g[f"EventsSeat{seat}"]:
            event.update(SourceCardId="c", TargetCardId="s", TargetSide=4, TurnStep=9, Delta6=[7.] * 6)
    assert report() == before
    g["Steps"][0]["EventCursor"] += 1
    with pytest.raises(ValueError, match="cursor"):
        report()
    with pytest.raises(ValueError, match="vocabulary"):
        ModuleProbe(dict(spec, collector=(spec["collector"][0], dict(VOCAB, b=3, c=2), {})))
    with pytest.raises(ValueError, match="readquery"):
        ModuleProbe(dict(spec, full=spec["base"]))


def test_flips_use_legal_order_and_masked_target_is_frozen(monkeypatch):
    probe = ModuleProbe(models())
    invalid = False

    def predict(net, batch):
        assert not (batch.keys() & auto.PRIVATE_FIELDS.keys())
        mask = batch["act_mask"]
        logits = torch.zeros_like(mask, dtype=torch.float32)
        if net is probe.nets["no_query"]:
            logits[:, 1] = 1.
        if invalid:
            logits[3, 2] = 10.
        else:
            logits.masked_fill_(~mask, -torch.inf)
        return dict(policy_logits=logits, value_logit=torch.zeros(len(mask)))

    monkeypatch.setattr("decision_probe.predict", predict)
    probe.add(game())
    case = probe.report()["cases"]["no_query"]
    assert case["flips"] == 2 and case["gained"] == case["lost"] == 1
    assert case["flip_rate"] == dict(mean=1., ci95=None)
    assert case["values"]["opening"]["auc"] is None
    invalid = True
    with pytest.raises(ValueError, match="padding"):
        probe.add(game())


@pytest.mark.parametrize("center", [False, True])
def test_cli_reconstructs_transfer_counts_duplicate_actions_and_never_decodes_held(tmp_path, monkeypatch, capsys, center):
    root, student, base = tmp_path / "data", tmp_path / "query", tmp_path / "base"
    root.mkdir()
    prior, held, index = tmp_path / "prior.pt", tmp_path / "held.json", tmp_path / "data.pt"
    auto.save_checkpoint(prior, tiny(5, 41), VOCAB)
    full = initialize(prior, VOCAB, 42, True, action_head="query", public_history="recent")
    initialize_deck_readout(full, center_main_role=center)
    old = initialize(prior, VOCAB, 42, False)
    plan = dict(First=10, Decks=[dict(Label=k, Code=c) for k, c in zip(DECKS, ("c", "bb"))],
                Pairs=[[0, 1]] * 11)
    (root / "plan.json").write_text(json.dumps(plan))
    monkeypatch.setattr("deck_pool.decode_deck", lambda code: Deck(2, "MAGE", Counter(code), Counter(), Counter()))
    held.write_text("[20]")
    splits = [[], [], []]
    with (root / "rollout-0.jsonl").open("wb") as stream:
        for s in range(10, 21):
            for seat in (1, 2):
                splits[2 if s == 20 else int(s == 10)].append((0, stream.tell(), s))
                row = dict(game(), Seat=seat, Seed=s, Winner=seat, GroupId=0)
                stream.write((json.dumps(row) if s == 10 else "not validation").encode() + b"\n")
    source = dict(files=data_files([root])[1], held=[20], mask_hand_age=True, eot=(True, 3), dense_dim=128)
    torch.save(dict(source=source, splits=splits), index)
    for path, name, model in ((student, "multideck", full), (base, "base", old)):
        common = dict(seed=42, lr=3e-6, student=name, from_v3=True)
        if name == "multideck":
            common["deck_readout_init"] = True
            if center:
                common["center_main_role"] = True
        settings = dict(common, epochs=1, batch_games=4, initial_weights=file_stamp(prior),
                        collector=file_stamp(prior), source=source)
        auto.save_checkpoint(path / "resume.pt", model, VOCAB, settings=settings,
                             history=[dict(train_games=18, step=0), dict(step=5, search_policy_steps=36)])
        auto.save_checkpoint(path / "final.pt", model, VOCAB, epoch=1, step=5, **common)
    args = ["--run", student, "--offline-dirs", root, "--collector", prior, "--data-index", index]
    with pytest.raises(ValueError, match="holdout"):
        main(list(map(str, args)))
    args = list(map(str, [*args, "--holdout-seeds", held]))
    main(args + ["--initial-from", str(prior), "--mask-main-embeddings"])
    data = json.loads(capsys.readouterr().out)
    assert data["step"] == 0 and "holdout" not in data and data["validation"]["games"] == 2
    assert data.get("center_main_role", False) == center
    cases = data["validation"]["cases"]
    for key in ("empty_start", "no_main_embeddings", "empty_prefix", "no_recent", "no_query", "v3_split"):
        assert cases[key]["kl_from_full"] == 0 and cases[key]["flips"] == 0
    assert cases["empty_remaining"]["kl_from_full"] > 0
    assert cases["collector"]["kl"] == cases["v3_path"]["kl"] != cases["full"]["kl"]
    main(args + ["--base-run", str(base)])
    data = json.loads(capsys.readouterr().out)
    assert "no_main_embeddings" not in data["validation"]["cases"]
    assert data["step"] == 5 and data["validation"]["path_delta_kl"]["backbone"]["mean"] == 0.
    with pytest.raises(ValueError, match="initialization"):
        main(args + ["--initial-from", str(index)])
    with pytest.raises(ValueError, match="matched"):
        main(args + ["--base-run", str(student)])
    full.dense_mean.add_(.3)
    with pytest.raises(ValueError, match="normalization"):
        initial_model(prior, 42, full, VOCAB)

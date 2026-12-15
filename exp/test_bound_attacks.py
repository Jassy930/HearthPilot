"""攻击限幅只影响学生自己的七列输入和对应训练统计。"""

from functools import partial
import json
import sys
from unittest.mock import patch

import pytest
import torch

from distill_curve import curves, read_run
from export_native_policy import export, prepared_inputs
from holdout_audit import verify_index
from test_distill_resume import tiny
from test_train_distill import VOCAB
from test_train_hand_age import sample
from test_v4 import DECKS
import train_autostone as auto
import train_distill as distill


COLS = [8, 9, 23, 29, 30, 31, 32]


@pytest.mark.parametrize("deck", [False, True])
def test_only_attacks_change_and_teacher_keeps_raw_input(deck):
    teacher = tiny(5, 42, deck)
    rng = torch.get_rng_state()
    student = tiny(5, 42, deck, bound_attacks=True)
    assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close(student.state_dict(), teacher.state_dict(), atol=0, rtol=0)
    raw = torch.tensor([0., 1., 11.4, 50., 429496740., -858993500.])[:, None].repeat(1, 128)
    original = raw.clone()
    expected = raw.clone()
    expected[:, COLS] = expected[:, COLS].clamp(-50, 50)
    assert torch.equal(student.normalized_dense(raw), expected)
    assert torch.equal(teacher.normalized_dense(raw), original)
    assert torch.equal(raw, original)


def test_bound_requires_random_init(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train", "--collector", "teacher", "--student", "multideck",
                        "--offline-dirs", "data", "--out", "run", "--from-collector", "--bound-attacks"])
    with pytest.raises(SystemExit):
        distill.main()
    assert "--bound-attacks requires random" in capsys.readouterr().err


def test_bound_stats_resume_curve_and_prepared_export(tmp_path, monkeypatch):
    monkeypatch.setattr(auto, "AutoConfig", partial(auto.AutoConfig, sem_dim=8, emb_dim=8, d_model=16,
                        n_heads=2, ffn_dim=32, state_layers=1, policy_hidden=16, value_hidden=16))
    ckpt, held, plan, shard = (tmp_path / name for name in ("teacher.pt", "held.json", "plan.json", "rollout-0.jsonl"))
    auto.save_checkpoint(ckpt, tiny(5, 43), VOCAB)
    assert "bound_attacks" not in torch.load(ckpt, weights_only=True)["config"]
    held.write_text("[2,20]")
    plan.write_text("{}")
    values = {5: 858993500, 1: 2, 3: 4, 10: 49, 2: 31, 20: 35}
    pairs = {s: ("mine", "mine") for s in values}
    with shard.open("w") as f:
        for seed, value in values.items():
            for seat in (1, 2):
                g = dict(sample(0.), Seed=seed, Seat=seat, GroupId=0, Primary="mine", Opponent="mine")
                for col in COLS:
                    g["Steps"][0]["State"]["Dense128"][col] = value
                print(json.dumps(g), file=f)

    def fit(name, bounded, *options):
        args = ["train", "--collector", str(ckpt), "--student", "multideck", "--offline-dirs", str(tmp_path),
                "--device", "cpu", "--batch-games", "3", "--mask-hand-age", "--action-head", "flat",
                "--token-init", "both", "--public-history", "public_counts", "--out", str(tmp_path / name),
                "--holdout-seeds", str(held), "--defer-holdout", "--data-index", str(tmp_path / f"{bounded}.pt")]
        if bounded:
            args.append("--bound-attacks")
        with patch.object(sys, "argv", [*args, *options]), patch("multideck.load_decks", return_value=DECKS):
            distill.main()

    targets = []
    original = auto.search_policy_target

    def record(prior, batch, *args):
        target = original(prior, batch, *args)
        targets.append((batch["dense"].clone(), prior["policy_logits"], prior["value_logit"], target))
        return target

    with patch.object(auto, "search_policy_target", record):
        fit("base", False)
        expected_targets, targets = targets, []
        fit("full", True)
    assert any(raw[:, 8].max() > 1e6 for raw, *_ in targets)
    torch.testing.assert_close(targets, expected_targets, atol=0, rtol=0)
    with pytest.raises(ValueError, match="fresh data index"):
        fit("wrong", True, "--data-index", str(tmp_path / "False.pt"))
    fit("part", True, "--max-updates", "1")
    with pytest.raises(ValueError, match="fresh data index"):
        fit("wrong", False, "--data-index", str(tmp_path / "True.pt"))
    with pytest.raises(ValueError, match="Resume requires"):
        fit("part", False, "--resume")
    fit("part", True, "--resume")
    index = tmp_path / "True.pt"
    verify_index([plan], pairs, {2, 20}, index, bound_attacks=True)
    with pytest.raises(ValueError, match="preprocessing"):
        verify_index([plan], pairs, {2, 20}, index)
    data = torch.load(index, weights_only=True)
    old = torch.load(tmp_path / "False.pt", weights_only=True)
    assert data["splits"] == old["splits"] and old["std"][8] > 1e6
    assert data["source"] == dict(old["source"], bound_attacks=True)
    clipped = torch.tensor([50., 2., 4.], dtype=torch.float64)
    assert data["mean"][COLS].eq(clipped.mean().float()).all()
    assert data["std"][COLS].eq(clipped.std(correction=0).float()).all()
    path = tmp_path / "part/final.pt"
    net, _ = auto.load_checkpoint(path, "cpu")
    other, _ = auto.load_checkpoint(tmp_path / "full/final.pt", "cpu")
    torch.testing.assert_close(net.state_dict(), other.state_dict(), atol=0, rtol=0)
    assert net.config.bound_attacks and torch.equal(net.dense_mean, data["mean"])
    ordinary = net.normalized_dense(torch.tensor([0., .2])[:, None].expand(-1, 128)).bfloat16()
    assert (ordinary[1, COLS] > ordinary[0, COLS]).all()
    runs = {k: read_run(tmp_path / k) for k in ("base", "part")}
    report = curves(runs)
    assert report["models"]["part"]["bound_attacks"] and report["points"][-1]["step"] == 2
    del runs["part"][0]["bound_attacks"]
    with pytest.raises(ValueError, match="bound_attacks"):
        curves(runs)

    out = tmp_path / "export"
    with pytest.raises(ValueError, match="bound_attacks"):
        export(path, shard, out, device="cpu", expect_bound_attacks=False)
    with patch("export_native_policy.load_decks", return_value=DECKS):
        export(path, shard, out, device="cpu", expect_bound_attacks=True, prepared=True)
    meta = {"vocab.json": "", "preprocess": "", "prepared": ""}
    trace = torch.jit.load(str(out / "policy.pt"), _extra_files=meta)
    assert json.loads(meta["vocab.json"])["bound_attacks"]
    assert meta["preprocess"].split()[1] == b"deck_v2" and meta["prepared"] == b"flat_v1 public_counts"
    batch = torch.load(out / "batch-8.pt", weights_only=True)
    expected = batch.pop("expected")
    assert batch["dense"][0, 8] > 1e6
    with torch.jit.optimized_execution(False):
        for value in (858993500., 50.):
            batch["dense"][:4, COLS] = value
            policy, vals = prepared_inputs(batch, "public_counts")
            assert torch.equal(trace(batch), expected) and torch.equal(trace.values(batch), expected[:, :1])
            assert torch.equal(trace.prepared_policy(policy), expected)
            assert torch.equal(trace.prepared_values(vals), expected[:, :1])

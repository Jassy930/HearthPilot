"""单访终局监督只改变训练交叉熵，验证和原生推理仍使用原口径。"""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from distill_curve import curves, read_run
from export_native_policy import export
from test_distill_resume import tiny
from test_train_distill import VOCAB
from test_train_hand_age import sample
from test_v4 import DECKS
import train_autostone as auto
import train_distill as distill


def win(seed=1, *, winner=1, turns=1, visits=(0, 1), q=12.):
    game = dict(sample(0.), Seed=seed, Winner=winner, Turns=turns, Primary="mine", Opponent="mine")
    # 第一个决策没有访问，第二个才是可能符合条件的实选。另有开局、回合末两行。
    game["Steps"][0]["SearchVisits"] = [0, 0]
    game["Steps"][1].update(SearchVisits=list(visits), SearchQ=[12., q])
    return game


def test_target_keeps_unvisited_alternatives_and_original_distribution():
    games = [win(), win(winner=0), win(winner=2), win(turns=2), win(visits=(1, 0)),
             win(visits=(1, 1)), win(visits=(0, 2)), win(q=11.99), win(q=-12.)]
    args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, single_win_odds=2)
    step = games[0]["Steps"][1]
    step["Actions"] = [*step["Actions"], dict(step["Actions"][0], Position=1)]
    step.update(SearchVisits=[0, 1, 0], SearchQ=[12., 12., 12.])
    _, labels = auto.trajectory_batch(games, VOCAB, "cpu", args, config=tiny(5, 1).config)
    select = labels["has_search_q"]
    rows = labels["policy_rows"][select]
    assert len(rows) == len(games)
    target = torch.tensor([[.2, .3, .5]] + [[.4, .6, 0.]] * (len(rows) - 1))
    original = target.clone()
    adjusted = distill.single_win_target(target, labels, select, rows, 2)
    assert torch.equal(original, target) and torch.equal(adjusted[1:], target[1:])
    torch.testing.assert_close(adjusted[0], torch.tensor([.2, .6, .5]) / 1.3)
    torch.testing.assert_close(adjusted.sum(-1), torch.ones(len(rows)))
    with pytest.raises(ValueError, match="Invalid decision turn"):
        auto.trajectory_batch([win(turns=0)], VOCAB, "cpu", args, config=tiny(5, 1).config)


def test_only_policy_gradient_changes_not_value_or_reported_kl():
    teacher = tiny(5, 43).eval().requires_grad_(False)
    student = tiny(5, 42).eval()
    args = SimpleNamespace(device="cpu", bf16=False, in_turn_vf_weight=.25, turn0_weight=1.5)
    inputs, y = auto.trajectory_batch([win()], VOCAB, "cpu", args, config=student.config)
    out = student.forward_game_trajectory(*inputs)
    metrics, gradients = [], []
    with (patch.object(student, "forward_game_trajectory", return_value=out),
          patch.object(auto, "search_policy_target", return_value=torch.tensor([[.75, .25]])),
          patch.object(auto, "optimize") as optimize):
        for odds in (1, 2):
            args.single_win_odds = odds
            metrics.append(distill.update(student, teacher, None, inputs, y, args))
            outputs = out["policy_logits"], out["value_logit"]
            gradients.append(torch.autograd.grad(optimize.call_args.args[2], outputs, retain_graph=True))
    assert metrics[0] == metrics[1] and metrics[0][0] == 1
    assert torch.equal(gradients[0][1], gradients[1][1])
    delta = torch.zeros_like(out["policy_logits"])
    delta[y["policy_rows"][1]] = torch.tensor([.15, -.15])
    torch.testing.assert_close(gradients[1][0] - gradients[0][0], delta)


def test_single_win_resume_metrics_and_native_export(tmp_path, monkeypatch):
    ckpt, shard = tmp_path / "teacher.pt", tmp_path / "rollout-0.jsonl"
    auto.save_checkpoint(ckpt, tiny(5, 43), VOCAB)
    example = tmp_path / "sample.jsonl"
    games = [win(i) for i in (1, 2, 3, 4)]
    for game in games:
        # 补一条偏好另一动作的普通搜索。同向的梯度即使幅度不同，Adam 首步也可能完全相同。
        game["Steps"].append(dict(game["Steps"][1], ChosenIdx=0, SearchVisits=[1, 1], SearchQ=[.65, -.65]))
    example.write_text("".join(json.dumps(game) + "\n" for game in games))
    shard.write_text(example.read_text() + json.dumps(win(10)) + "\n")
    monkeypatch.setattr(distill, "random_model", tiny)
    monkeypatch.setattr("multideck.load_decks", lambda *_: DECKS)
    monkeypatch.setattr("export_native_policy.load_decks", lambda *_: DECKS)

    def fit(name, *options):
        argv = ["train", "--student", "multideck", "--collector", str(ckpt), "--offline-dirs", str(tmp_path),
                "--out", str(tmp_path / name), "--action-head", "flat", "--public-history", "recent",
                "--batch-games", "2", "--save-every", "1", "--mask-hand-age", *options]
        with patch.object(sys, "argv", argv):
            distill.main()

    option = ("--single-win-odds", "2")
    with pytest.raises(SystemExit, match="2"):
        fit("combined", *option, "--search-change-weight", "3")
    fit("control")
    fit("full", *option)
    fit("part", *option, "--max-updates", "1")
    with pytest.raises(ValueError, match="Resume requires"):
        fit("part", "--resume")
    fit("part", *option, "--resume")
    control, full, part = [torch.load(tmp_path / name / "resume.pt", weights_only=True)
                           for name in ("control", "full", "part")]
    assert full["settings"] == dict(control["settings"], single_win_odds=2)
    assert full["history"][0]["val_policy_kl"] == control["history"][0]["val_policy_kl"]
    assert full["history"][1]["train_policy_kl"] == control["history"][1]["train_policy_kl"]
    assert full["history"][-1]["search_policy_steps"] == 8
    assert not torch.equal(full["state_dict"]["pol_head2.weight"], control["state_dict"]["pol_head2.weight"])
    torch.testing.assert_close(full["state_dict"], part["state_dict"], atol=0, rtol=0)
    runs = {name: read_run(tmp_path / name, final_key="single_win_odds") for name in ("control", "part")}
    assert curves(runs, only_change="single_win_odds")["points"][-1]["step"] == 2
    path = tmp_path / "part/final.pt"
    saved = torch.load(path, weights_only=True)
    assert saved["single_win_odds"] == 2 and "single_win_odds" not in saved["config"]
    out = tmp_path / "export"
    export(path, example, out, device="cpu", expect_student="multideck", expect_public_history="recent")
    meta = {"vocab.json": "", "preprocess": ""}
    trace = torch.jit.load(str(out / "policy.pt"), _extra_files=meta)
    assert "single_win_odds" not in json.loads(meta["vocab.json"])
    assert meta["preprocess"].split()[1] == b"deck_v2"
    batch = torch.load(out / "batch-8.pt", weights_only=True)
    expected = batch.pop("expected")
    with torch.jit.optimized_execution(False):
        assert torch.equal(trace(batch), expected) and torch.equal(trace.values(batch), expected[:, :1])

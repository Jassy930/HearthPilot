"""原始轨迹、源端零值与旧权重的严格输入对照。"""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from export_native_policy import export
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
import run_exit_campaign
import train_autostone as auto
import train_distill as distill


def sample(age):
    g = game()
    state = g["Steps"][0]["State"]
    state["Dense128"] = [0.] * 128
    state["Dense128"][17] = 4
    state["Dense128"][83:90] = [2.] + [age] * 5 + [3.]
    g["EotSamples"] = [dict(Seat=1, State=state, Turn=1, EventCursor=3)]
    step = g["Steps"][0]
    step.update(SearchVisits=[1, 0], RootValueLogit=age * 10, OldValueProb=age, OldLogProb=0.)
    g["Steps"].append(dict(step, SearchVisits=[0, 0]))
    return g


def write_games(root, age):
    root.mkdir()
    path = root / "rollout-0.jsonl"
    path.write_text("".join(json.dumps(dict(sample(age), Seed=i)) + "\n" for i in (1, 2, 10, 20)))
    return path


@pytest.mark.parametrize("multideck", [False, True])
def test_before_normalization_and_raw_tensor_parity(tmp_path, multideck):
    old = tiny(5, 42, multideck).eval()
    old.dense_mean[84:89] = .5
    old.dense_std[84:89] = .25
    path = tmp_path / "old.pt"
    auto.save_checkpoint(path, old, VOCAB)
    assert "mask_hand_age" not in torch.load(path, weights_only=True)["config"]
    strict, _ = auto.load_checkpoint(path, "cpu", mask_hand_age=True)
    strict.eval()
    torch.testing.assert_close(old.state_dict(), strict.state_dict(), rtol=0, atol=0)
    args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks={"mine": ((1, 2, 0, 1),)},
                           gumbel_cvisit=10., gumbel_cscale=.5, q_norm="none", q_norm_eps=.01)
    g = sample(1.)
    inputs, targets = auto.trajectory_batch([g], VOCAB, "cpu", args, config=strict.config)
    raw, legacy = auto.trajectory_batch([g], VOCAB, "cpu", args, config=old.config)
    assert raw[0]["dense"][:, 84:89].eq(1).all()
    assert inputs[0]["dense"][:, 84:89].eq(0).all()
    assert inputs[0]["dense"][:, [17, 83, 89]].tolist() == [[4., 2., 3.]] * 4
    assert strict.normalized_dense(raw[0]["dense"])[:, 84:89].eq(-2).all()
    expected = old.forward_game_trajectory(*inputs)
    actual = strict.forward_game_trajectory(*raw)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(old(raw[0])["value_logit"], actual["value_logit"])
    assert raw[0]["dense"][:, 84:89].eq(1).all()
    mask = targets["has_search_q"]
    target = auto.search_policy_target(actual, inputs[0], targets, mask, args)
    assert not torch.equal(target, auto.search_policy_target(actual, inputs[0], legacy, mask, args))
    targets["root_v_logit"].fill_(-10)
    torch.testing.assert_close(auto.search_policy_target(actual, inputs[0], targets, mask, args), target,
                               rtol=0, atol=0)
    args.td_weight, args.lam_turn, args.mode, args.device = 1., .5, "exit", "cpu"
    logits = actual["value_logit"]
    expected_td = auto.value_ft_targets([g], targets, logits, args)
    assert not torch.equal(expected_td, auto.value_ft_targets([g], legacy, logits, args))
    torch.testing.assert_close(auto.prepare_online_targets([g], targets, args, [], {}, logits)[0], expected_td)
    auto.set_dense_stats(strict, [g, sample(0.)])
    assert strict.dense_mean[84:89].eq(0).all() and strict.dense_std[84:89].eq(1).all()
    assert strict.dense_mean[17] == 4


def test_exit_with_explicit_legacy_collector_and_anchor(tmp_path):
    path = tmp_path / "old.pt"
    auto.save_checkpoint(path, tiny(5, 14), VOCAB)
    original = auto.AutoStoneNet.forward_game_trajectory

    def check(model, batch, *args, **kwargs):
        assert model.config.mask_hand_age and not batch["dense"][:, 84:89].any()
        return original(model, batch, *args, **kwargs)

    def fit(age):
        folder = write_games(tmp_path / str(age), age).parent
        out = folder / "fit"
        argv = ["train_autostone.py", "exit", "--init", str(path), "--offline-pairs", f"{folder}={path}",
                "--anchor", str(path), "--out", str(out), "--no-omniscient-critic", "--mask-hand-age",
                "--device", "cpu", "--update-epochs", "1", "--history-mode", "none"]
        with patch.object(sys, "argv", argv), patch.object(auto.AutoStoneNet, "forward_game_trajectory", check):
            auto.main()
        model, _ = auto.load_checkpoint(out / "final.pt", "cpu")
        assert model.config.mask_hand_age
        return model.state_dict()

    torch.testing.assert_close(fit(1), fit(0), rtol=0, atol=0)
    assert not auto.load_checkpoint(path, "cpu")[0].config.mask_hand_age


def test_online_campaign_upgrades_both_slots_before_sampling(tmp_path):
    path = tmp_path / "old.pt"
    auto.save_checkpoint(path, tiny(5, 14), VOCAB)
    argv = ["run_exit_campaign.py", "--init", str(path), "--worker", str(path), "--device", "cpu",
            "--out", str(tmp_path / "out"), "--mask-hand-age", "--v6fast-weight", "0"]

    def stage(script, log, *options):
        assert script == "train_autostone.py"
        with patch.object(sys, "argv", [script, *map(str, options)]):
            auto.main()

    def before_sampling(args, learner, opponent):
        for checkpoint in (learner, opponent):
            assert auto.load_checkpoint(checkpoint, "cpu")[0].config.mask_hand_age
        raise RuntimeError("verified both slots")

    with (patch.object(sys, "argv", argv), patch.object(run_exit_campaign, "run_stage", stage),
          patch.object(auto, "gpu_server", before_sampling), pytest.raises(RuntimeError, match="verified both slots")):
        run_exit_campaign.main()
    assert not auto.load_checkpoint(path, "cpu")[0].config.mask_hand_age


def test_distill_index_resume_evaluation_inherit_mask(tmp_path):
    path = tmp_path / "old.pt"
    auto.save_checkpoint(path, tiny(5, 10), VOCAB)
    data = write_games(tmp_path / "data", .75).parent
    index = tmp_path / "index.pt"
    out = tmp_path / "fit"
    train = ["--student", "base", "--out", str(out), "--batch-games", "1"]
    original = auto.AutoStoneNet.forward_game_trajectory

    def check(model, batch, *args, **kwargs):
        assert model.config.mask_hand_age and not batch["dense"][:, 84:89].any()
        return original(model, batch, *args, **kwargs)

    def run(*options):
        argv = ["train_distill.py", "--offline-dirs", str(data), "--collector", str(path),
                "--data-index", str(index), *options]
        with (patch.object(sys, "argv", argv), patch.object(distill, "random_model", tiny),
              patch.object(auto.AutoStoneNet, "forward_game_trajectory", check)):
            distill.main()

    run(*train, "--mask-hand-age", "--max-updates", "1")
    with pytest.raises(ValueError, match="fresh data index"):
        run(*train, "--resume")
    run(*train, "--mask-hand-age", "--resume")
    run("--evaluate", str(out / "final.pt"))
    assert all(json.loads(row)["mask_hand_age"] for row in (out / "metrics.jsonl").read_text().splitlines())


@pytest.mark.parametrize("multideck", [False, True])
def test_frozen_graph_masks_untrusted_dense(tmp_path, multideck):
    path, out = tmp_path / "old.pt", tmp_path / "export"
    auto.save_checkpoint(path, tiny(5, 3, multideck), VOCAB)
    shard = write_games(tmp_path / "data", 1.)
    with patch("export_native_policy.load_decks", return_value={"mine": ((1, 2, 0, 1),)}):
        export(path, shard, out, device="cpu", mask_hand_age=True)
    meta = {"vocab.json": ""}
    model = torch.jit.load(str(out / "policy.pt"), _extra_files=meta)
    assert json.loads(meta["vocab.json"])["mask_hand_age"]
    for n in (1, 8):
        batch = torch.load(out / f"batch-{n}.pt", weights_only=True)
        expected = batch.pop("expected")
        assert batch["dense"][:, 84:89].eq(0).all()
        batch["dense"][:, 84:89] = 1
        with torch.jit.optimized_execution(False):
            torch.testing.assert_close(model(batch), expected, rtol=0, atol=0)
            torch.testing.assert_close(model.values(batch), expected[:, :1], rtol=0, atol=0)
        assert batch["dense"][:, 84:89].eq(1).all()

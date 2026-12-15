"""扩展训练只改变读取成本，兼容教师与独立打包应产生同一目标。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import train_autostone as auto
from test_distill_resume import tiny
from test_train_distill import VOCAB
from test_train_hand_age import sample
from test_v4 import DECKS


@pytest.mark.parametrize("case", [
    "base", "deck", "public", "legacy_counts", "hand_age", "eot", "private", "mixed"])
@torch.no_grad()
def test_single_collector_reuses_only_equivalent_public_inputs(case):
    args = SimpleNamespace(device="cpu", bf16=False, decks=DECKS, in_turn_vf_weight=.25, turn0_weight=1.5,
                           gumbel_cvisit=10., gumbel_cscale=.5, q_norm="none", q_norm_eps=.01)
    games = [sample(1.), sample(.25)]
    for g in games:
        g["EventsSeat1"][0]["EventType"] = 12
    games[1]["Steps"].pop()
    student = tiny(5, 42, case != "base", mask_hand_age=case != "hand_age", token_init="both",
                   public_history="counts" if case == "base" else "public_counts").config
    prior = tiny(5, 43, case in ("legacy_counts", "public"), mask_hand_age=True,
                 public_history="recent" if case == "public" else "counts").eval()
    if case == "eot":
        prior.config = replace(prior.config, eot_mask_version=2)
    inputs, targets = auto.trajectory_batch(games, VOCAB, "cpu", args, config=student, privileged=case == "private")
    models = {0: prior, 1: tiny(5, 44, mask_hand_age=True).eval()}
    keys = [0, int(case == "mixed")]
    parts = [[g] for g in games] if case == "mixed" else [games]
    outputs = []
    for i, part in enumerate(parts):
        raw, _ = auto.trajectory_batch(part, VOCAB, "cpu", args, config=models[i].config)
        outputs.append(models[i].forward_game_trajectory(*raw))
    expected = {k: torch.cat([out[k] for out in outputs]) for k in ("value_logit", "policy_logits")}
    with patch.object(auto, "trajectory_batch", wraps=auto.trajectory_batch) as pack:
        actual = auto.collector_rollout_outputs(games, keys, models, inputs, targets, VOCAB, args, student)
    assert pack.call_count == (0 if case in ("base", "deck", "public") else len(parts))
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def target(out):
        return auto.search_policy_target(out, inputs[0], targets, targets["has_search_q"], args)

    torch.testing.assert_close(target(actual), target(expected), rtol=0, atol=0)

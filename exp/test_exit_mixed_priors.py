"""离线 ExIt 将不同采集器的输出放回原决策行，正则化参考单独取输入。"""

from dataclasses import replace
from types import SimpleNamespace

import torch

from test_train_distill import VOCAB, game
import train_autostone as auto


def test_interleaved_collectors_and_anchor_use_their_own_public_prefixes():
    student = auto.AutoConfig(history_mode="none", mask_hand_age=True, use_deck_context=True,
                              public_history="public_counts", mask_eot_dead_features=True, eot_mask_version=3)
    args = SimpleNamespace(device="cpu", bf16=False, in_turn_vf_weight=.25, turn0_weight=1.5,
                           decks={"mine": ((1, 1, 0, 1),), "other": ((2, 1, 0, 1),)},
                           gumbel_cvisit=10., gumbel_cscale=.5, q_norm="none", q_norm_eps=.01)
    games = [game() for _ in range(3)]
    for i, g in enumerate(games):
        g["Seed"] = i + 1
        g["EventsSeat1"][0]["EventType"] = 12
        g["Steps"][0].update(SearchVisits=[1, 0], RootValueLogit=-10.)
    games[2]["Seat"] = 1
    games[1]["Turn0Samples"] = []
    wide = games[1]["Steps"][0]
    wide["Actions"].append(dict(wide["Actions"][0], Position=1))
    wide.update(SearchQ=[0., 1., 2.], SearchVisits=[1, 0, 0])

    def collector(history, sign):
        # 以本人起始牌号及 12 的可见性标记来源，避免同一常数掩盖行错位。
        def mark(batch, *_):
            assert auto.PRIVATE_FIELDS.keys().isdisjoint(batch)
            first = batch["start_cards"][batch["start_rows"], 0, 0]
            value = sign * (first + batch["event_counts"][:, 12].gt(0))
            mask = batch["act_mask"]
            logits = value[:, None] * torch.arange(mask.size(1)).float()
            return dict(value_logit=value.float(), policy_logits=logits.masked_fill(~mask, -torch.inf))

        return SimpleNamespace(config=replace(student, public_history=history), forward_game_trajectory=mark)

    priors = {"old": collector("counts", 1), "new": collector("recent", -1)}
    inputs, targets = auto.trajectory_batch(games, VOCAB, "cpu", args, config=student)
    out = auto.collector_rollout_outputs(games, ["old", "new", "old"], priors,
                                         inputs, targets, VOCAB, args, student)
    assert out["value_logit"].tolist() == [2., 1., -1., 3., 2.]
    select = targets["has_search_q"]
    rows = targets["policy_rows"][select]
    assert rows.tolist() == [0, 2, 3]
    logits = torch.tensor([[0., 2., -torch.inf], [0., -1., -2.], [0., 3., -torch.inf]])
    assert torch.equal(out["policy_logits"][rows], logits)
    expected = auto.completed_q_target(logits, inputs[0]["act_mask"][rows], targets["search_q"],
                                       targets["search_visits"], torch.tensor([2., -1., 3.]))
    anchor = collector("counts", -1)
    ref = auto.reference_trajectory_inputs(anchor, student, inputs, games, VOCAB, args)
    assert anchor.forward_game_trajectory(*ref)["value_logit"].tolist() == [-2., -1., -2., -3., -2.]
    assert inputs[0]["event_counts"][:, 12].eq(0).all()
    assert torch.equal(auto.search_policy_target(out, inputs[0], targets, select, args), expected)

import math
from unittest.mock import Mock

import pytest
import torch

from decision_probe_pass import PassProbe, end_and_face, summarize
from test_decision_probe import game
from test_decision_probe_causality import complete
import train_autostone as auto


def test_requires_recorded_minion_face_option_and_end():
    step = game()["Steps"][0]
    step["State"]["Dense128"][3] = 3.  # 攻击不足以单击获胜，仍是有效动作。
    actions = step["Actions"]
    assert end_and_face(step) == (4, {0})
    assert end_and_face(dict(step, Turn=0)) is None
    assert end_and_face(dict(step, Actions=actions[:-1])) is None
    assert end_and_face(dict(step, Actions=actions[1:])) is None  # 只剩英雄可以攻击
    assert end_and_face(dict(step, Actions=[actions[-1]])) is None
    actions[0].update(TargetIsEnemyHero=False, TargetTokenIdx=5)
    assert end_and_face(step) is None
    actions[0].update(TargetIsEnemyHero=True, TargetTokenIdx=2, SourceTokenIdx=-1)
    with pytest.raises(ValueError, match="pointers"):
        end_and_face(step)


def trajectory(chosen, turn=2):
    data = complete()
    data.update(Primary="mine", Opponent="other", Turns=turn)
    step = game()["Steps"][0]
    step.update(Turn=turn, EventCursor=5, ChosenIdx=chosen, SearchVisits=[15, 0, 0, 0, 1])
    step["State"]["Turn"] = turn
    data["Steps"][-1] = step
    data["EotSamples"][0].update(Turn=turn, State=dict(Turn=turn))
    for seat in (1, 2):
        data[f"EventsSeat{seat}"][-1].update(Turn=turn, EventType=step["Actions"][chosen]["ActionType"] + 1)
    return data


def models():
    def spec(logit, context=False):
        config = auto.AutoConfig(history_mode="none", use_deck_context=context,
                                 public_history="recent" if context else "counts",
                                 mask_eot_dead_features=True, eot_mask_version=3)
        output = dict(policy_logits=torch.tensor([[0., 0., 0., 0., logit]]), value_logit=torch.zeros(1))
        return Mock(config=config, return_value=output), {"a": 1}, {"mine": ((1, 1, 0, 1),)}
    return dict(collector=spec(-1), B=spec(0), lexquery=spec(1, True))


def test_search_choice_and_hidden_labels_never_reach_direct_policy():
    nets = models()
    probe = PassProbe(nets)
    probe.add(trajectory(0))
    altered = trajectory(4)
    altered["Steps"][-1].update(OppHandIds=["hidden"], OppDeckCounts=[], SearchQ=[0.] * 5)
    probe.add(altered)
    for net, _, _ in nets.values():
        before, after = (call.args[0] for call in net.call_args_list)
        assert net.config.mask_hand_age and not auto.PRIVATE_FIELDS.keys() & before.keys()
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    probe.add(trajectory(0, turn=5))
    report = probe.report()
    assert report["multi"] == report["all"]["rows"] == 3
    early = report["turns_1_4"]
    assert early["rows"] == 2 and early["search_ended"] == early["search_attacked_face"] == 1
    assert early["models"]["B"]["top_end"] == 0  # 同分按原始动作次序
    student = early["models"]["lexquery"]
    assert student["top_end"] == 2 and student["top_end_search_attacked_face"] == 1
    assert student["mean_end_prob"] == pytest.approx(math.e / (4 + math.e))
    assert student["top_end_rate_minus_search"] == dict(mean=.5, ci95=None)
    assert student["minus_reference"]["top_end_rate"]["mean"] == 1.
    assert student["minus_collector"]["mean_end_prob"]["mean"] > 0


def test_no_unvisited_choice_or_future_prefix():
    data = trajectory(4)
    data["Steps"][-1]["SearchVisits"][-1] = 0
    with pytest.raises(ValueError, match="visited"):
        PassProbe(models()).add(data)
    data["Steps"][-1]["EventCursor"] += 1
    with pytest.raises(ValueError, match="cursor"):
        PassProbe(models()).add(data)


def test_differences_cluster_all_steps_and_seats_by_seed():
    rows = [(s, 4, False, True, dict(collector=(False, .1), B=(False, .2), lex=(s == 1, .7 if s == 1 else .1)))
            for s in (1, 1, 2, 2)]
    result = summarize(rows, "B")
    assert result["rows"] == 4 and result["seeds"] == 2
    diff = result["models"]["lex"]["minus_reference"]
    assert diff["top_end_rate"]["ci95"] == pytest.approx([.5 - .98, .5 + .98])
    assert diff["mean_end_prob"]["ci95"] == pytest.approx([.2 - 1.96 * .3, .2 + 1.96 * .3])

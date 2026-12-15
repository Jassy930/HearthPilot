"""单访分组、原教师、合法首选和同种子配对的独立核验。"""

from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from decision_probe_single_win import SingleWinPair, outcome_flags
from distill_probe import DistillProbe
from eval_opponent import paired_gain
from test_distill_resume import tiny
from test_single_win import win
from test_train_distill import VOCAB
from test_v4 import DECKS


@pytest.mark.parametrize("options,flags", [
    ({}, (True, True, True)),
    (dict(turns=2), (True, True, False)),
    (dict(winner=0), (True, True, False)),
    (dict(winner=2), (True, True, False)),
    (dict(visits=(1, 0)), (True, False, True)),
    (dict(visits=(0, 2)), (False, True, True)),
    (dict(q=11.99), (True, False, True)),
])
def test_visit_count_uses_actual_winner_turn_and_visited_choice(options, flags):
    game = win(**options)
    step = game["Steps"][-1]
    assert list(outcome_flags(game, [step])) == [(1, *flags, True)]
    step["ChosenIdx"] = -1
    with pytest.raises(ValueError, match="Invalid chosen"):
        list(outcome_flags(game, [step]))


def test_legal_ties_flips_and_intervals_by_seed():
    base = torch.tensor([0., 0., -torch.inf])
    alt = torch.tensor([0., np.log(3.), -torch.inf])
    outputs = {name: {"policy_logits": torch.stack(logits)} for name, logits in
               (("collector", [base] * 3), ("q1", [base, base, alt]), ("q2", [alt, alt, base]))}
    pair = SingleWinPair(outputs, ("q1", "q2"))
    mask = torch.isfinite(outputs["collector"]["policy_logits"])
    for i in range(3):
        game = win()
        pair.add(game, game["Steps"][1:], torch.tensor([i]), mask[i:i + 1], outputs)
    common = {"seed": np.array([10, 10, 20]), ("q1", "top1"): np.array([1., 1., 0.]),
              ("q2", "top1"): np.array([0., 0., 1.]), ("q1", "kl"): np.zeros(3), ("q2", "kl"): np.ones(3)}
    report = pair.report(common)
    assert report["proven_lethal_labels"] == 0
    assert report["segments"]["regular"] == dict(rows=0, seeds=0)
    group = report["segments"]["single_win"]
    assert group["rows"] == group["flips"] == 3 and group["seeds"] == 2
    assert group["models"]["q1"]["recorded_top1"] == pytest.approx(1 / 3)
    assert group["models"]["q2"]["recorded_mass"] == pytest.approx(2 / 3)
    assert group["models"]["q2"]["recorded_nll"] == pytest.approx(-np.log([.75, .75, .5]).mean())
    expected = paired_gain(np.array([1., 1., -1.]), np.array([0, 0, 1]))
    assert group["delta"]["recorded_top1"] == dict(expected, gained=2, lost=1)
    assert group["delta"]["teacher_top1"]["lost"] == 2
    assert group["delta"]["teacher_kl"]["mean"] == 1.
    outputs["q2"]["policy_logits"][0, 2] = 100.
    with pytest.raises(ValueError, match="padding"):
        pair.add(game, game["Steps"][1:], torch.tensor([0]), mask[:1], outputs)


def test_same_forward_same_original_report_only_offline_labels_change():
    models = {"collector": (tiny(5, 1).eval(), VOCAB, {}),
              **{f"q{i}": (tiny(5, i + 1, True, action_head="flat", public_history="recent").eval(), VOCAB, DECKS)
                 for i in (1, 2)}}
    game = win()
    game["Steps"].append(dict(game["Steps"][1], SearchVisits=[0, 2]))
    original = DistillProbe(models, mask_hand_age=True)
    original.add(game)
    expected = original.report()
    observed = []
    for net, _, _ in models.values():
        net.register_forward_pre_hook(lambda _, inputs: observed.append(inputs[0]))

    def measure(g):
        probe = DistillProbe(models, mask_hand_age=True, single_win_pair=("q1", "q2"))
        probe.add(g)
        result = probe.report()
        extra = result.pop("single_win")
        assert result == expected
        json.dumps(extra, allow_nan=False)
        assert sum(s["rows"] for s in extra["segments"].values()) == result["rows"] == 2
        return extra

    first = measure(game)
    assert first["detail"]["single_win_before_last"]["rows"] == 1
    assert first["segments"]["regular"]["rows"] == 1
    assert first["segments"]["single_win"]["delta"]["recorded_top1"]["ci95"] is None
    changed = deepcopy(game)
    changed["Winner"] = 2
    changed["Steps"][1].update(OppHandIds=["b"], OppDeckCounts=[], RootValueLogit=7.)
    changed["EventsSeat1"].append(dict(changed["EventsSeat1"][2], EventType=1, SourceCardId="s", Turn=2))
    second = measure(changed)
    assert second["segments"]["single_win"]["rows"] == 0
    assert second["detail"]["single_cap_no_turn_win"]["rows"] == 1
    assert len(observed) == 2 * len(models)
    torch.testing.assert_close(observed[:3], observed[3:], rtol=0, atol=0)
    with pytest.raises(ValueError, match="distinct"):
        DistillProbe(models, single_win_pair=("q1", "q1"))

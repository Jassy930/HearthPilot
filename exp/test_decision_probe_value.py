from copy import deepcopy
from dataclasses import replace
import math
from unittest.mock import patch

import numpy as np
import pytest

from decision_probe_value import ValueProbe, summarize
from test_decision_probe_transfer import models, rollout
import train_autostone as auto


def test_rank_uses_same_role_in_both_games_and_opening_on_exact_subset():
    # 只保留种子 1 两个视角和种子 2 的一个视角。种子 3 同结果，4 和局。
    opening, rows = {}, {}
    for seed in (1, 2, 3, 4):
        for role in (True, False):
            for seat in (1, 2):
                winner = 1 if seed < 3 else seat if seed == 3 else 0
                y = .5 if winner == 0 else float(winner == (seat if role else 3 - seat))
                key = seed, role, seat
                opening[key] = y, np.array([0., -1. if seed < 3 else 5.])
                if key != (2, True, 2):
                    rows[key] = y, np.array([0., (2 * y - 1) * seed])
    report = summarize(rows, opening, ["baseline", "candidate"])
    assert report["rows"] == 15
    assert report["pairs"] == dict(missing=1, draw=2, same_result=2, opposite=3)
    assert report["opposite_seeds"] == 2
    baseline = report["models"]["baseline"]["opposite"]
    assert baseline["rank"] == .5 and baseline["loss"] == pytest.approx(math.log(2))
    stats = report["models"]["candidate"]["opposite"]
    assert stats["rank"] == 1
    loss = np.logaddexp(0., [-2., -2., -4.])
    assert stats["loss"] == pytest.approx(loss.mean())
    assert stats["delta_from_opening"] == stats["delta_loss"]
    assert stats["delta_loss"]["mean"] == pytest.approx(loss.mean() - math.log(2))
    half = 1.96 * 2 * abs(loss[2] - loss.mean()) / 3
    assert stats["delta_loss"]["ci95"] == pytest.approx(loss.mean() - math.log(2) + np.array([-half, half]))


def game():
    g = rollout()
    g["Turn0Samples"].append(dict(deepcopy(g["Turn0Samples"][0]), Seat=2))
    g["EotSamples"][0]["State"]["Dense128"] = [1.] + [0.] * 75 + [2.]
    return g


def test_phase_is_counted_per_seat_before_terminal_end():
    g = game()
    template = g["EotSamples"][0]["State"]
    g.update(Steps=[], EotSamples=[], EventsSeat1=[], EventsSeat2=[], Turns=18)
    for i in range(18):
        seat = i % 2 + 1
        g["Steps"].append(dict(Seat=seat, Turn=i + 1, State=dict(Turn=i + 1),
                               EventCursor=i, Actions=[dict(ActionType=5)], ChosenIdx=0))
        for viewer in (1, 2):
            g[f"EventsSeat{viewer}"].append(dict(Turn=i + 1, TurnStep=1, IsOwn=seat == viewer,
                                                 EventType=6, TargetSide=0, Delta6=[0.] * 6))
        if i != 17:
            g["EotSamples"].append(dict(Seat=seat, EventCursor=i + 1, Turn=i + 2,
                                        State=dict(template, Turn=i + 2, Dense128=[i + 1.])))
    net, vocab, decks = models()["same"]
    probe = ValueProbe({"test": (net, vocab, decks)})
    with patch.object(net, "forward", side_effect=lambda state: {"value_logit": state["dense"][:, 0]}):
        probe.add(g)
        probe.add(dict(g, Seat=2))
    for phase in (3, 6, 9):
        assert probe.rows[phase][g["Seed"], True, 1][1].item() == 2 * phase - 1
    assert probe.rows[6][g["Seed"], False, 1][1].item() == 12
    assert probe.report()["phases"]["own_eot_9"]["pairs"]["missing"] == 2


@pytest.mark.parametrize("history", ["public_counts", "recent", "turns", "decay"])
def test_public_replay_aligns_vocab_and_isolates_wire_difference(history):
    spec = models(history)
    probe = ValueProbe(spec)
    g = game()
    with patch.object(auto, "trajectory_batch", wraps=auto.trajectory_batch) as encode:
        probe.add(g)
        assert all(call.args[0][0]["Steps"] == [] for call in encode.call_args_list)
    probe.add(dict(g, Seat=2))
    report = probe.report()
    assert report["after_burn"] == report["eots"] == 2
    assert report["legacy_op2_after_burn"].keys() == {"collector"}
    change = report["legacy_op2_after_burn"]["collector"]
    assert change["rows"] == 2 and change["mean_abs_dp"] > 0
    assert report["phases"]["own_eot_3"]["pairs"]["missing"] == 2
    opening = report["phases"]["opening"]
    assert opening["models"]["same"] == opening["models"]["cold"]
    assert opening["pairs"]["opposite"] == 2

    for row in g["EotSamples"] + g["Turn0Samples"]:
        row.update(OppHandIds=["c"], OppDeckCounts=[], OldValueProb=.96)
        row["State"]["Dense128"] += [0.] * (84 - len(row["State"]["Dense128"])) + [4.] * 5
    for seat in (1, 2):
        g[f"EventsSeat{seat}"][0].update(SourceCardId="s", Delta6=[2.] * 6)
    changed = ValueProbe(spec)
    changed.add(dict(g, Seat=2))
    changed.add(g)
    assert changed.report() == report


def test_reject_incomplete_pair_hidden_history_and_future_cursor():
    g = game()
    probe = ValueProbe(models())
    probe.add(g)
    with pytest.raises(ValueError, match="two games"):
        probe.report()
    g["Turn0Samples"].pop()
    with pytest.raises(ValueError, match="openings"):
        probe.add(g)
    g = game()
    g["EotSamples"][0]["EventCursor"] += 1
    with pytest.raises(ValueError, match="Misaligned EOT"):
        probe.add(g)
    spec = models()
    net = spec["same"][0]
    net.config = replace(net.config, public_history="counts")
    with pytest.raises(ValueError, match="public_counts"):
        ValueProbe(spec)

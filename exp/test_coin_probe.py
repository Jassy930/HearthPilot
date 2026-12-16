from copy import deepcopy
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from coin_probe import CoinProbe, summarize
from test_decision_probe_causality import complete
import train_autostone as auto


def event(kind, mana=0, card=""):
    return dict(EventType=kind, Turn=2, IsOwn=True, SourceCardId=card, TargetSide=0,
                TurnStep=1, Delta6=[mana / 10] + [0.] * 5)


def game(played=True):
    g = complete()
    g.update(Primary="plain", Opponent="other", Winner=1)
    g["Turn0Samples"] = [dict(Seat=s, State=dict(Dense128=[0.] * 33 + [s - 1])) for s in (1, 2)]
    for seat in (1, 2):
        for e in g[f"EventsSeat{seat}"]:
            e.update(TargetSide=0, TurnStep=1, Delta6=[0.] * 6)
    coin, end = event(1, -1, "GAME_005"), event(6)
    state = dict(Turn=2, Dense128=[0.] * 128, Tokens=[], OwnDeck=[], OppPlayed=[])
    state["Dense128"][76] = .1
    step = g["Steps"][-1]
    step.update(State=state, ChosenIdx=int(not played), SearchQ=[.5, 0.], SearchVisits=[8, 8],
                Actions=[dict(ActionType=0, SourceCardId="GAME_005"), dict(ActionType=5)])
    if played:
        for seat in (1, 2):
            g[f"EventsSeat{seat}"].insert(5, dict(coin, IsOwn=seat == 1))
        g["Steps"].append(dict(step, EventCursor=6, Actions=[dict(ActionType=5)], SearchQ=None, SearchVisits=None))

    def line(score, *events):
        return dict(SearchQ=score, VLogit=score, IsTerminal=False, DeltaEvents=list(events),
                    EotState=dict(state, Turn=3))

    lines = [line(.25, coin, end), line(0., end, dict(event(13), Turn=3)),
             line(.5, coin, event(4, 2), end), line(-.1, coin, event(1, 1), end)]
    g["SiblingGroups"] = [dict(Seat=1, Turn=2, RootEventCursor=5, RootState=deepcopy(state), Candidates=lines)]
    return g


def test_real_and_hypothetical_coin_missing_siblings_and_aya():
    probe = CoinProbe({"aya": SimpleNamespace(main={"JAIL_504"})}, {}, "cpu", False)
    probe.add(game())
    probe.add(dict(game(False), Winner=2))
    probe.add(dict(game(), Opponent="aya"))
    probe.add(dict(game(), Primary="aya", Opponent="aya"))
    out = probe.report()
    assert out["games"]["excluded_aya"] == out["games"]["ordinary"] == 2
    assert out["games"]["forced_aya"] == out["games"]["both_aya"] == 1
    roots = out["roots"]
    assert roots["legal"]["coverage"]["all_three"] == 2
    assert roots["not_played"]["coverage"]["chose_end"] == roots["played"]["coverage"]["roots"] == 1
    assert roots["after_play"]["coverage"]["forced"] == roots["after_play"]["coverage"]["missing"] == 1
    assert roots["after_play"]["coverage"]["missing_stop_vs_spend_rate"] == 1
    assert roots["legal"]["coverage"]["missing_stop_vs_keep_rate"] == 0
    assert "stop_minus_spend" not in roots["after_play"]
    assert roots["legal"]["stop_minus_keep"]["recorded"]["stop_higher"] == 2
    assert roots["legal"]["stop_minus_spend"]["recorded"]["stop_higher"] == 0
    assert out["consistency"]["root_max_q"]["equal"] == 2


def test_replay_uses_only_prefix_and_public_branch_with_separate_vocabularies():
    def model(index, logits):
        cfg = auto.AutoConfig(use_deck_context=True, mask_hand_age=True, public_history="public_counts",
                              mask_eot_dead_features=True, eot_mask_version=3, history_mode="none")
        net = Mock(config=cfg, return_value=dict(value_logit=torch.tensor([90., *logits])))
        return net, {"my": index}, {"plain": ((index, 1, 0, 1),)}

    models = dict(collector=model(1, [.5, 0., .25, -.1]), reference=model(2, [.5, .5, .25, 1.]))
    probe = CoinProbe({}, models, "cpu", False)
    probe.add(game())
    result = probe.report()
    assert result["consistency"]["collector_minus_recorded_logit"]["max_abs"] == .25
    pair = result["roots"]["legal"]["stop_minus_spend"]
    assert pair["collector_vs_recorded"]["to_stop"] == pair["collector_vs_reference"]["to_stop"] == 1
    assert pair["collector_minus_reference"]["mean"] == pytest.approx(1/(1+math.exp(-1)) - 1/(1+math.exp(-.25)))
    assert result["roots"]["played"]["stop_minus_keep"]["collector_vs_reference"]["tie_changed"] == 1
    for i, (net, _, _) in enumerate(models.values(), 1):
        batch = net.call_args.args[0]
        assert batch["start_cards"][0, 0, 0] == i
        assert not batch["dense"][1:, 76].any()
        assert batch["event_counts"][:, 17].tolist() == pytest.approx([0, math.log(2), 0, math.log(2), math.log(3)])
        assert not set(batch) & auto.PRIVATE_FIELDS.keys()


def test_after_coin_ignores_pass_mana_and_counts_missing_routes():
    g = game()
    g["Steps"][-1].update(Actions=[dict(ActionType=5), dict(ActionType=3)], SearchQ=[.5, 0.], SearchVisits=[8, 8])
    group = g["SiblingGroups"][0]
    stop, keep, spend, free = group["Candidates"]
    stop["DeltaEvents"][0] = event(1, 0, "GAME_005")  # 未确认实际增费的模拟币
    group["Candidates"] = [stop, keep, spend] + [dict(free, IsTerminal=True)] * 9
    g["SiblingGroups"].append(dict(group, RootEventCursor=6, Candidates=[
        dict(keep, DeltaEvents=[event(6, 2)]), dict(spend, DeltaEvents=[event(4, 1), event(6)]),
        dict(free, DeltaEvents=[event(1), event(6, 2)])]))
    probe = CoinProbe({}, {}, "cpu", False)
    probe.add(g)
    roots = probe.report()["roots"]
    assert roots["legal"]["coverage"]["at_cap"] == 1
    assert roots["legal"]["coverage"]["terminal"] == 9
    assert "stop_minus_keep" not in roots["legal"]
    assert roots["after_play"]["coverage"]["other"] == 1
    assert roots["after_play"]["stop_minus_spend"]["recorded"]["stop_higher"] == 0


@pytest.mark.parametrize("mutate", [
    lambda group: group.update(RootEventCursor=4),
    lambda group: group["RootState"].update(Turn=1),
    lambda group: group["Candidates"][0]["DeltaEvents"][1].update(Turn=4),
    lambda group: group["Candidates"][0].update(VLogit=float("nan")),
])
def test_reject_unmatched_or_invalid_siblings(mutate):
    g = game()
    mutate(g["SiblingGroups"][0])
    with pytest.raises(ValueError):
        CoinProbe({}, {}, "cpu", False).add(g)


def test_confidence_interval_clusters_by_seed():
    rows = [(seed, np.array([gap])) for seed, gap in ((2, .2), (2, .2), (9, -.2), (9, -.2))]
    result = summarize(rows, ["recorded"])
    assert result["seeds"] == 2
    assert result["recorded"]["ci95"] == pytest.approx([-.392, .392])


def test_raw_audit_keeps_forced_and_distinguishes_zero_cost_continuation():
    g = game()
    group = g["SiblingGroups"][0]
    group["Candidates"] = group["Candidates"][:3]
    group["Candidates"][2]["DeltaEvents"][1] = event(1)
    probe = CoinProbe({}, {}, "cpu", False, audit=True)
    probe.add(g)
    result = probe.report()["audit"]
    assert result["by_choice"]["forced"] == dict(roots=1, ended=1, before_keep=1,
                                                  before_stop=1, before_continue=1, before_spend=0)
    assert result["rows"][0]["q_top"] == []
    assert not result["changes_from_chosen"]


def test_audit_visited_choices_both_directions_and_ties():
    cfg = auto.AutoConfig(use_deck_context=True, mask_hand_age=True, public_history="public_counts",
                          mask_eot_dead_features=True, eot_mask_version=3, history_mode="none")
    net = Mock(config=cfg)
    probe = CoinProbe({}, {"collector": (net, {}, {"plain": ((1, 1, 0, 1),)})}, "cpu", False, audit=True)

    def add(seed, chosen, q, logits):
        g = dict(game(), Seed=seed)
        actions = [dict(ActionType=k, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=-1,
                        ChooseOne=-1, **dict.fromkeys(auto.ACTION_FLAGS, False)) for k in (5, 3, 0)]
        g["Steps"][-1].update(Actions=actions, ChosenIdx=chosen, SearchQ=[*q, 12.], SearchVisits=[8, 8, 0])
        for seat in (1, 2):
            g[f"EventsSeat{seat}"][-1]["EventType"] = actions[chosen]["ActionType"] + 1
        net.return_value = dict(policy_logits=torch.tensor([[*logits, 5.]]), value_logit=torch.zeros(1))
        probe.add(g)

    add(1, 0, [.1, 0.], [0., 2.])
    add(2, 1, [0., .1], [2., 0.])
    add(3, 0, [0., 0.], [0., 2.])
    add(4, 1, [0., .1], (-9 * torch.tensor([0., .1]).sigmoid()).tolist())
    result = probe.report()["audit"]
    end, more, tied, soft = result["rows"]
    assert end["q_logits"] == [.1, 0., None] and end["max_q_logit"] == .1
    assert end["prior_top"] == end["target_top"] == [1] and more["target_top"] == [0]
    assert end["recomputed_prior"][2] > .9 and end["completed_q_target"][2] > .9
    assert tied["q_top"] == soft["target_top"] == [0, 1]
    assert result["by_choice"]["chose_end"]["q_tied"] == result["by_choice"]["chose_continue"]["target_tied"] == 1
    changes = result["changes_from_chosen"]["target"]
    assert changes["to_end"] == changes["from_end"] == 1
    assert changes["roots"] == 2 and changes["end_rate_delta"]["mean"] == 0

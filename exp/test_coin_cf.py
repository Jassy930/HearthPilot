from copy import deepcopy
import json

import pytest

from coin_cf import action_fields, build, make_cases, report, rerun, selected, summarize


def sample(primary):
    def state(turn, seat):
        dense = [0] * 128
        dense[33] = int(seat == 1)
        return dict(Turn=turn, Dense128=dense, Tokens=[])

    def action(kind, card=""):
        return dict(ActionType=kind, SourceCardId=card, TargetCardId="")

    end = action(5)
    steps, events, log = [], [], []
    for i, (actions, chosen) in enumerate([([end], 0), ([action(0, "GAME_005"), end], 0),
                                            ([end, action(3, "HERO_01bp")], 0)]):
        who = 2 if i else 1
        step = dict(Seat=who, Turn=who, EventCursor=i, State=state(who, who), Actions=actions, ChosenIdx=chosen)
        steps.append(step)
        a = actions[chosen]
        events.append(dict(EventType=a["ActionType"] + 1, SourceCardId=a["SourceCardId"], Turn=who,
                           IsOwn=who == 2, Delta6=[-.1 if i == 1 else 0]))
        if i:
            step.update(SearchVisits=[8, 8], SearchQ=[.4, 0.])
            p, o = ("first", "second") if primary == 2 else ("second", "first")
            ev = dict(Turn=2, Seat=2, Seed=9397001, Primary=p, Opponent=o, LegalCount=2,
                      GumbelScale=0, EvPriorLambda=0)
            for name, idx in (("PolicyTop", i - 1), ("Chosen", 0), ("EvTop", 0)):
                ev[name + "Idx"] = idx
                ev[name + "Type"], ev[name + "Src"], ev[name + "Tgt"] = action_fields(actions[idx])
            log.append(ev)
    g = dict(Seed=9397001, Seat=primary, GroupId=0, Primary="first", Opponent="second", Turns=2,
             Turn0Samples=[dict(Seat=s, State=state(0, s)) for s in (1, 2)],
             EventsSeat2=events, EventsSeat1=[dict(e, IsOwn=not e["IsOwn"]) for e in events],
             EotSamples=[dict(Seat=1, Turn=2, EventCursor=1, State=state(2, 1))], Steps=steps, Winner=1)
    row = dict(seed=g["Seed"], primary_seat=primary, seat=2, cursor=2, actions=steps[-1]["Actions"],
               chosen=0, visits=[8, 8], q_logits=[.4, 0.], q_top=[0], completed_q_target=[.3, .7],
               prior_top=[1], target_top=[1])
    return g, row, log


def test_original_and_rerun_keep_acting_seat_and_original_choice(tmp_path):
    game, row, log = sample(1)
    other, _, more = sample(2)
    source = tmp_path / "source"
    source.mkdir()
    (source / "rollout-0.jsonl").write_text(json.dumps(game))
    (tmp_path / "rollout-9397001.jsonl").write_text(
        "\n".join(map(json.dumps, [dict(game, Winner=2), other])))
    (tmp_path / "ev-9397001.jsonl").write_text("\n".join(map(json.dumps, log + more)))
    targets = selected(dict(rows=[row]))
    assert build(source, tmp_path, targets, {9397001: ("first", "second")}) == dict(
        registered=1, matched=1, unmatched={})
    same, compare = map(json.loads, (tmp_path / "cases.jsonl").read_text().splitlines())
    assert (compare["Seat"], compare["Primary"], compare["Opponent"]) == (2, "second", "first")
    assert compare["TurnRerankOrdinal"] == 1 and compare["ExpectedChosenIdx"] == compare["ActionBIdx"] == 0
    assert same["ActionAIdx"] == same["ActionBIdx"] == compare["ActionAIdx"] == 1
    assert "State" not in compare and "Winner" not in compare
    (tmp_path / "ev-9397001.jsonl").write_text("\n".join(map(json.dumps, log)))
    with pytest.raises(ValueError, match="Missing or extra"):
        rerun(tmp_path, game["Seed"])


@pytest.mark.parametrize("mutate", [
    lambda g: g["Steps"][1].update(ChosenIdx=1),
    lambda g: g["EventsSeat1"][1].update(SourceCardId="changed"),
    lambda g: g["Steps"][2]["Actions"].reverse(),
    lambda g: g["Steps"][2].update(OppHandIds=["hidden"]),
    lambda g: g["Steps"][1]["State"]["Dense128"].__setitem__(84, 1),
    lambda g: g["Turn0Samples"][1]["State"]["Dense128"].__setitem__(76, 1),
])
def test_refuse_changed_prefix_or_hidden_labels(mutate):
    g, row, log = sample(1)
    other = deepcopy(g)
    mutate(other)
    with pytest.raises(ValueError):
        make_cases(g, row, (other, 1, log[1]))


def test_same_action_required_and_draws_are_not_wins():
    g, row, log = sample(1)
    cases = make_cases(g, row, (g, 1, log[1]))
    rows = [dict(c, Replicate=i, WinnerA=2, WinnerB=2 if c == cases[0] else i,
                 StepsA=20, StepsB=20, TurnsA=6, TurnsB=6, ExactReplayMatch=True)
            for c in cases for i in (0, 1)]
    out = report(cases, rows, 2)
    assert out["valid"] and out["original"]["end_draws"] == 1
    assert out["pooled"]["win_rate_delta"] == 1 and out["pooled"]["ci95"] is None
    assert not report(cases, rows[1:], 2)["valid"]
    for patch in (dict(ExactReplayMatch=False), dict(StepsA=19), dict(Error="branch_error")):
        assert not report(cases, [dict(rows[0], **patch), *rows[1:]], 2)["valid"]
    with pytest.raises(ValueError, match="duplicate"):
        report(cases, rows + [rows[-1]], 2)
    uneven = summarize([(1, 1, 1, 2), (1, 1, 1, 2), (2, 1, 2, 1)])
    assert uneven["seeds"] == 2 and uneven["win_rate_delta"] == pytest.approx(1 / 3)
    assert uneven["equal_seed_delta"] == pytest.approx(0)
    assert uneven["equal_seed_ci95"] == pytest.approx([-1.96, 1.96])

    copies = [dict(c, CaseId="other-" + c["CaseId"]) for c in cases]
    replay = [dict(r, CaseId="other-" + r["CaseId"]) for r in rows]
    repeated = report(cases + copies, rows + replay, 2)
    assert repeated["reseeded"]["pairs"] == 2 and repeated["unique_reseeded"] == out["reseeded"]
    assert repeated["unique_original"] == out["original"] and out["original"]["equal_seed_ci95"] is None
    replay[-1]["StepsB"] += 1
    assert not report(cases + copies, rows + replay, 2)["valid"]

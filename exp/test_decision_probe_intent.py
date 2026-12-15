from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import decision_probe_intent as probe
from test_decision_probe_causality import complete


def play(card, i):
    return dict(ActionType=0, SourceCardId=card, SourceTokenIdx=i)


def game():
    g = dict(complete(), Primary="other", Opponent="mine")
    first, second, *_ = g["Steps"]
    hero = [0.] * 44
    hero[11:15] = [.5, .5, .5, .4]
    hand = [("a", 2), ("b", 3), ("GAME_005", 0), ("a", 1)]
    first["State"].update(Tokens=[dict(Zone=1, Attrs=hero), *[
        dict(Zone=3, CardId=c, Attrs=[cost / 10] + [0.] * 43) for c, cost in hand]],
        OwnDeck=[dict(Id="a", Count=1)])
    first["Actions"] = [play("a", 2), play("b", 3), play("GAME_005", 4), dict(ActionType=5)]
    second["Actions"] = [play("b", 2)]
    return g


def rows(g):
    return list(probe.examples(g, {"mine": SimpleNamespace(main=Counter("aab"))}, Counter()))


def test_features_ignore_hidden_and_future_states_and_use_own_list():
    g = game()
    expected = rows(g)
    assert [(name, c.card, label) for name, c, label in expected] == [("mine", "a", False), ("mine", "b", True)]
    assert all(c.pair[0] and c.offered == {"a", "b"} for _, c, _ in expected)
    assert expected[0][1].start == (False, True)
    assert expected[0][1].stock == (True, False, True, True)
    g["Primary"] = "hidden"
    g["Winner"] = 2
    for step in g["Steps"]:
        step.update(OppDeckCounts=[dict(Id="other", Count=20)], OppHandIds=["x"], SearchQ=[-9])
    g["Steps"][1]["State"]["OwnDeck"] = []
    g["Steps"][0]["ChosenIdx"] = 1
    assert rows(g) == expected
    g["Steps"][1]["Actions"][0]["SourceCardId"] = "a"
    changed = rows(g)
    assert [c for _, c, _ in changed] == [c for _, c, _ in expected]
    assert [y for _, _, y in changed] == [True, False]


def test_order_duplicate_targets_and_unknowns():
    g = game()
    first = g["Steps"][0]
    original = rows(g)
    first["Actions"].insert(0, play("a", 2))
    tokens = first["State"]["Tokens"]
    tokens[1], tokens[2] = tokens[2], tokens[1]
    for action in first["Actions"][:-1]:
        i = action["SourceTokenIdx"]
        action["SourceTokenIdx"] = {2: 3, 3: 2}.get(i, i)
    tokens.append(dict(Zone=3, CardId="JAIL_EVENT_100t", Attrs=[0.] * 44))
    assert sorted(rows(g)) == sorted(original)
    first["Actions"][0]["SourceTokenIdx"] = -1
    with pytest.raises(ValueError, match="hand source"):
        rows(g)


@pytest.mark.parametrize("change", [
    lambda g: g["Steps"][1]["Actions"][0].update(SourceCardId=""),
    lambda g: g["Steps"][1]["Actions"][0].update(SourceCardId="JAIL_EVENT_100t"),
    lambda g: g["Steps"].pop(2),
    lambda g: g["Steps"][1].update(Turn=2),
    lambda g: g["Steps"][1].update(Seat=1),
])
def test_unobserved_window_is_not_negative(change):
    g = game()
    change(g)
    assert not rows(g)


def test_training_split_and_seen_individuals_in_new_pair(monkeypatch):
    games = []
    for seed in (1, 2, 10, 11):
        g = dict(game(), Seed=seed)
        if seed in (1, 2):
            g["Steps"][0]["Actions"].pop(int(seed == 1))
        if seed == 11:
            g["Opponent"] = "held"
        games.append(g)

    def plan(path, decks):
        for name in ("other", "mine", "held"):
            decks[name] = SimpleNamespace(main=Counter("aab"), hero_class=name)
        return {g["Seed"]: (g["Primary"], g["Opponent"]) for g in games}

    monkeypatch.setattr(probe, "read_plan", plan)
    monkeypatch.setattr(probe, "read_selected", lambda *a: iter(deepcopy(games)))
    result = probe.evaluate([Path(".")], {11})
    assert result["train"] == dict(rows=4, positives=2, seeds=2, groups=2)
    assert result["validation"]["rows"] == result["held_new"]["rows"] == 2
    assert result["held_new_pair"] == result["held_new"]
    assert result["held_new"]["nll_delta_hand+pair"]["ci95"] is None
    with pytest.raises(ValueError, match="seeds"):
        probe.evaluate([Path(".")], {91})
    with pytest.raises(ValueError, match="Overlapping"):
        probe.evaluate([Path(".")] * 2, set())

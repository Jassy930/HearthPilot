from collections import Counter
from copy import deepcopy
import json

import pytest

import decision_probe_privacy as probe
from deck_pool import Deck
from test_decision_probe_causality import complete


def fixture():
    g = complete()
    g.update(Primary="one", Opponent="two")
    g["Turn0Samples"].append(dict(Seat=2, State=dict(Turn=0)))
    for key in ("Turn0Samples", "Steps", "EotSamples"):
        for row in g[key]:
            state = row["State"]
            dense = [0.] * 128
            dense[33] = float(row["Seat"] == 2)
            dense[127] = 4 / 14
            dense[95] = .5 if state["Turn"] else 0.
            hero = dict(Zone=2, CardId="HERO_08", Attrs=[0.] * 44)
            hero["Attrs"][13:15] = [1 / 30, .1]
            power = dict(Zone=7, CardId="BE_004p", Attrs=[1] + [0.] * 43)
            state.update(Dense128=dense, Tokens=[hero, power], OwnDeck=[dict(Id="a", Count=1)], OppPlayed=[])
            if key == "Steps":
                row.update(OppDeckCounts=[dict(Id="a", Count=1)], OppHandIds=["hidden"])
                row["Actions"][0].update(SourceCardId="", TargetCardId="")
    for seat in (1, 2):
        history = g[f"EventsSeat{seat}"]
        for e in history:
            e.update(SourceCardId="", TargetCardId="", TargetSide=0)
        history[1].update(EventType=4, SourceCardId="EDR_449p")
        history[2].update(EventType=5)
        if seat == 2:
            history[2].update(SourceCardId="EDR_449p", TargetCardId="hidden", TargetSide=5)
    g["Steps"][0]["Actions"][0].update(ActionType=3, SourceCardId="EDR_449p")
    g["Steps"][1]["Actions"][0].update(ActionType=4, SourceCardId="EDR_449p", TargetCardId="hidden")
    return g


def run(g, *, frozen_plays=False):
    decks = {k: Deck(2, "MAGE", Counter({c: 2}), Counter(), Counter()) for k, c in (("one", "a"), ("two", "b"))}
    report = dict(coverage=Counter(), violations=Counter(), review=Counter(), first={}, max_prior_error=0.)
    probe.inspect_game(g, decks, probe.peak_prior(decks.values()), report, frozen_plays=frozen_plays)
    return report


def test_private_choice_may_be_seen_by_owner_and_label_but_not_opponent():
    g = fixture()
    before = deepcopy(g)
    report = run(g)
    assert g == before
    assert not report["violations"] and not report["review"]
    c = report["coverage"]
    assert c["power_choices"] == c["choices/EDR_449p"] == c["paired_eot"] == 1
    assert c["prior_rows"] == 5 and c["Turn0Samples"] == 2
    g["EventsSeat1"][2]["TargetCardId"] = "hidden"
    assert run(g)["violations"] == {"private_action": 1}


@pytest.mark.parametrize("card", ["EDR_524", "CAP_401", "EDR_256", "TIME_443"])
def test_hidden_highlights_are_distinct_from_board_attrs_and_own_deck_review(card):
    g = fixture()
    token = dict(Zone=3, CardId=card, Attrs=[0.] * 44)
    g["Steps"][0]["State"]["Tokens"].append(token)
    assert run(g)["coverage"][f"conditional_hand/{card}"] == 1
    token["Attrs"][35] = 1.
    report = run(g)
    key = "violations" if card in ("EDR_524", "CAP_401") else "review"
    assert report[key] == {f"highlight/{card}": 1}
    token["Zone"] = 4
    assert not run(g)[key]


def test_gift_sources_require_adjacent_own_play_and_check_the_correct_deck_size():
    g = fixture()
    play, choice = g["Steps"][:2]
    play["Actions"][0].update(ActionType=0, SourceCardId="EDR_856")
    for seat in (1, 2):
        g[f"EventsSeat{seat}"][1].update(EventType=1, SourceCardId="EDR_856")
    choice["Actions"][0]["SourceCardId"] = "EDR_102t"
    tokens = choice["State"]["Tokens"]
    tokens.append(dict(Zone=1, CardId="own", Attrs=[0.] * 13 + [2 / 30]))
    for i, card in enumerate(("b", "a")):
        offer = dict(Zone=8, Slot=i, CardId=card, Attrs=[0.] * 44)
        offer["Attrs"][10] = (i + 1) / 10
        tokens.append(offer)
        if i:
            choice["Actions"].append(choice["Actions"][0].copy())
        choice["Actions"][i].update(TargetTokenIdx=len(tokens), TargetCardId=card)
    report = run(g)
    assert not report["violations"]
    assert report["review"] == {"offer_size_match/EDR_856": 1}
    assert report["first"]["offer_size_match/EDR_856"]["offers"] == [(0, "b"), (1, "a")]
    play["Actions"][0]["SourceCardId"] = "EDR_528"
    report = run(g)
    assert not report["review"] and report["coverage"]["offers/EDR_528/2"] == 1
    play["Actions"][0]["SourceCardId"] = "other"
    assert probe.offer_source(g["Steps"], 1) is None
    play["Actions"][0]["SourceCardId"] = choice["Actions"][0]["SourceCardId"] = "TIME_432"
    assert probe.offer_source(g["Steps"], 1) == "TIME_432/after_play"
    play["Actions"][0]["ActionType"] = 4
    assert probe.offer_source(g["Steps"], 1) == "TIME_432/after_choice"
    play["Seat"] = 1
    assert probe.offer_source(g["Steps"], 1) is None


def test_short_offers_check_pointers_slots_and_visible_ties_without_treating_hand_as_deck():
    g = fixture()
    step = g["Steps"][1]
    tokens = step["State"]["Tokens"]
    step["Actions"] = []
    for i in range(2):
        tokens.append(dict(Zone=8, Slot=i, CardId="same", Attrs=[0.] * 44))
        tokens[-1]["Attrs"][0] = tokens[-1]["Attrs"][10] = tokens[-1]["Attrs"][11] = .2
        step["Actions"].append(dict(ActionType=4, SourceCardId="JAIL_303", TargetCardId="same",
                                    TargetTokenIdx=len(tokens)))
    assert not run(g)["violations"] and not run(g)["review"]
    for field in (10, 0, 11, 2, 3, 4, 17):
        tokens[-2]["Attrs"][field] += 1
        assert run(g)["violations"] == {"offer_order/JAIL_303": 1}
        tokens[-2]["Attrs"][field] = tokens[-1]["Attrs"][field]
    tokens[-1]["CardId"] = step["Actions"][1]["TargetCardId"] = "a"
    assert run(g)["violations"] == {"offer_order/JAIL_303": 1}
    tokens[-1]["Attrs"][10] = tokens[-2]["Attrs"][10] = 3.
    assert not run(g)["violations"]
    step["Actions"].reverse()
    assert run(g)["violations"] == {"offer_pointer/JAIL_303": 1}
    step["Actions"].reverse()
    tokens[-1]["Slot"] = 0
    assert run(g)["violations"] == {"offer_pointer/JAIL_303": 1}


def test_offer_definition_breaks_current_stat_ties_before_keywords():
    left = dict(CardId="CORE_GVG_114", Attrs=[0.] * 44)
    a = left["Attrs"]
    a[0], a[2], a[3], a[10], a[11] = .6, .5, .7, .7, .7
    right = deepcopy(left)
    right["Attrs"][2] = .6
    a[4] = 1.
    assert not probe.inverted_offer(left, right)
    assert probe.inverted_offer(right, left)
    # 同一截断值不能排除原始攻击差异，后续字段不再决定顺序。
    a[2] = right["Attrs"][2] = 10.
    assert not probe.inverted_offer(left, right)


@pytest.mark.parametrize("key", ["Turn0Samples", "Steps", "EotSamples"])
@pytest.mark.parametrize("failure", ["aya_dense", "aya_token", "private_power_tag", "power_components",
                                     "named_secret", "opponent_stored_spell", "hand_age", "prior"])
def test_each_state_type_catches_one_leak(key, failure):
    g = fixture()
    state = g[key][0]["State"]
    token = state["Tokens"][1]
    if failure == "power_components":
        token.update(CompRoles=[2], CompIds=["TIME_428"])
    elif failure == "opponent_stored_spell":
        token.update(Zone=5, CompRoles=[5], CompIds=["a"])
    elif failure in ("aya_token", "private_power_tag", "named_secret"):
        token.update(CardId={"aya_token": "TAG_32318", "private_power_tag": "TAG_4029", "named_secret": "a"}[failure])
        token["Attrs"][0] = 0
        token["Attrs"][6 if failure == "named_secret" else 4] = 1
    else:
        state["Dense128"][{"aya_dense": 98, "hand_age": 87, "prior": 95}[failure]] = 1
    report = run(g)
    assert report["violations"] == {failure: 1}
    assert report["first"][failure]["field"] == key


@pytest.mark.parametrize("zone", [6, 7])
@pytest.mark.parametrize("key", ["Turn0Samples", "Steps", "EotSamples"])
def test_cthun_entity_handle_is_not_a_public_counter(key, zone):
    g = fixture()
    token = dict(Zone=zone, CardId="TAG_434", Attrs=[0.] * 44)
    token["Attrs"][4] = 1
    token["Attrs"][8] = 4.25
    g[key][0]["State"]["Tokens"].append(token)
    result = run(g)
    assert result["violations"] == {"entity_id_tag": 1}
    assert result["first"]["entity_id_tag"]["zone"] == zone
    token["CardId"] = "OG_279"
    assert not run(g)["violations"]


def test_deck_alignment_uses_opposite_step_at_same_cursor_and_allows_partial_knowledge():
    g = fixture()
    g["Steps"][2]["OppDeckCounts"] = [dict(Id="different", Count=1)]
    assert not run(g)["review"]
    g["Steps"][3]["OppDeckCounts"] = [dict(Id="different", Count=1)]
    assert run(g)["review"] == {"deck_excess": 1}
    g["EotSamples"][0]["State"]["OwnDeck"] = []
    assert not run(g)["review"]
    g["Steps"][3]["OppHandIds"].append("extra")
    assert run(g)["violations"] == {"opponent_size": 1}


def test_unlabeled_self_play_keeps_public_checks_and_reports_zero_paired_evidence():
    g = fixture()
    for step in g["Steps"]:
        step.update(OppHandIds=None, OppDeckCounts=None)
    g["Steps"][1]["State"]["Dense128"][98] = .5
    report = run(g)
    assert report["coverage"]["unlabeled_steps"] == 4
    assert report["coverage"]["paired_eot"] == 0
    assert report["violations"] == {"aya_dense": 1}


def test_llane_exchange_can_return_a_copy_missing_from_the_submitted_list():
    g = fixture()
    deck = g["Turn0Samples"][0]["State"]["OwnDeck"]
    deck.append(dict(Id="TIME_875t", Count=1))
    for seat in (1, 2):
        g[f"EventsSeat{seat}"][0]["SourceCardId"] = "TIME_875t"
    assert run(g)["review"] == {"llane_retained": 1}
    for seat in (1, 2):
        events = g[f"EventsSeat{seat}"]
        events.insert(1, dict(events[0], IsOwn=seat == 2))
    for row in g["Steps"] + g["EotSamples"]:
        row["EventCursor"] += 1
    result = run(g, frozen_plays=True)
    assert not result["review"] and not result["violations"]
    assert result["coverage"]["llane_exchanges"] == result["coverage"]["llane_openings"] == 2
    deck[-1]["Count"] += 1
    assert run(g)["review"] == {"llane_retained": 1}


def test_secret_play_and_retraction_are_checked_separately(monkeypatch):
    monkeypatch.setattr(probe, "secrets", lambda: {"secret"})
    g = fixture()
    for seat in (1, 2):
        g[f"EventsSeat{seat}"][1].update(EventType=1, SourceCardId="secret")
    g["Steps"][0]["Actions"][0].update(ActionType=0, SourceCardId="secret")
    assert run(g)["violations"] == {"secret_play": 1}
    g["EventsSeat1"][1]["SourceCardId"] = "UNKNOWN_SECRET"
    assert not run(g)["violations"]
    g["Steps"][0]["State"]["OppPlayed"] = [dict(Id="extra", Count=1)]
    assert run(g)["review"] == {"no_named_play": 1, "retracted_play": 1}
    g["EotSamples"][0]["State"]["OppPlayed"] = [dict(Id="extra", Count=1)]
    report = run(g)
    assert not report["violations"]
    assert report["review"] == {"no_named_play": 1, "retracted_play": 1, "reappeared_play": 1}
    assert report["first"]["reappeared_play"]["cursor"] == 5


def test_plan_and_plain_paired_rollout_detect_even_sub_unit_hidden_changes(tmp_path, monkeypatch):
    deck = Deck(2, "MAGE", Counter({"a": 2}), Counter(), Counter())
    monkeypatch.setattr("deck_pool.decode_deck", lambda code: deck)
    entries = [dict(Label=name, Code=name) for name in ("one", "two")]
    (tmp_path / "plan.json").write_text(json.dumps(dict(Decks=entries, First=2, Pairs=[[0, 1]])))
    first = dict(fixture(), Winner=1, GroupId=0)
    second = dict(fixture(), Winner=2, GroupId=0, Seat=2)
    second["Turn0Samples"][0]["State"]["Dense128"][127] += .001
    second["Steps"][0]["State"]["Tokens"][0]["Attrs"][13] += .001
    (tmp_path / "rollout-0.jsonl").write_text(json.dumps(first) + "\n" + json.dumps(second))
    report = probe.audit([tmp_path])
    assert report["pools"] == [dict(source="plan", size=2)]
    assert report["coverage"]["games"] == 2
    assert report["violations"] == {"opening_class": 1, "opponent_size": 1}
    with pytest.raises(ValueError, match="Overlapping"):
        probe.audit([tmp_path, tmp_path])


def test_saved_population_must_match_explicit_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "decode_deck", lambda code: code)
    expected = tmp_path / "training.json"
    expected.write_text(json.dumps({"A": "one"}))
    assert probe.population(tmp_path, {"B": "two"}, None) == ("plan", ["two"])
    assert probe.population(tmp_path, {"B": "two"}, expected) == ("supplied", ["one"])
    saved = tmp_path / "population.json"
    saved.write_text(expected.read_text())
    assert probe.population(tmp_path, {"B": "two"}, expected) == ("saved", ["one"])
    saved.write_text(json.dumps({"A": "two"}))
    with pytest.raises(ValueError, match="Unexpected public population"):
        probe.population(tmp_path, {"B": "two"}, expected)


def test_frozen_plays_count_replays_and_recompute_prior_without_actual_deck_or_hidden_labels():
    g = fixture()
    for i in (1, 2):
        for seat in (1, 2):
            g[f"EventsSeat{seat}"][i].update(EventType=1, SourceCardId="a", TargetSide=0, TargetCardId="")
        g["Steps"][i - 1]["Actions"][0].update(ActionType=0, SourceCardId="a", TargetCardId="")
    # 两次打出同名牌，即便对手起始牌表里没有它，也必须全部计入。
    state = g["Steps"][3]["State"]
    state["OppPlayed"] = [dict(Id="a", Count=2)]
    state["Dense128"][95] = 1.9 / 1.91
    report = run(g, frozen_plays=True)
    assert not report["violations"] and report["coverage"]["frozen_rows"] == 7
    g["Steps"][3].update(OppHandIds=["a"], OppDeckCounts=[dict(Id="a", Count=1)])
    assert run(g, frozen_plays=True) == report
    state["OppPlayed"] = [dict(Id="a", Count=1), dict(Id="other", Count=1)]
    state["Dense128"][95] = .95
    assert not run(g)["violations"]
    report = run(g, frozen_plays=True)
    assert report["violations"] == {"frozen_plays": 1, "prior": 1}
    assert report["first"]["frozen_plays"] == dict(seed=2, primary=1, seat=1, cursor=5, field="Steps",
                                                   index=3, missing={"a": 1}, extra={"other": 1})


@pytest.mark.parametrize("hidden", ["", "UNKNOWN_SECRET", "JAIL_EVENT_100t"])
def test_frozen_plays_ignore_hidden_plays_and_never_take_the_other_seats_source(hidden):
    g = fixture()
    g["EventsSeat1"][1].update(EventType=1, SourceCardId=hidden)
    g["EventsSeat2"][1].update(EventType=1, SourceCardId="actual")
    g["Steps"][0]["Actions"][0].update(ActionType=0, SourceCardId="actual")
    assert "frozen_plays" not in run(g, frozen_plays=True)["violations"]
    g["Steps"][3]["State"]["OppPlayed"] = [dict(Id="actual", Count=1)]
    assert run(g, frozen_plays=True)["first"]["frozen_plays"]["extra"] == {"actual": 1}


@pytest.mark.parametrize("key", ["Turn0Samples", "Steps", "EotSamples"])
def test_frozen_plays_are_checked_at_each_raw_cursor(key):
    g = fixture()
    for seat in (1, 2):
        g[f"EventsSeat{seat}"][5].update(EventType=1, SourceCardId="future")
    g["Steps"][3]["Actions"][0].update(ActionType=0, SourceCardId="future")
    assert not run(g, frozen_plays=True)["violations"]
    g[key][0]["State"]["OppPlayed"] = [dict(Id="future", Count=1)]
    report = run(g, frozen_plays=True)
    assert report["first"]["frozen_plays"]["field"] == key
    assert report["first"]["frozen_plays"]["extra"] == {"future": 1}

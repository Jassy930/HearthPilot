import numpy as np
import pytest

from opponent_future import Rates, Window, evaluate, fit, score, summarize, windows
from test_opponent_posterior import deck, game


CARDS = set("abcxz")


def window(shown, future):
    return Window("MAGE", 1, frozenset(shown), None if future is None else frozenset(future))


def observed_game():
    g = game()
    history = []
    g.update(EventsSeat1=history, Steps=[])
    for played, counts in [(["a", "UNKNOWN_SECRET", "JAIL_EVENT_100t", ""], {"a": 1}),
                           (["a", "coin", "b", "b"], {"a": 2, "b": 2, "coin": 1}),
                           ([], {"a": 2, "b": 2, "coin": 1})]:
        if history:
            history.append(dict(IsOwn=False, EventType=6))
        history.extend(dict(IsOwn=False, EventType=1, SourceCardId=c) for c in played)
        history.append(dict(IsOwn=True, EventType=1, SourceCardId="private"))
        history.append(dict(IsOwn=False, EventType=6))
        g["Steps"].append(dict(Seat=1, EventCursor=len(history), State=dict(
            OppPlayed=[dict(Id=c, Count=n) for c, n in counts.items()])))
    return g


def test_first_seen_only_and_missing_observation_is_not_a_negative():
    g = observed_game()
    rows = list(windows(g, set("abc")))
    assert rows == [(1, window("a", "b")),
                    (1, Window("MAGE", 3, frozenset(("a", "b", "coin")), frozenset()))]
    g["Steps"].pop()
    assert list(windows(g, set("abc")))[1][1].future is None
    g["Steps"][0]["State"]["OppPlayed"][0]["Count"] = 2
    with pytest.raises(ValueError, match="visible event prefix"):
        list(windows(g, set("abc")))


def test_public_prediction_does_not_take_labels_private_state_or_future():
    original = observed_game()
    changed = observed_game()
    changed.update(EventsSeat2=[], Primary="other", Winner=0)
    changed["Steps"][0].update(OppHandIds=["other"], OppDeckCounts=[{"Id": "x", "Count": 2}])
    changed["Steps"] = changed["Steps"][:1]
    changed["EventsSeat1"][-1].update(EventType=1, SourceCardId="other")
    model = Rates([window("a", "bc"), window("b", "c")])
    first = next(windows(original, set("abc")))[1]
    second = next(windows(changed, set("abc")))[1]
    assert first.future != second.future
    a, b = (model.predict(row.shown, CARDS) for row in (first, second))
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_exclude_revealed_names_missing_targets_and_unseen_cards():
    model = fit([window("a", "b"), window("b", "c"), window("ac", ""), window("a", None)])["MAGE", 1]
    assert model.cards == ["b", "c"]
    # b 和 c 各有两条可观察的新出牌机会。a、c 已见的那条不能当作 c 未出现。
    np.testing.assert_allclose(model.prior, [.5, .5])
    np.testing.assert_allclose(model.predict({"a"}, CARDS)["public"], [.5, 10 / 21])
    for p in model.predict({"b", "c"}, CARDS).values():
        np.testing.assert_array_equal(p, np.zeros(2))
    unknown = score(Rates([]), window("a", "bz"), CARDS)
    assert unknown[:2] == (2, 2) and all(m == (2, 0, False) for m in unknown[2].values())
    report = summarize([(1, unknown), (1, None)])
    assert report["seeds"] == report["censored"] == 1 and report["gain_over_prior"]["ci95"] is None
    assert summarize([(2, None)]) == dict(rows=1, complete=0, censored=1)


def test_held_and_validation_rows_never_enter_future_prior():
    decks = {"A #1": deck("aaabb"), "A #2": deck("aaabc"), "D #1": deck("dddee")}
    pairs = {11: ("A #1", "D #1"), 10: ("A #1", "D #1"), 12: ("A #2", "D #1")}
    samples = [(11, "A #1", window("a", "b")), (12, "A #2", window("a", "x")),
               (10, "A #1", window("a", "x"))]
    report = evaluate(decks, pairs, samples, {12}, CARDS)
    assert report["train_games"] == 2
    for split in ("validation", "held_variant"):
        row = report["metrics"][split][1]
        assert row["outside_pool"] == 1 and row["public"]["brier_sum"] == 2


def test_noncollectible_control_keeps_only_coin_evidence_and_masks_seen_targets():
    model = Rates([window(("coin",), "ab"), window("a", "c")])
    p = model.predict({"coin", "a"}, CARDS)
    q = model.predict({"coin"}, CARDS)
    assert all(values[0] == 0 for values in p.values())
    np.testing.assert_array_equal(p["noncollectible"][1:], q["public"][1:])
    assert p["noncollectible"][1] > p["public"][1]

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from deck_pool import Deck
from eval_opponent import card_error, card_limits, evaluate, paired_gain, read_data, train
from opponent_posterior import PublicView, calibrate, fit, monotone_rates, predict, public_views


def deck(cards):
    return Deck(2, "MAGE", Counter(cards), Counter(), Counter())


def game(seat=1):
    openings = [dict(Seat=s, State=dict(Dense128=[0] * 127 + [4/14], OwnDeck=["private"])) for s in (1, 2)]
    history = [dict(IsOwn=False, EventType=k, SourceCardId="hidden") for k in (1, 5, 8, 10, 6)]
    history += [dict(IsOwn=True, EventType=2), dict(IsOwn=False, EventType=4)]
    steps = [dict(Seat=s, EventCursor=5, OppHandIds=["private"], OppDeckCounts=[],
                  State=dict(OppPlayed=[dict(Id="a", Count=2), dict(Id="b", Count=1)])) for s in (1, 2)]
    return dict(Seed=10, Seat=seat, GroupId=0, Winner=1, Primary="A", Opponent="B", Turn0Samples=openings,
                EventsSeat1=history, EventsSeat2=deepcopy(history), Steps=steps)


OPEN = PublicView("MAGE", 0, (), (0,) * 6)
PLAY = PublicView("MAGE", 1, (("a", 2), ("b", 1)), (1, 0, 0, 0, 0, 0))


class OpponentTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c = deck("aabbcc"), deck("dddeef"), deck("aabbcg")
        self.attack = PLAY._replace(played=(("d", 1),), actions=(0, 2, 0, 0, 0, 0))
        self.train = [(OPEN, self.a), (OPEN, self.b), (PLAY, self.a), (self.attack, self.b)] * 8
        self.pools = fit(self.train)
        self.cal = calibrate(self.pools, self.train)

    def test_hidden_info_labels_order_and_future_do_not_change_predictions(self):
        original = game()
        altered = deepcopy(original)
        altered.update(Seed=123, Winner=2, Primary="X", Opponent="Y", DeckID="unknown", EventsSeat2=[])
        altered["Steps"] = altered["Steps"][:1]
        step = altered["Steps"][0]
        step.update(OppHandIds=["x"], OppDeckCounts=[dict(Id="y", Count=2)], Actions=[], SearchQ=[7], ChosenIdx=9)
        step["State"]["OppPlayed"].reverse()
        altered["Turn0Samples"][0]["State"].update(OwnDeck=[], Tokens=[])
        for event in altered["EventsSeat1"]:
            event.update(SourceCardId="changed", TargetCardId="z", Delta6=[99] * 6)
        altered["EventsSeat1"][5] = dict(EventType=4, IsOwn=False)
        for g in (original, altered):
            views = [v for seat, v in public_views(g) if seat == 1]
            self.assertEqual(views, [OPEN, PLAY])
        first = predict(self.pools, self.cal, PLAY)[1]
        second = predict(self.pools, self.cal, views[-1])[1]
        for key, p in first.items():
            np.testing.assert_array_equal(p, second[key])
            self.assertAlmostEqual(p.sum(), 1)
        self.assertGreater(first["joint"][0], first["joint"][1])
        self.assertGreater(predict(self.pools, self.cal, self.attack)[1]["joint"][1], first["joint"][1])
        altered["Steps"][0]["EventCursor"] = 8
        with self.assertRaisesRegex(ValueError, "cursor"):
            list(public_views(altered))

    def test_public_action_and_card_ablation_are_independent(self):
        def scores(view):
            return predict(self.pools, self.cal, view)[1]

        original = scores(PLAY)
        attack = scores(PLAY._replace(actions=self.attack.actions))
        different_card = scores(PLAY._replace(played=self.attack.played))
        np.testing.assert_array_equal(original["prior"], attack["prior"])
        np.testing.assert_array_equal(original["plays"], attack["plays"])
        np.testing.assert_array_equal(original["actions"], different_card["actions"])
        self.assertGreater(original["actions"][0], attack["actions"][0])
        self.assertGreater(original["plays"][0], different_card["plays"][0])
        initial = scores(OPEN)
        for p in initial.values():
            np.testing.assert_array_equal(p, initial["prior"])

    def test_unknown_calibration_removes_nearby_decks_and_keeps_nonzero_mass(self):
        pools = fit(self.train + [(OPEN, self.c)])
        calibration = calibrate(pools, [(PLAY, self.a)] * 5)
        self.assertEqual(calibration["miss_counts"][1], [[5, 0, 0], [0, 0, 5]])
        unknown = PLAY._replace(played=(("q", 2),))
        for view in (OPEN, PLAY, unknown):
            _, predictions = predict(pools, calibration, view)
            for p in predictions.values():
                self.assertTrue(np.all(p > 0))
                self.assertAlmostEqual(p.sum(), 1.)
        self.assertGreater(predict(pools, calibration, unknown)[1]["joint"][-1],
                           predict(pools, calibration, PLAY)[1]["joint"][-1])
        self.assertEqual(predict(pools, calibration, OPEN._replace(hero="ROGUE"))[1]["joint"].tolist(), [1.])

    def test_observed_only_changes_unknown_mass_and_does_not_learn_from_future_turns(self):
        generated = PLAY._replace(played=(("a", 3), ("coin", 1)))
        later = generated._replace(turns=3, played=(("x", 1),))
        pools = fit(self.train + [(generated, self.a), (later, self.a)])
        pool = pools["MAGE"]
        self.assertEqual(pool.unexplained(generated).tolist(), [0, 2])
        self.assertEqual(pool.unexplained(later._replace(turns=1)).tolist(), [1, 1])
        self.assertEqual(pool.unexplained(later).tolist(), [0, 1])
        cal = calibrate(pools, [(generated, self.a)] * 5)
        self.assertEqual(cal["observed_counts"][1], [[5, 0, 0], [0, 0, 5]])
        self.assertEqual(cal["miss_counts"][1], [[0, 0, 5], [0, 0, 5]])
        scores = predict(pools, cal, generated)[1]
        old, new = scores["joint"], scores["observed"]
        self.assertLess(new[-1], old[-1])
        np.testing.assert_allclose(new[:-1] / (1 - new[-1]), old[:-1] / (1 - old[-1]))
        for hist in ([[9, 1, 1], [1, 9, 1]], [[9, 9, 1], [9, 1, 9]]):
            p = monotone_rates(np.array(hist))
            self.assertTrue(0 < p[0] <= p[1] <= p[2] < 1)

    def test_splits_calibration_and_candidate_set_ignore_held_and_validation(self):
        decks = {"A #1": self.a, "B #1": self.b, "A #2": self.c, "D #1": deck("xyzxyz")}
        pairs = {12: ("A #1", "B #1"), 11: ("A #1", "B #1"), 10: ("A #1", "B #1"),
                 21: ("A #2", "D #1"), 20: ("A #1", "D #1")}
        held = {20, 21}
        samples = [(s, label, view) for s, pair in pairs.items() for label in pair
                   for view in (OPEN, PLAY if label.startswith("A") else self.attack) for _ in range(2)]
        p, c, seeds = train(decks, pairs, samples, held)
        self.assertEqual(seeds, {11, 12})
        self.assertEqual(set(p["MAGE"].index), {self.a.key(), self.b.key()})
        changed = [(s, label, v if s in seeds else self.attack) for s, label, v in samples]
        p2, c2, _ = train(decks | {"D #1": deck("foobar")}, pairs, changed, held)
        self.assertEqual(c, c2)
        self.assertEqual(p["MAGE"].observed, p2["MAGE"].observed)
        np.testing.assert_array_equal(predict(p, c, PLAY)[1]["joint"], predict(p2, c2, PLAY)[1]["joint"])
        result = evaluate(decks, pairs, samples, held)["metrics"]
        self.assertEqual(result["validation"][1]["rows"], 4)
        self.assertEqual(result["held_seen"][1]["rows"], 2)
        self.assertEqual(result["held_variant"][1]["rows"], 2)
        self.assertEqual(result["held_new_archetype"][1]["rows"], 4)
        with self.assertRaisesRegex(ValueError, "Missing held-out"):
            train(decks, pairs, samples, held | {555})

    def test_seat_assignment_and_incomplete_data(self):
        with TemporaryDirectory() as folder, patch("deck_pool.decode_deck", side_effect=deck):
            d = Path(folder)
            (d / "plan.json").write_text(json.dumps(dict(First=10, Pairs=[[0, 1]],
                Decks=[dict(Label="A", Code="aabbcc"), dict(Label="B", Code="dddeef")])))
            (d / "warm.jsonl").write_text("ignore")
            path = d / "rollout-0.jsonl"
            lines = [json.dumps(game(s)) + "\n" for s in (1, 2)]
            path.write_text("".join(lines))
            samples = read_data([d])[-1]
            self.assertEqual([label for s, label, view in samples if view.turns], ["B", "A", "A", "B"])
            for malformed in (lines[0], lines[0] * 2, lines[0] + lines[1].replace('"B"', '"wrong"')):
                path.write_text(malformed)
                with self.assertRaises(ValueError):
                    read_data([d])

    def test_card_error_excludes_revealed_ids_and_scores_out_of_pool_cards(self):
        candidates, predictions = predict(self.pools, self.cal, PLAY)
        known = card_error(candidates, predictions, PLAY, self.a)
        for label, delta in ((deck("cc"), 0.), (deck("ccx"), 1.)):
            for k, v in card_error(candidates, predictions, PLAY, label).items():
                self.assertAlmostEqual(v - known[k], delta)
        ci = paired_gain(np.array([0., 0., 1., 1.]), np.array([0, 0, 1, 1]))
        np.testing.assert_allclose(ci["ci95"], [.5 - .98, .5 + .98])
        self.assertIsNone(paired_gain(np.ones(2), np.zeros(2, dtype=int))["ci95"])

    def test_card_limits_exclude_revealed_names_and_count_forced_errors(self):
        candidates = [deck("abc"), deck("adc")]
        target = deck("bdx")
        # a 已被打出但不在真表中，c 在所有候选中却不在真表，x 没有候选覆盖。
        self.assertEqual(card_limits(candidates, PLAY, target), (True, 1, 1))
        revealed = PLAY._replace(played=(("b", 2), ("d", 1), ("x", 1)))
        self.assertEqual(card_limits(candidates, revealed, target), (False, 0, 2))
        self.assertEqual(card_limits([], PLAY, target), (False, 2, 0))
        both = PLAY._replace(played=(("b", 1), ("d", 1)))
        self.assertEqual(card_limits(candidates, both, target), (False, 1, 2))

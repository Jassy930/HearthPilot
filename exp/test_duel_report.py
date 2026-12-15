from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from deck_pool import Deck, read_plan, similar_groups
from duel_report import analyze, exposure, training_pairs


def deck(cards, hero="MAGE", sides=()):
    return Deck(2, hero, Counter(cards), Counter(), Counter(sides))


class DuelReportTests(unittest.TestCase):
    def test_similarity_connects_indirect_neighbors_without_splitting_sideboards(self):
        decks = dict(a=deck("aabbcc"), b=deck("bbccdd"), c=deck("ccddee"),
                     d=deck("aabbcc", "DRUID"), e=deck("aabbcc", sides=[("a", "x")]),
                     f=deck("abcxyz"), g=deck("ccbbaa"))
        self.assertEqual(similar_groups(decks), dict(a="a", b="a", c="a", d="d", e="a", f="f", g="a"))
        self.assertNotEqual(decks["a"].key(), decks["e"].key())
        self.assertEqual(decks["a"].key(), decks["g"].key())
        classify, n, k = exposure({1: ("a", "d"), 2: ("b", "d")}, {x: d.key() for x, d in decks.items()})
        self.assertEqual((n, k), (3, 2))
        self.assertEqual(classify("d", "g"), "seen_pair")
        self.assertEqual(classify("a", "b"), "new_pair")
        self.assertEqual(classify("a", "e"), "unseen_deck")

    def test_train_does_not_include_validation_or_evaluation_seeds(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "plan.json"
            data = (Path(__file__).resolve().parents[1] / "native/hsguru-37.2.2-20261214.tsv").read_text()
            a, b = data.splitlines()[1:3]
            labels = [dict(Label=l, Code=row.split()[-1]) for l, row in zip("ab", (a, b))]
            plan = dict(First=9, Decks=labels, Pairs=[[1, 0], [1, 1]])
            path.write_text(json.dumps(plan))
            self.assertEqual(training_pairs([path], {}, {}), {9: ("b", "a")})
            for paths, evaluation in (([path, path], {}), ([path], {10: ("a", "b")})):
                with self.assertRaises(ValueError):
                    training_pairs(paths, {}, evaluation)
            plan["Pairs"][1][1] = -1
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                read_plan(path, {})

    def setUp(self):
        self.plan = {1: ("A #1", "B #2"), 2: ("A #1", "B #2")}
        self.train = {5: ("B #2", "A #1")}
        self.decks = {"A #1": deck("aba"), "B #2": deck("abb", "DRUID")}
        self.primary = [dict(Seed=seed, Seat=seat, Winner=seat if seed == 1 else 3 - seat,
                             Primary="A #1", Opponent="B #2", Turns=2, Steps=seat, AvgDecisionMs=seat)
                        for seed in (1, 2) for seat in (1, 2)]
        self.swapped = [dict(r, Winner=3 - r["Winner"], AvgDecisionMs=4) for r in self.primary]
        self.swapped[-1]["Winner"] = 0

    def run_report(self):
        return analyze(self.plan, self.train, self.decks, self.primary, self.swapped)

    def test_candidate_seat_swaps_but_time_is_always_for_primary(self):
        report = self.run_report()
        self.assertEqual(report["total"], dict(seeds=2, games=8, wins=4, draws=1, losses=3, winrate=.5, ci95=[0, 1]))
        self.assertEqual(report["timing"]["candidate"], dict(decisions=6, avg_decision_ms=5/3))
        self.assertEqual(report["timing"]["baseline"]["avg_decision_ms"], 4)
        self.assertEqual(report["archetype_matrix"]["B"]["A"]["draws"], 1)
        self.assertEqual(report["class_matrix"]["MAGE"]["DRUID"]["draws"], 0)
        self.assertEqual(report["exact"]["seen_pair"], report["total"])

    def test_incomplete_or_invalid_round_is_rejected(self):
        for field, value in (("Seat", 2), ("Error", "bad"), ("Winner", -1), ("Primary", "B #2"),
                             ("AvgDecisionMs", float("nan"))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.swapped[0] = dict(self.primary[0], **{field: value})
                self.run_report()
        self.swapped.pop(0)
        with self.assertRaises(ValueError):
            self.run_report()

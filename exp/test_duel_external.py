"""同版独立牌池从训练池取得公开先验，使用纯合成牌码和四局记录。"""

from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deck_pool import Deck
import duel_report


def deck(code):
    return Deck(2, "MAGE", Counter(code), Counter(), Counter())


def plan(folder, first, pool):
    folder.mkdir()
    path = folder / "plan.json"
    path.write_text(json.dumps(dict(First=first, Decks=[dict(Label=k, Code=v) for k, v in pool.items()],
                                    Pairs=[[0, 1]])))
    return path


class ExternalPoolTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.training = {"A #1": "abcde", "B #1": "fghij", "C #1": "klmno"}
        self.external = {"unclassified #1": "pqrst", "unclassified #2": "uvwxy"}
        self.train = plan(root / "train", 1, self.training)
        self.a, self.b = root / "first", root / "second"
        for folder in (self.a, self.b):
            plan(folder, 91, self.external)
            (folder / "population.json").write_text(json.dumps(self.training))
            for side in ("primary", "opponent"):
                rows = [dict(Seed=91, Seat=seat, FirstSeat=1, Winner=0, Steps=1, Turns=2, AvgDecisionMs=1,
                             Primary="unclassified #1", Opponent="unclassified #2") for seat in (1, 2)]
                (folder / f"{side}-0.jsonl").write_text("\n".join(map(json.dumps, rows)))

    def report(self):
        cli = ["report", str(self.a / "plan.json"), "--training", str(self.train), "--compare-run", str(self.b),
               "--primary", str(self.a / "primary-0.jsonl"), "--opponent", str(self.a / "opponent-0.jsonl")]
        with patch("deck_pool.decode_deck", deck), patch("sys.argv", cli), redirect_stdout(io.StringIO()) as out:
            duel_report.main()
        return json.loads(out.getvalue())

    def test_implicit_training_inventory_includes_the_unused_deck(self):
        report = self.report()
        self.assertEqual(report["similar"]["unseen_deck"]["games"], 4)
        self.assertNotIn("archetype", report)
        self.assertEqual(report["paired"]["total"]["delta"], 0.)
        (self.train.parent / "population.json").write_text(json.dumps(self.external))
        with self.assertRaisesRegex(ValueError, "population"):
            self.report()

    def test_both_candidates_cannot_use_the_same_wrong_prior(self):
        for prior in (None, self.external, dict(list(self.training.items())[:2])):
            for folder in (self.a, self.b):
                path = folder / "population.json"
                if prior is None:
                    path.unlink()
                else:
                    path.write_text(json.dumps(prior))
            with self.subTest(prior=prior), self.assertRaisesRegex(ValueError, "population"):
                self.report()

    def test_reject_training_neighbor_or_repeated_external_group_even_if_not_played(self):
        for code in ("klmnz", "pqrsz"):
            for folder in (self.a, self.b):
                path = folder / "plan.json"
                data = json.loads(path.read_text())
                data["Decks"] = data["Decks"][:2] + [dict(Label="unclassified #3", Code=code)]
                path.write_text(json.dumps(data))
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "independent"):
                self.report()

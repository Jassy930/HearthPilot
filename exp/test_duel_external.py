"""同版独立牌池从训练池取得公开先验，使用纯合成牌码和四局记录。"""

from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from string import ascii_letters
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

    def report(self, frozen=None, *, compare=True, reverse=False):
        first, second = self.a / "primary-0.jsonl", self.a / "opponent-0.jsonl"
        if reverse:
            first, second = second, first
        cli = ["report", str(self.a / "plan.json"), "--training", str(self.train),
               "--primary", str(first), "--opponent", str(second)]
        if compare:
            cli.extend(["--compare-run", str(self.b)])
        if frozen:
            cli.extend(["--frozen-plan", str(frozen)])
        with patch("deck_pool.decode_deck", deck), patch("sys.argv", cli), redirect_stdout(io.StringIO()) as out:
            duel_report.main()
        return json.loads(out.getvalue())

    def test_frozen_plan_catches_a_shared_37_of_38_subset_before_scores(self):
        pool = {f"unclassified #{i}": c * 5 for i, c in enumerate(ascii_letters[:38], 1)}
        frozen = plan(self.a.parent / "frozen", 91, pool)
        data = json.loads(frozen.read_text())
        for folder in (self.a, self.b):
            (folder / "plan.json").write_text(json.dumps(data, indent=2, sort_keys=True))
        for compare in (False, True):
            self.assertEqual(self.report(frozen, compare=compare), self.report(compare=compare))
        # 只改参照，再让两组共同缺少同一套未抽中的牌。旧报告仍能对上所有实战记录。
        data["Decks"].pop()
        for folder in (self.b, self.a):
            (folder / "plan.json").write_text(json.dumps(data))
            with patch("duel_report.records", side_effect=AssertionError("read scores")):
                with self.assertRaisesRegex(ValueError, "evaluation plan"):
                    self.report(frozen)
        self.assertEqual(self.report()["total"]["games"], 4)
        with self.assertRaisesRegex(ValueError, "evaluation plan"):
            self.report(frozen, compare=False)

    def test_frozen_plan_binds_raw_codes_deck_order_and_ordered_seed_pairs(self):
        frozen = plan(self.a.parent / "frozen", 91, self.external)
        data = json.loads(frozen.read_text())
        a, b = data["Decks"]
        for change in (dict(Decks=[dict(a, Label="unclassified #9"), b]),
                       dict(Decks=[dict(a, Code=a["Code"][::-1]), b]),
                       dict(Decks=[b, a], Pairs=[[1, 0]]), dict(First=92),
                       dict(Pairs=[[1, 0]]), dict(Pairs=[[0, 1], [0, 0]])):
            frozen.write_text(json.dumps(dict(data, **change)))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "evaluation plan"):
                self.report(frozen)
        pairs = [[0, 1], [0, 0]]
        frozen.write_text(json.dumps(dict(data, Pairs=pairs)))
        (self.a / "plan.json").write_text(json.dumps(dict(data, Pairs=pairs[::-1])))
        with self.assertRaisesRegex(ValueError, "evaluation plan"):
            self.report(frozen, compare=False)

    def test_run_plans_cannot_certify_themselves_or_an_unbound_second_round(self):
        for folder in (self.a, self.b):
            with self.assertRaisesRegex(ValueError, "separate"):
                self.report(folder / "plan.json")
        frozen = plan(self.a.parent / "frozen", 91, self.external)
        with self.assertRaisesRegex(ValueError, "primary round"):
            self.report(frozen, reverse=True)
        (self.b / "plan.json").unlink()
        swap = self.a / "opponent-0.jsonl"
        swap.unlink()
        swap.symlink_to(self.b / swap.name)
        self.assertEqual(self.report(compare=False)["total"]["games"], 4)
        with self.assertRaisesRegex(ValueError, "Missing evaluation plan"):
            self.report(frozen, compare=False)

    def test_frozen_population_when_archived_must_match_the_actual_prior(self):
        frozen = plan(self.a.parent / "frozen", 91, self.external)
        prior = frozen.parent / "population.json"
        prior.write_text(json.dumps(self.training))
        self.assertEqual(self.report(frozen), self.report())
        prior.write_text(json.dumps(self.external))
        with self.assertRaisesRegex(ValueError, "population"):
            self.report(frozen)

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

"""小前缀、扩量和实战用不同的合成种子，所有评测均为同一四局排表。"""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from duel_repeats import run
from test_duel_external import deck, plan


class ScaleDuelTests(unittest.TestCase):
    def setUp(self):
        self.root = root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("deck_pool.decode_deck", deck))
        pool = dict(A="abcde", B="fghij", C="klmno", D="pqrst", E="vwxyz", alias="edcba")

        def make(folder, first, pairs):
            path = plan(folder, first, pool)
            path.write_text(json.dumps(dict(json.loads(path.read_text()), Pairs=pairs)))
            return path

        # A/B、C/D 都见过。B/C 扩量才见，A/C 和 B/D 只进过普通验证。
        self.small = make(root / "small", 10, [[2, 5], [0, 1], [2, 3]])
        self.extra = make(root / "extra", 20, [[3, 1], [2, 1]])
        self.pair = [(42, root / "ref", root / "cur")]
        self.args = dict(training=[self.small], additional_training=[self.extra], pair=self.pair,
                         opponent="fixed", conditions="synthetic")
        for folder in self.pair[0][1:]:
            pairs = [[1, 5], [1, 2], [0, 2], [1, 3], [3, 0], [0, 3], [0, 4]]
            make(folder, 100, pairs)
            for swap, prefix in enumerate(("primary", "opponent")):
                rows = []
                for seed, (a, b) in enumerate(pairs, 100):
                    for seat in (1, 2):
                        wins = folder.name == "cur" and seed in (101, 104)
                        rows.append(dict(Seed=seed, Seat=seat, FirstSeat=1, Winner=(3 - seat if swap else seat) if wins else 0,
                                         Steps=1, Turns=2, AvgDecisionMs=1, Primary=list(pool)[a], Opponent=list(pool)[b]))
                (folder / f"{prefix}-0.jsonl").write_text("\n".join(map(json.dumps, rows)))

    def test_transitions_and_common_unseen_remove_both_validation_sets(self):
        one = run(**self.args)
        self.assertIsNone(one["training_sd"])
        groups = one["shared_groups"]
        exact = groups["exact"]
        self.assertEqual(sum(row["seeds"] for row in exact.values()), 7)
        self.assertEqual(exact["seen_pair->seen_pair"]["seeds"], 1)
        self.assertEqual(exact["unseen_deck->unseen_deck"]["seeds"], 1)
        self.assertEqual(exact["new_pair->seen_pair"]["delta"], 1.)
        self.assertIsNone(exact["new_pair->seen_pair"]["ci95"])
        self.assertEqual(exact["new_pair->new_pair"]["delta"], .25)
        strict = groups["new_pair_no_validation"]
        self.assertEqual((strict["seeds"], strict["delta"]), (2, .5))
        self.pair.append((43, *(shutil.copytree(d, self.root / "again" / d.name) for d in self.pair[0][1:])))
        self.assertEqual(run(**self.args)["shared_groups"], groups)

    def test_holdout_exposure_does_not_count_as_training_or_validation(self):
        small, large = self.root / "held-small", self.root / "held-large"
        small.write_text("[10]")
        large.write_text("[10,20]")
        for folder in (self.small.parent, self.extra.parent, *self.pair[0][1:]):
            (folder / "population.json").write_text('{"A":"abcde","B":"fghij","C":"klmno","D":"pqrst"}')
        result = run(**self.args, holdout_seeds=small, expanded_holdout_seeds=large)
        self.assertEqual(result["shared_groups"]["new_pair_no_validation"]["seeds"], 4)
        large.write_text("[20]")
        with self.assertRaisesRegex(ValueError, "holdout"):
            run(**self.args, holdout_seeds=small, expanded_holdout_seeds=large)

    def test_reject_reused_seed_wrong_population_and_changed_holdout(self):
        with self.assertRaisesRegex(ValueError, "Reused seed"):
            run(**dict(self.args, additional_training=[self.small]))
        for folder in self.pair[0][1:]:
            (folder / "population.json").write_text('{"A":"abcde"}')
        with self.assertRaisesRegex(ValueError, "population"):
            run(**self.args)
        held = self.root / "held.json"
        held.write_text("[10]")
        with self.assertRaisesRegex(ValueError, "holdout"):
            run(**self.args, expanded_holdout_seeds=held)

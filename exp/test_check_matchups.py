import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_matchups import check


class CheckMatchups(unittest.TestCase):
    def setUp(self):
        self.plan = {"Decks": [{"Label": "A"}, {"Label": "B"}], "First": 42, "Pairs": [[1, 0], [0, 0]]}
        self.games = [dict(Seed=seed, Seat=seat, GroupId=group, Primary="B" if seed == 42 else "A",
                           Opponent="A", Winner=1, Steps=[
                               dict(Seat=i, Actions=[{}, {}], ChosenIdx=0, SearchQ=[1., 2.],
                                    SearchVisits=[10, 6], RootValueLogit=0.) for i in (1, 2)])
                      for seed in (42, 43) for seat in (1, 2) for group in (0, 1)]

    def test_groups_and_mirror(self):
        stats = check(self.plan, map(json.dumps, reversed(self.games)), 2)
        self.assertEqual((stats["games"], stats["mirrors"], stats["search_steps"]), (8, 4, 16))
        self.assertEqual(stats["search_visits"], 256)

    def test_partial_and_duplicate(self):
        for games in (self.games[:-1], self.games[:-1] + self.games[:1]):
            with self.assertRaises(ValueError):
                check(self.plan, map(json.dumps, games), 2)

    def test_invalid_decisions(self):
        for change in (dict(Seat=1), dict(ChosenIdx=2), dict(ChosenIdx=.5), dict(SearchQ=[float("nan"), 1.]),
                       dict(SearchVisits=[1, -1]), dict(SearchVisits=[2**31, 1]), dict(SearchVisits=[0, 0])):
            step = self.games[0]["Steps"][1]
            self.games[0]["Steps"][1] = dict(step, **change)
            with self.assertRaises(ValueError):
                check(self.plan, map(json.dumps, self.games), 2)
            self.games[0]["Steps"][1] = step

    def test_wrong_matchups(self):
        self.games[0]["Primary"] = "A"
        with self.assertRaisesRegex(ValueError, "Wrong decks"):
            check(self.plan, map(json.dumps, self.games), 2)
        self.plan["Pairs"][0][0] = -1
        with self.assertRaisesRegex(ValueError, "Invalid match plan"):
            check(self.plan, map(json.dumps, self.games), 2)

    def test_native(self):
        binary = Path(__file__).resolve().parents[1] / "native/build/check_matchups"
        if not binary.exists():
            self.skipTest("make -C native build/check_matchups")
        with tempfile.TemporaryDirectory() as tmp:
            plan, a, b = (Path(tmp) / name for name in ("plan.json", "a.jsonl", "b.jsonl"))
            plan.write_text(json.dumps(self.plan))
            a.write_text("\n".join(map(json.dumps, self.games[::2])), encoding="utf-8-sig")

            def run(games):
                b.write_text("\n".join(map(json.dumps, games)))
                return subprocess.run([binary, plan, b, a, "--group-k", "2"], capture_output=True, text=True)

            odd = self.games[1::2]
            self.assertEqual(json.loads(run(odd).stdout), check(self.plan, map(json.dumps, self.games), 2))
            step = odd[0]["Steps"][1]
            step["SearchVisits"] = [0, 0]
            odd[0]["Steps"].append(dict(step, SearchVisits=[1, 1]))
            stats = json.loads(run(odd).stdout)
            self.assertEqual(stats, check(self.plan, map(json.dumps, self.games), 2))
            self.assertEqual((stats["zero_visit_steps"], stats["search_visits"]), (1, 242))
            odd[0]["Steps"].pop()
            self.assertEqual(run(odd).returncode, 1)
            step["SearchVisits"] = [10, 6]
            for games in (odd[:-1], odd + odd[:1], [dict(odd[0], Seat=1.5), *odd[1:]],
                          [dict(odd[0], Opponent="B"), *odd[1:]]):
                result = run(games)
                self.assertEqual(result.returncode, 1)
                self.assertFalse(result.stdout)
            for change in (dict(ChosenIdx=2), dict(SearchQ=[float("nan"), 1.]), dict(SearchVisits=[1, -1]),
                           dict(SearchVisits=[2**31, 1])):
                odd[0]["Steps"][1] = dict(step, **change)
                self.assertEqual(run(odd).returncode, 1)


if __name__ == "__main__":
    unittest.main()

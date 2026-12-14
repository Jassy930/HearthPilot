import json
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

    def test_partial_and_duplicate(self):
        for games in (self.games[:-1], self.games[:-1] + self.games[:1]):
            with self.assertRaises(ValueError):
                check(self.plan, map(json.dumps, games), 2)

    def test_invalid_decisions(self):
        for change in (dict(Seat=1), dict(ChosenIdx=2), dict(ChosenIdx=.5), dict(SearchQ=[float("nan"), 1.]),
                       dict(SearchVisits=[1, -1]), dict(SearchVisits=[0, 0])):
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


if __name__ == "__main__":
    unittest.main()

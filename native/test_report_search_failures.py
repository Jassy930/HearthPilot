import json
import unittest

from report_search_failures import report


def rollout():
    pick = {"SourceCardId": "BE_851", "ActionType": 4}
    end = {"SourceCardId": "", "ActionType": 5}

    def step(actions, visits):
        return {"Seat": 1, "Turn": 3, "Actions": actions, "SearchVisits": visits}

    return [json.dumps({"Seed": 3, "Seat": 2, "GroupId": 0,
                        "Steps": [step([end], None), step([pick, pick], [0, 0]),
                                  step([end, pick], [0, 1]), step([end, pick], [0, 0])]})]


class ProbeReport(unittest.TestCase):
    def test_single_thread(self):
        result = report(rollout(), ["HP_SEARCH 2 simulation KeyNotFound/NormalizedHalf"] * 16 +
                        ["HP_SEARCH 3 private NotSupported/Discarded", "HP_SEARCH_TOTAL 4 1 17"], details=True)
        self.assertEqual(result["zero_by_choice_source"], {"BE_851": 1, "other": 1})
        self.assertEqual(result["zero_by_observed_exception"], {"simulation": 1, "unattributed": 1})
        self.assertEqual(result["exceptions"]["simulation/KeyNotFound/NormalizedHalf"], 16)
        self.assertEqual(result["search_steps"], 1)
        self.assertEqual(result["search_visits"], 1)
        self.assertEqual([(x["root"], x["step"], x["visits"]) for x in result["details"]],
                         [(2, 1, 0), (3, 2, 1), (4, 3, 0)])

    def test_no_correlation_in_parallel(self):
        result = report(rollout(), ["HP_SEARCH 1 private Test", "HP_SEARCH_TOTAL 4 2 1"], details=True)
        self.assertFalse(result["aligned"])
        self.assertEqual(result["exceptions"], {"private/Test": 1})
        self.assertNotIn("zero_by_observed_exception", result)
        self.assertTrue(all(x["exceptions"] is None for x in result["details"]))
        self.assertNotIn("exceptions", report(rollout()))

    def test_bad_log(self):
        totals = "HP_SEARCH_TOTAL 4 1 1"
        for log in ([], [totals], [totals, totals], ["HP_SEARCH_TOTAL 3 1 0"], ["HP_SEARCH 2 private X"],
                    ["HP_SEARCH 0 private X", totals], ["HP_SEARCH 5 private X", totals],
                    ["HP_SEARCH 1 private X", totals], [totals, "HP_SEARCH 2 simulation X"]):
            with self.subTest(log=log), self.assertRaises(ValueError):
                report(rollout(), log)

    def test_bad_visits_are_not_zero(self):
        game = json.loads(rollout()[0])
        for values in ([], [-1, 1], [False, 0]):
            game["Steps"][1]["SearchVisits"] = values
            with self.subTest(values=values), self.assertRaises(ValueError):
                report([json.dumps(game)])

    def test_coverage_uses_only_earlier_choices_of_the_same_actor(self):
        def pick(seat, card, targets, visits, chosen=0):
            actions = [{"ActionType": 4, "SourceCardId": card, "TargetCardId": target} for target in targets]
            return dict(Seat=seat, Turn=3, Actions=actions, ChosenIdx=chosen, SearchVisits=visits)

        game = dict(Seed=7, Seat=1, GroupId=0, Steps=[
            pick(1, "JAIL_EVENT_100", ["BE_851", "EDR_209"], [2, 3], 1),
            pick(2, "EDR_209", ["a", "b"], [1, 0]),
            pick(1, "EDR_209", ["a", "b"], [0, 0]),
            pick(1, "BE_851", ["a", "b"], [0, 0]),
            pick(1, "BE_851", ["c", "c"], [4, 5]),
            pick(1, "BE_553", ["a"], None),
            pick(1, "BE_553", ["b", "b"], [1, 0]),
        ])
        second = dict(Seed=8, Seat=1, GroupId=0, Steps=[game["Steps"][2]])
        result = report(map(json.dumps, (game, second)), coverage=True, details=True)
        groups = result["coverage"]
        self.assertEqual(groups["EDR_209"], dict(steps=3, zero=2, distinct_targets_steps=3, distinct_targets_zero=2,
                                                after_watfin_steps=1, after_watfin_zero=1))
        self.assertEqual(groups["BE_851"], dict(steps=2, zero=1, continued_steps=1, continued_zero=0,
                                               distinct_targets_steps=1, distinct_targets_zero=1))
        self.assertEqual(groups["BE_553"], dict(steps=1, zero=0, continued_steps=1, continued_zero=0))
        self.assertEqual([x["root"] for x in result["details"]], [3, 4, 8])


if __name__ == "__main__":
    unittest.main()

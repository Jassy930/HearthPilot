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


if __name__ == "__main__":
    unittest.main()

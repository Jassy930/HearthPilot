from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deck_holdout import held_seeds, independent_pool, public_population
from deck_pool import Deck, read_holdout, read_plan, similar_groups
from duel_report import (analyze, check_native_result, check_paired_inputs, compare_run, exposure, main,
                         paired_rates, training_pairs)
from duel_table import groups, matrix, summary


def deck(cards, hero="MAGE", sides=()):
    return Deck(2, hero, Counter(cards), Counter(), Counter(sides))


class DuelReportTests(unittest.TestCase):
    def test_holdout_closes_groups_and_excludes_either_side(self):
        decks = {"A #1": deck("aabbcc"), "B #2": deck("bbccdd"), "B #3": deck("ccddee"),
                 "C #4": deck("aaabbb", "DRUID"), "C #5": deck("cccddd", "DRUID")}
        pairs = {8: ("A #1", "C #5"), 9: ("C #5", "B #2"), 10: ("B #3", "B #3"), 11: ("C #4", "C #5")}
        self.assertEqual(held_seeds(pairs, decks, ["A #1"], []), [8, 9, 10])
        self.assertEqual(held_seeds(pairs, decks, [], ["C"]), [8, 9, 11])
        for labels in ([], ["D"], ["A", "C"]):
            with self.assertRaises(ValueError):
                held_seeds(pairs, decks, [], labels)
        with patch("deck_holdout.decode_deck", side_effect=deck):
            tsv = independent_pool({"A #1": decks["A #1"]}, ["bbccdd", "ccddee", "xxxxxx", "xxxxxy", "zzzzzz"])
            self.assertEqual(tsv.splitlines()[1:], ["3\tunclassified\t1\txxxxxx", "5\tunclassified\t1\tzzzzzz"])

    def test_holdout_file_and_report_exclude_training_and_validation_seeds(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "held.json"
            for invalid in ([], [1, 1], [1, True], [-1], {"seed": 2}):
                path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    read_holdout(path)
            path.write_text("[8, 10]")
            pairs = {8: ("a", "b"), 9: ("b", "b"), 10: ("a", "a")}
            with patch("duel_report.read_plans", return_value=pairs):
                self.assertEqual(training_pairs([], {}, {}, read_holdout(path)), {9: ("b", "b")})
                with self.assertRaisesRegex(ValueError, "missing"):
                    training_pairs([], {}, {}, {11})

    def test_similarity_connects_indirect_neighbors_without_splitting_sideboards(self):
        decks = dict(a=deck("aabbcc"), b=deck("bbccdd"), c=deck("ccddee"),
                     d=deck("aabbcc", "DRUID"), e=deck("aabbcc", sides=[("a", "x")]),
                     f=deck("abcxyz"), g=deck("ccbbaa"))
        self.assertEqual(similar_groups(decks), dict(a="a", b="a", c="a", d="d", e="a", f="f", g="a"))
        self.assertNotEqual(decks["a"].key(), decks["e"].key())
        self.assertEqual(decks["a"].key(), decks["g"].key())
        classify, known, k = exposure({1: ("a", "d"), 2: ("b", "d")}, {x: d.key() for x, d in decks.items()})
        self.assertEqual((len(known), k), (3, 2))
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
            plan.update(First=9, Pairs=[[1, 1], [0, 0], [0, 1]])
            path.write_text(json.dumps(plan))
            self.assertEqual(public_population([path], {11}), {"b": labels[1]["Code"]})
            self.assertEqual(set(public_population([path], set())), {"a", "b"})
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

    def test_first_turn_loss_before_other_seat_acts(self):
        self.mulligan_pair()
        for row in self.primary + self.swapped:
            del row["MulliganTrial"]
        row = self.swapped[1]
        row.update(Turns=1, Steps=0, OpponentSteps=2, Winner=2)
        del row["AvgDecisionMs"]
        for step in row["DecisionTimes"][2:]:
            step["Seat"] = 1
        report = self.run_report()
        self.assertEqual(report["total"]["games"], 8)
        self.assertEqual(report["timing"]["candidate"]["decisions"], 8)
        self.assertEqual(report["timing"]["baseline"]["decisions"], 4)
        row["Steps"] = 1
        with self.assertRaisesRegex(ValueError, "Invalid timing"):
            self.run_report()

    def test_candidate_seat_swaps_but_time_is_always_for_primary(self):
        report = self.run_report()
        self.assertEqual(report["total"], dict(seeds=2, games=8, wins=4, draws=1, losses=3, winrate=.5, ci95=[0, 1]))
        self.assertEqual(report["timing"]["candidate"], dict(decisions=6, avg_decision_ms=5/3))
        self.assertEqual(report["timing"]["baseline"]["avg_decision_ms"], 4)
        self.assertEqual(report["archetype_matrix"]["B"]["A"]["draws"], 1)
        self.assertEqual(report["class_matrix"]["MAGE"]["DRUID"]["draws"], 0)
        self.assertEqual(report["exact"]["seen_pair"], report["total"])

    def test_duel_table_cross_checks_directional_results(self):
        report = self.run_report()
        self.assertEqual(summary("student", report)["draws"], 1)
        exact = next(r for r in groups("student", report) if r["group"] == "exact")
        self.assertEqual((exact["label"], exact["games"], exact["wins"]), ("seen_pair", 8, 4))
        rows = list(matrix({"student": report}, "class"))
        self.assertEqual((rows[0]["candidate"], rows[0]["DRUID"], rows[0]["MAGE"]), ("DRUID", "", "2/4"))
        del report["class_matrix"]["DRUID"]
        with self.assertRaisesRegex(ValueError, "inconsistent class games"):
            list(matrix({"student": report}, "class"))

    def test_holder_rates_cluster_two_and_four_game_seeds(self):
        self.plan[1] = ("A #1", "A #1")
        for row in self.primary + self.swapped:
            if row["Seed"] == 1:
                row["Opponent"] = "A #1"
        self.swapped[0]["Winner"] = 1
        self.primary[2]["Winner"] = 1
        report = self.run_report()
        mage = report["candidate_class"]["MAGE"]
        self.assertEqual(mage, report["candidate_archetype"]["A"])
        self.assertEqual((mage["games"], mage["wins"], mage["seeds"]), (6, 4, 2))
        # 3/4 与 1/2 的种子总胜数残差为 ±1/3，聚类标准误为 1/9。
        self.assertAlmostEqual(mage["ci95"][0], 4 / 6 - 1.95996398454 / 9)
        self.assertIsNone(report["candidate_class"]["DRUID"]["ci95"])
        by_class = [r for r in groups("student", report) if r["group"] == "candidate_class"]
        self.assertEqual(sum(r["games"] for r in by_class), 8)
        self.assertEqual(sum(r["draws"] for r in by_class), 1)

    def test_ordinary_decks_must_alternate_initiative_within_each_seed(self):
        for row in self.primary + self.swapped:
            row["FirstSeat"] = 1
        report = self.run_report()
        self.assertEqual(report["initiative"]["first"]["games"], 4)
        self.assertEqual(report["order_rule"]["ordinary"], report["total"])
        # 两次交换模型仍完全一致，但同一套牌在这个种子的两座均先手。
        self.primary[-1]["FirstSeat"] = self.swapped[-1]["FirstSeat"] = 2
        with self.assertRaisesRegex(ValueError, "alternate initiative"):
            self.run_report()
        for d in self.decks.values():
            d.main["JAIL_504"] = 1
        with self.assertRaisesRegex(ValueError, "alternate initiative"):
            self.run_report()

    def test_aya_keeps_deck_second_after_swapping_seats(self):
        self.assertNotIn("initiative", self.run_report())
        self.decks["A #1"].main["JAIL_504"] = 1
        for row in self.primary + self.swapped:
            row["FirstSeat"] = 3 - row["Seat"]
        report = self.run_report()
        self.assertEqual(report["initiative"]["first"], report["round"]["baseline"])
        self.assertEqual(report["initiative"]["second"], report["round"]["candidate"])
        self.assertEqual(report["order_rule"]["aya"], report["total"])
        self.swapped[-1]["FirstSeat"] = 2
        with self.assertRaisesRegex(ValueError, "Inconsistent first"):
            self.run_report()
        self.primary[-1]["FirstSeat"] = 2
        with self.assertRaisesRegex(ValueError, "starting player with Aya"):
            self.run_report()
        del self.primary[1]["FirstSeat"]
        with self.assertRaisesRegex(ValueError, "Incomplete first"):
            self.run_report()

    def test_paired_difference_rechecks_both_rounds_and_matches_by_seed(self):
        current = {}
        analyze(self.plan, self.train, self.decks, self.primary, self.swapped, by_seed=current)
        self.assertEqual(current["total"], {1: 4, 2: 0})
        with tempfile.TemporaryDirectory() as tmp, patch("duel_report.read_plan", return_value=self.plan) as plan:
            directory = Path(tmp)
            for name, rows in (("primary", self.primary), ("opponent", self.swapped)):
                (directory / f"{name}-0.jsonl").write_text("\n".join(map(json.dumps, reversed(rows))))
            result = compare_run(directory, self.plan, self.train, self.decks, current, None)
            self.assertEqual(result["total"], dict(seeds=2, reference_winrate=.5, delta=0., ci95=[0., 0.]))
            (directory / "opponent-0.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "Missing duels"):
                compare_run(directory, self.plan, self.train, self.decks, current, None)
            plan.return_value = {1: ("B #2", "A #1")}
            with self.assertRaisesRegex(ValueError, "Different evaluation pairs"):
                compare_run(directory, self.plan, self.train, self.decks, current, None)
        self.assertEqual(paired_rates({1: 3}, {1: 2})["delta"], .25)
        self.assertIsNone(paired_rates({1: 3}, {1: 2})["ci95"])
        with self.assertRaisesRegex(ValueError, "seeds"):
            paired_rates({1: 3}, {2: 3})

    def test_compare_cli_checks_first_player_and_keeps_legacy_reports(self):
        with tempfile.TemporaryDirectory() as tmp, patch("deck_pool.decode_deck", side_effect=deck):
            root = Path(tmp)
            current, reference = root / "student", root / "ref"
            plan = dict(First=1, Decks=[dict(Label=k, Code=c) for k, c in zip(self.decks, ("aaa", "bbb"))],
                        Pairs=[[0, 1], [0, 1]])
            (root / "train.json").write_text(json.dumps(dict(plan, First=5)))
            for folder in (current, reference):
                folder.mkdir()
                (folder / "plan.json").write_text(json.dumps(plan))
            cli = ["duel_report", str(current / "plan.json"), "--training", str(root / "train.json"),
                   "--primary", str(current / "primary-0.jsonl"), "--opponent", str(current / "opponent-0.jsonl")]

            def write(folder, first):
                for name, batch in (("primary", self.primary), ("opponent", self.swapped)):
                    lines = [json.dumps(dict(r, FirstSeat=first) if first else r) for r in batch]
                    (folder / f"{name}-0.jsonl").write_text("\n".join(lines if folder == current else reversed(lines)))

            def report(compare=True):
                argv = cli + (["--compare-run", str(reference)] if compare else [])
                with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as stream:
                    main()
                    return json.loads(stream.getvalue())

            for a, b in ((1, 2), (None, 1), (2, None), (None, None), (2, 2)):
                with self.subTest(current=a, reference=b):
                    write(current, a)
                    write(reference, b)
                    single = report(compare=False)
                    self.assertEqual("initiative" in single, a is not None)
                    if a != b:
                        with self.assertRaisesRegex(ValueError, "initiative"):
                            report()
                    else:
                        paired = report()
                        self.assertEqual(paired["total"], single["total"])
                        self.assertEqual(paired["paired"], {"total": dict(seeds=2, reference_winrate=.5,
                                                                         delta=0., ci95=[0., 0.])})

    def test_native_report_binds_the_two_rounds_and_checks_each_score(self):
        with tempfile.TemporaryDirectory() as tmp, patch("deck_pool.decode_deck", side_effect=deck):
            root = Path(tmp)
            current, reference = root / "student", root / "ref"
            plan = dict(First=1, Decks=[dict(Label=k, Code=c) for k, c in zip(self.decks, ("aaa", "bbb"))],
                        Pairs=[[0, 1], [0, 1]])
            (root / "train.json").write_text(json.dumps(dict(plan, First=5)))
            counts = dict(paired_seeds=2, combined=dict(games=8, wins=4, losses=3, draws=1),
                          primary=dict(games=4, wins=2, losses=2, draws=0),
                          opponent=dict(games=4, wins=2, losses=1, draws=1))
            for folder in (current, reference):
                folder.mkdir()
                (folder / "plan.json").write_text(json.dumps(plan))
                (folder / "duel.json").write_text(json.dumps(counts))
                for name, batch in (("primary", self.primary), ("opponent", self.swapped)):
                    (folder / f"{name}-0.jsonl").write_text("\n".join(map(json.dumps, batch)))
            first, second = current / "primary-0.jsonl", current / "opponent-0.jsonl"

            def run(a=first, b=second, compare=False):
                argv = ["duel_report", str(current / "plan.json"), "--training", str(root / "train.json"),
                        "--primary", str(a), "--opponent", str(b)]
                if compare:
                    argv.extend(["--compare-run", str(reference)])
                with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as out:
                    main()
                    return json.loads(out.getvalue())

            self.assertEqual(run(compare=True)["paired"]["total"]["delta"], 0.)
            for a, b in ((second, first), (first, reference / second.name)):
                with self.assertRaisesRegex(ValueError, "round"):
                    run(a, b)
            counts["primary"], counts["opponent"] = counts["opponent"], counts["primary"]
            for folder in (reference, current):
                (folder / "duel.json").write_text(json.dumps(counts))
                with self.assertRaisesRegex(ValueError, "native duel result"):
                    run(compare=folder == reference)

    def test_compare_matches_native_models_roles_and_search_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            other = root / "other"
            other.mkdir()
            plan = root / "plan.json"
            for folder in (root, other):
                (folder / plan.name).write_text('{"First": 9, "Pairs": [[0, 0]]}')
            roles = {"primary.model": "candidate", "primary.opp_model": "baseline",
                     "opponent.model": "baseline", "opponent.opp_model": "candidate"}
            base = dict(engine="/bin/game", policy_server="/bin/server", baseline='/r\t"12a"', candidate="/a",
                        first=9, seeds=1, shards=1, workers=6, mulligan_only=0, search_mode="gumbel",
                        rollout_k=16, lethal_k=64, lethal_ms=0, mull_draws=4, plan_reuse=1, candidate_port=12,
                        baseline_port=13, AUTOSTONE_BENCH_CLIENT_CACHE=1, HEARTHPILOT_DECK_PREP=1,
                        HEARTHPILOT_DECK_GRAPHS=0, candidate_preparation="unsupported",
                        baseline_preparation="unsupported", **roles)

            def save(folder, data):
                with (folder / "duel-run.tsv").open("w", newline="") as f:
                    csv.writer(f, dialect="excel-tab").writerows(data.items())

            save(root, base)
            with self.assertRaisesRegex(ValueError, "duel conditions"):
                check_paired_inputs(plan, other)
            second = dict(base, candidate="/b", candidate_port=14, baseline_port=15,
                          candidate_preparation="flat_v1 recent")
            save(other, second)
            check_paired_inputs(plan, other)
            for k, v in (("baseline", "/other"), ("engine", "/game2"), ("policy_server", "/server2"),
                         ("baseline_preparation", "off"), ("rollout_k", 4), ("workers", 5),
                         ("HEARTHPILOT_DECK_GRAPHS", 1), ("duel_turn_ms", 500)):
                with self.subTest(key=k), self.assertRaisesRegex(ValueError, "duel conditions"):
                    save(other, dict(second, **{k: v}))
                    check_paired_inputs(plan, other)
            for changes in ({"opponent.model": "candidate"}, {"first": 1}, {"seeds": 2},
                            {"baseline_port": 12}, {"baseline": ""}):
                with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "duel conditions"):
                    for folder in (root, other):
                        save(folder, base | changes)
                    check_paired_inputs(plan, other)

            # 两轮即使都误用了同一张启动表，仍要与实测时钟、换牌和分片匹配。
            plan.write_text('{"First": 1, "Pairs": [[0, 1], [0, 1]]}')
            base.update(first=1, seeds=2)
            report = self.run_report()
            counts = dict(paired_seeds=2, combined=report["total"], primary=report["round"]["candidate"],
                          opponent=report["round"]["baseline"])
            (root / "duel.json").write_text(json.dumps(counts))
            for role in ("primary", "opponent"):
                (root / f"{role}-0.jsonl").touch()
            save(root, base)
            report["turn_budget"] = dict(mode="posthoc", ms=500)
            check_native_result(root, report)
            for change in (dict(duel_turn_ms=500), dict(mulligan_only=1), dict(shards=2)):
                save(root, base | change)
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "duel conditions"):
                    check_native_result(root, report)
            report["turn_budget"]["mode"] = "scheduled"
            save(root, base)
            with self.assertRaisesRegex(ValueError, "duel conditions"):
                check_native_result(root, report)
            save(root, dict(base, duel_turn_ms=500))
            check_native_result(root, report)

    def test_compare_cli_checks_pool_unused_decks_and_both_round_directories(self):
        with tempfile.TemporaryDirectory() as tmp, patch("deck_pool.decode_deck", side_effect=deck):
            root = Path(tmp)
            current, second, reference = root / "student", root / "swap", root / "ref"
            plan = dict(First=1, Decks=[dict(Label=k, Code=c) for k, c in zip(self.decks, ("aaa", "bbb"))],
                        Pairs=[[0, 1], [0, 1]])
            (root / "train.json").write_text(json.dumps(dict(plan, First=5)))
            for folder in (current, second, reference):
                folder.mkdir()
                (folder / "plan.json").write_text(json.dumps(plan))
                (folder / "population.json").write_text('{"A #1":"aaa","B #2":"bbb"}')
            for prefix, batch, source in (("primary", self.primary, current), ("opponent", self.swapped, second)):
                for folder in (source, reference):
                    (folder / f"{prefix}-0.jsonl").write_text("\n".join(map(json.dumps, batch)))
            argv = ["duel_report", str(current / "plan.json"), "--training", str(root / "train.json"),
                    "--primary", str(current / "primary-0.jsonl"), "--opponent", str(second / "opponent-0.jsonl"),
                    "--compare-run", str(reference)]

            def report():
                with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as stream:
                    main()
                    return json.loads(stream.getvalue())

            self.assertEqual(report()["paired"]["total"]["delta"], 0.)
            for folder in (current, second, reference):
                pool = folder / "population.json"
                for changed in ('{"A #1":"aaa","B #2":"ccc"}', None):
                    with self.subTest(folder=folder.name, pool=changed):
                        if changed is None:
                            pool.unlink()
                        else:
                            pool.write_text(changed)
                        with self.assertRaisesRegex(ValueError, "public population"):
                            report()
                    pool.write_text('{"B #2":"bbb","A #1":"aaa"}')
                schedule = folder / "plan.json"
                for change in (dict(First=2), dict(Pairs=[[1, 0], [0, 1]]),
                               dict(Decks=plan["Decks"] + [dict(Label="C #3", Code="ccc")])):
                    with self.subTest(folder=folder.name, change=change):
                        schedule.write_text(json.dumps(dict(plan, **change)))
                        with self.assertRaisesRegex(ValueError, "evaluation plan|evaluation pairs|Invalid or duplicate duel"):
                            report()
                    schedule.write_text(json.dumps(plan))
            self.assertEqual(report()["paired"]["total"]["delta"], 0.)

    def test_holdout_requires_the_training_prior_even_for_one_candidate(self):
        with tempfile.TemporaryDirectory() as tmp, patch("deck_pool.decode_deck", side_effect=deck):
            root = Path(tmp)
            first, second, swap, ref = [root / name for name in ("training", "training2", "swap", "ref")]
            student = root / "student"
            labels = {"A #1": "aba", "B #2": "abb", "C #3": "ccc", "D #4": "ddd"}
            cards = [dict(Label=k, Code=v) for k, v in labels.items()]
            expected = json.dumps({k: labels[k] for k in self.decks})
            plan = dict(First=1, Decks=cards, Pairs=[[0, 1], [0, 1]])
            for folder in (first, second, student, swap, ref):
                folder.mkdir()
                (folder / "population.json").write_text(expected)
                (folder / "plan.json").write_text(json.dumps(plan))
            # 8、11 更新，9 留出，10 普通验证。C、D 均不能进入公开先验。
            (first / "plan.json").write_text(json.dumps(dict(plan, First=8, Pairs=[[0, 0], [0, 2], [3, 0]])))
            (second / "plan.json").write_text(json.dumps(dict(plan, First=11, Pairs=[[1, 0]])))
            held = root / "held.json"
            held.write_text("[9]")
            for prefix, batch, source in (("primary", self.primary, student), ("opponent", self.swapped, swap)):
                for folder in (source, ref):
                    (folder / f"{prefix}-0.jsonl").write_text("\n".join(map(json.dumps, batch)))
            cli = ["duel_report", str(student / "plan.json"), "--holdout-seeds", str(held), "--training",
                   str(first / "plan.json"), str(second / "plan.json"), "--primary", str(student / "primary-0.jsonl"),
                   "--opponent", str(swap / "opponent-0.jsonl")]

            def report(compare=False):
                argv = cli + (["--compare-run", str(ref)] if compare else [])
                with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as stream:
                    main()
                    return json.loads(stream.getvalue())

            single = report()
            self.assertEqual(single["training_seeds"], 2)
            self.assertEqual(single["total"], self.run_report()["total"])
            self.assertEqual(report(True)["paired"]["total"]["delta"], 0.)
            with patch("duel_report.records", side_effect=AssertionError("scores read before checking prior")):
                for folder in (first, second, student, swap, ref):
                    pool = folder / "population.json"
                    for wrong in (None, labels):
                        with self.subTest(folder=folder.name, missing=wrong is None):
                            if wrong is None:
                                pool.unlink()
                            else:
                                pool.write_text(json.dumps(wrong))
                            with self.assertRaisesRegex(ValueError, "population"):
                                report(compare=folder == ref)
                        pool.write_text(expected)
                (swap / "plan.json").write_text(json.dumps(dict(plan, Decks=cards[:2])))
                with self.assertRaisesRegex(ValueError, "evaluation plan"):
                    report()
                (swap / "plan.json").write_text(json.dumps(plan))
                for folder in (first, second, student, swap, ref):
                    (folder / "population.json").write_text(json.dumps(labels))
                with self.assertRaisesRegex(ValueError, "training population"):
                    report(compare=True)

    def test_unclassified_external_pool_does_not_claim_new_archetypes(self):
        self.decks["unclassified #1"] = deck("uvwxyz")
        report = self.run_report()
        self.assertNotIn("archetype", report["exposure"])
        self.assertNotIn("archetype_matrix", report)
        self.assertNotIn("candidate_archetype", report)
        self.assertIn("class_matrix", report)

    def test_mulligan_trial_uses_candidate_hand_in_both_directions(self):
        for swapped, rows in enumerate((self.primary, self.swapped)):
            for row in rows:
                seat = row["Seat"]
                row["MulliganTrial"] = dict(Seat=3-seat if swapped else seat, Cards=["a", "a"], Kept=[True, False])
        current, hands = {}, {}
        result = analyze(self.plan, self.train, self.decks, self.primary, self.swapped, by_seed=current, openings=hands)
        self.assertEqual(result["mulligan_only"], dict(games=8, offered=16, kept=8))
        with tempfile.TemporaryDirectory() as tmp, patch("duel_report.read_plan", return_value=self.plan):
            for name, rows in (("primary", self.primary), ("opponent", self.swapped)):
                (Path(tmp) / f"{name}-0.jsonl").write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "full and mulligan"):
                compare_run(Path(tmp), self.plan, self.train, self.decks, current, None)
            trial = self.swapped[-1]["MulliganTrial"]
            trial["Kept"].reverse()
            analyze(self.plan, self.train, self.decks, self.primary, self.swapped, by_seed=current, openings=hands)
            delta = compare_run(Path(tmp), self.plan, self.train, self.decks, current, None, openings=hands)
            self.assertEqual(delta["changed_hands"], 1)
            self.assertNotIn("mulligan_t0", delta)
            trial["Cards"][0] = "b"
            analyze(self.plan, self.train, self.decks, self.primary, self.swapped, by_seed=current, openings=hands)
            with self.assertRaisesRegex(ValueError, "Different mulligan offers"):
                compare_run(Path(tmp), self.plan, self.train, self.decks, current, None, openings=hands)
            trial["Seat"] = self.swapped[-1]["Seat"]
            with self.assertRaisesRegex(ValueError, "Invalid mulligan"):
                self.run_report()
            del self.swapped[-1]["MulliganTrial"]
            with self.assertRaisesRegex(ValueError, "Mixed full"):
                self.run_report()

    def mulligan_pair(self):
        for swap, rows in enumerate((self.primary, self.swapped)):
            for row in rows:
                seat = row["Seat"]
                holder = 3 - seat if swap else seat
                cards = ["a", "a", "b"] + (["c"] if holder == 2 else [])
                row["MulliganTrial"] = dict(Seat=holder, Cards=cards, Kept=[True] + [False] * (len(cards) - 1))
                # 物理座 2 先提交，首个行动座和实际先手不同。后手的合法集合含硬币。
                times = [dict(Seat=s, Turn=0, Ms=1, LegalCount=n, LegalIndex=1) for s, n in ((2, 32), (1, 8))]
                times += [dict(Seat=seat, Turn=1, Ms=2, LegalCount=1, LegalIndex=0) for _ in range(row["Steps"])]
                row.update(FirstSeat=1, DecisionTimes=times, OpponentSteps=0)
        return deepcopy((self.primary, self.swapped))

    def compare_mulligan_pair(self, reference):
        current, hands = {}, {}
        analyze(self.plan, self.train, self.decks, self.primary, self.swapped, by_seed=current, openings=hands)
        with tempfile.TemporaryDirectory() as tmp, patch("duel_report.read_plan", return_value=self.plan):
            for name, rows in zip(("primary", "opponent"), reference):
                (Path(tmp) / f"{name}-0.jsonl").write_text("\n".join(map(json.dumps, reversed(rows))))
            return compare_run(Path(tmp), self.plan, self.train, self.decks, current, None, openings=hands)

    def test_mulligan_pair_separates_fixed_side_choices_context_and_outcomes(self):
        reference = self.mulligan_pair()
        primary, swap = self.primary, self.swapped
        primary[0]["DecisionTimes"][0]["LegalIndex"] = 0  # 只改固定方
        primary[0]["Winner"] = 2
        for row in (primary[1], primary[2], swap[0]):
            trial = row["MulliganTrial"]
            trial["Kept"][:2] = [False, True]
            holder = trial["Seat"]
            row["DecisionTimes"][2 - holder]["LegalIndex"] = 5 if holder == 1 else 17
        primary[2]["DecisionTimes"][0]["LegalIndex"] = 0
        primary[2]["Winner"] = 1
        swap[0]["DecisionTimes"][1]["LegalIndex"] = 0
        swap[0]["Winner"] = 1
        # 合法数不同不能比较下标。既覆盖同下标换留牌，也覆盖换下标未换留牌。
        primary[3]["DecisionTimes"][1].update(LegalCount=16, LegalIndex=0)
        swap[1]["DecisionTimes"][0]["LegalIndex"] = 0
        swap[1]["DecisionTimes"][1]["LegalCount"] = 16
        swap[1]["MulliganTrial"]["Kept"][:2] = [False, True]
        times = swap[2]["DecisionTimes"]
        times[:2] = reversed(times[:2])
        swap[3]["Winner"] = 1  # 换牌记录相同，平局变胜

        paired = self.compare_mulligan_pair(reference)
        self.assertEqual((paired["changed_hands"], paired["total"]["delta"]), (4, 0.))
        t0 = paired["mulligan_t0"]
        self.assertEqual(t0["candidate"], dict(same=3, index=3, context=2))
        self.assertEqual(t0["baseline"], dict(same=2, index=4, context=2))
        self.assertEqual(t0["outcomes"], {
            "candidate_only": {"games": 1, "W->W": 1}, "baseline_only": {"games": 1, "W->L": 1},
            "both_candidate_first": {"games": 1, "W->L": 1}, "both_baseline_first": {"games": 1, "L->W": 1},
            "context": {"games": 3, "L->L": 2, "W->W": 1}, "same": {"games": 1, "D->W": 1}})

    def test_mulligan_pair_keeps_flips_with_identical_openings(self):
        reference = self.mulligan_pair()
        self.swapped[0]["Winner"] = 1
        self.swapped[0]["DecisionTimes"][2].update(LegalCount=2, LegalIndex=1)
        paired = self.compare_mulligan_pair(reference)
        self.assertEqual((paired["changed_hands"], paired["total"]["delta"]), (0, -1 / 8))
        same = paired["mulligan_t0"]["outcomes"]["same"]
        self.assertEqual((same["games"], same["W->L"]), (8, 1))

    def test_mulligan_pair_requires_consistent_holder_slots_and_trace_on_both_arms(self):
        reference = self.mulligan_pair()
        for row in (self.primary[1], reference[1][0]):  # 两个持牌方向均由座 2 换牌
            choice, trial = row["DecisionTimes"][0], row["MulliganTrial"]
            for target, change in ((choice, dict(LegalIndex=17)), (trial, dict(Kept=[False, True, False, False]))):
                with patch.dict(target, change), self.assertRaisesRegex(ValueError, "candidate mulligan"):
                    self.compare_mulligan_pair(reference)
            fixed = row["DecisionTimes"][1]
            with patch.dict(fixed), self.assertRaisesRegex(ValueError, "Incomplete"):
                del fixed["LegalIndex"], fixed["LegalCount"]
                self.compare_mulligan_pair(reference)
        for row in reference[0] + reference[1]:
            for action in row["DecisionTimes"]:
                del action["LegalIndex"], action["LegalCount"]
        with self.assertRaisesRegex(ValueError, "trace coverage"):
            self.compare_mulligan_pair(reference)

    def test_new_deck_side_follows_holder_across_rounds(self):
        self.train = {5: ("B #2", "B #2")}
        report = self.run_report()
        for kind in ("exact", "similar", "archetype"):
            self.assertEqual(report[kind]["unseen_deck"], report["total"])
            sides = report[kind + "_unseen_side"]
            self.assertEqual(sides["candidate"], report["round"]["candidate"])
            self.assertEqual(sides["opponent"], report["round"]["baseline"])
        self.decks["C #3"] = deck("xyz", "PRIEST")
        self.train = {5: ("C #3", "C #3")}
        report = self.run_report()
        self.assertEqual(report["similar_unseen_side"], {"both": report["total"]})

    def test_clock_keeps_full_result_and_charges_first_timeout_after_swapping(self):
        for row in self.primary + self.swapped:
            seat = row["Seat"]
            row["DecisionTimes"] = [dict(Seat=s, Turn=0, Ms=10) for s in (1, 2)]
            row["DecisionTimes"] += [dict(Seat=seat, Turn=1, Ms=5) for _ in range(seat)]
            row["DecisionTimes"].append(dict(Seat=3 - seat, Turn=2, Ms=1))
        # 首轮候选两次决策累计 11 ms，随后对手也超时。换牌轮同一座位变成基线。
        self.primary[1]["DecisionTimes"][2]["Ms"] = 6
        self.primary[1]["DecisionTimes"][-1]["Ms"] = 20
        self.swapped[-1]["DecisionTimes"][2]["Ms"] = 6
        scores = {}
        report = analyze(self.plan, self.train, self.decks, self.primary, self.swapped, 10, by_seed=scores)
        self.assertEqual(scores["turn_budget"], {1: 3, 2: 1})
        self.assertEqual(report["total"], self.run_report()["total"])
        clocks = report["turn_budget"]
        self.assertEqual(clocks["mode"], "posthoc")
        self.assertNotIn("search_stop_timing", clocks["candidate"])
        self.assertEqual(clocks["candidate"]["first_timeouts"], 1)
        self.assertEqual(clocks["baseline"]["first_timeouts"], 1)
        self.assertEqual(clocks["baseline"]["p99_ms"], 20)
        self.assertEqual(clocks["candidate"]["decisions"], 10)
        self.assertEqual(clocks["candidate"]["avg_decision_ms"], 3.5)
        self.assertEqual(clocks["baseline"]["avg_decision_ms"], 5.4)
        self.assertEqual(clocks["total"]["wins"], 4)
        self.assertEqual(clocks["total"]["draws"], 0)
        self.assertEqual(clocks["total"]["seeds"], 2)
        self.assertEqual(clocks["exact"]["seen_pair"], clocks["total"])
        self.assertEqual(next(groups("fixed", report, budget=True))["scoring"], "posthoc")
        self.assertNotIn("turn_budget", self.run_report())
        for row in self.primary + self.swapped:
            row["ScheduledTurnMs"] = 10
        self.primary[0]["DecisionTimes"][2]["StoppedForTime"] = True
        self.swapped[1]["DecisionTimes"][2]["StoppedForTime"] = True
        scheduled = self.run_report()["turn_budget"]
        self.assertEqual(scheduled["mode"], "scheduled")
        self.assertEqual(scheduled["candidate"]["search_stops"], 1)
        self.assertEqual(scheduled["baseline"]["search_stops"], 1)
        self.assertEqual(scheduled["total"], clocks["total"])
        self.assertEqual(scheduled["class_matrix"]["MAGE"]["DRUID"]["wins"], 1)
        self.assertEqual(scheduled["candidate_class"]["MAGE"], scheduled["class_matrix"]["MAGE"]["DRUID"])
        self.assertEqual(scheduled["archetype_matrix"]["B"]["A"]["wins"], 3)
        fixed = summary("fixed", report, budget=True)
        self.assertEqual((fixed["search"], fixed["scoring"], fixed["draws"]), ("fixed", "posthoc", 0))
        timed = self.run_report()
        self.assertEqual(summary("timed", timed)["draws"], 1)
        self.assertEqual(summary("timed", timed, budget=True)["search"], "scheduled")
        self.assertEqual(list(matrix({"timed": timed}, "archetype", budget=True))[1]["A"], "3/4")
        unseen = analyze(self.plan, {5: ("B #2", "B #2")}, self.decks, self.primary, self.swapped)
        sides = {r["label"]: r for r in groups("timed", unseen, budget=True) if r["group"] == "similar_unseen_side"}
        self.assertEqual((sides["candidate"]["wins"], sides["opponent"]["wins"]), (1, 3))
        self.assertEqual(sides["candidate"]["scoring"], "scheduled")
        del unseen["turn_budget"]["similar_unseen_side"]["candidate"]
        with self.assertRaisesRegex(ValueError, "incomplete similar_unseen_side"):
            list(groups("timed", unseen, budget=True))
        with tempfile.TemporaryDirectory() as tmp, patch("duel_report.read_plan", return_value=self.plan):
            path = Path(tmp)
            for name, rows in (("primary", self.primary), ("opponent", self.swapped)):
                (path / f"{name}-0.jsonl").write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "Different search time controls"):
                compare_run(path, self.plan, self.train, self.decks, scores, 10, mode="posthoc")
        with self.assertRaisesRegex(ValueError, "budgets"):
            analyze(self.plan, self.train, self.decks, self.primary, self.swapped, 9)
        del self.swapped[-1]["ScheduledTurnMs"]
        with self.assertRaisesRegex(ValueError, "budgets"):
            self.run_report()
        self.swapped[-1]["ScheduledTurnMs"] = 10
        self.swapped[-1]["DecisionTimes"].pop(0)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            analyze(self.plan, self.train, self.decks, self.primary, self.swapped, 10)

    def test_stop_timing_by_seat_turn_and_first_timeout(self):
        def play(row, *moves, opening=0):
            row["ScheduledTurnMs"] = 10
            row["Steps"] = sum(seat == row["Seat"] for seat, _, _ in moves)
            row["DecisionTimes"] = [dict(Seat=1, Turn=0, Ms=0), dict(Seat=2, Turn=0, Ms=opening)]
            row["DecisionTimes"] += [dict(Seat=s, Turn=t, Ms=ms, StoppedForTime=True) for s, t, ms in moves]

        for row in self.primary + self.swapped:
            play(row, (row["Seat"], 1, 1))
            del row["DecisionTimes"][-1]["StoppedForTime"]
        # 恰好 10 ms 尚未超时。另一座插入选择，下一回合重开本座的钟，整局判负不重置。
        play(self.primary[0], (1, 1, 10), (2, 1, 7), (1, 1, .5), (1, 1, 1), (2, 1, 3), (1, 2, 4))
        play(self.primary[1], (2, 1, 7), (2, 2, 11))
        del self.primary[1]["DecisionTimes"][-1]["StoppedForTime"]
        play(self.swapped[0], (1, 1, 10), (2, 2, 10))
        play(self.swapped[1], (2, 1, 11), (1, 2, 12), opening=11)
        clock = self.run_report()["turn_budget"]
        candidate, baseline = (clock[role]["search_stop_timing"] for role in ("candidate", "baseline"))
        for role in ("candidate", "baseline"):
            counts = clock[role]["search_stop_timing"]
            for key, value in counts.items():
                if key != "by_seat":
                    self.assertEqual(value, sum(seat[key] for seat in counts["by_seat"].values()))
            self.assertEqual(counts["first_timeouts"], clock[role]["first_timeouts"])
            for keys in (("ended_within_budget", "crossed_budget", "started_over_budget"),
                         ("no_timeout", "before_first_timeout", "at_first_timeout",
                          "after_own_first_timeout", "after_opponent_first_timeout")):
                self.assertEqual(sum(counts[k] for k in keys), clock[role]["search_stops"])
        self.assertEqual(candidate["by_seat"]["1"], dict(
            ended_within_budget=2, crossed_budget=2, started_over_budget=1,
            no_timeout=0, before_first_timeout=1, at_first_timeout=1,
            after_own_first_timeout=2, after_opponent_first_timeout=1,
            first_timeouts=1, first_timeouts_with_prior_stop=1))
        self.assertEqual(candidate["by_seat"]["2"]["no_timeout"], 1)
        self.assertEqual(candidate["by_seat"]["2"]["first_timeouts_with_prior_stop"], 0)
        self.assertEqual(baseline["by_seat"]["2"]["before_first_timeout"], 1)
        self.assertEqual(baseline["by_seat"]["2"]["after_opponent_first_timeout"], 1)
        self.assertEqual(baseline["first_timeouts_with_prior_stop"], 0)
        self.assertEqual(baseline["at_first_timeout"], 0)

    def test_both_decision_counts_and_mulligans_are_checked_without_a_deadline(self):
        for row in self.primary + self.swapped:
            seat = row["Seat"]
            row["OpponentSteps"] = 1
            row["DecisionTimes"] = [dict(Seat=s, Turn=0, Ms=1) for s in (1, 2)]
            row["DecisionTimes"] += [dict(Seat=seat, Turn=1, Ms=2) for _ in range(row["Steps"])]
            row["DecisionTimes"].append(dict(Seat=3 - seat, Turn=2, Ms=501))
        report = self.run_report()
        self.assertNotIn("turn_budget", report)
        for side in ("candidate", "baseline"):
            self.assertEqual(report["timing"][side], dict(decisions=10, avg_decision_ms=201.6))
        for row in (self.primary[1], self.swapped[0]):
            for index in (0, 1, 2, -1):
                times = row["DecisionTimes"].copy()
                row["DecisionTimes"].pop(index)
                for budget in (None, 500):
                    with self.subTest(index=index, budget=budget), self.assertRaisesRegex(ValueError, "Incomplete"):
                        analyze(self.plan, self.train, self.decks, self.primary, self.swapped, budget)
                row["DecisionTimes"] = times
            for changes in ({"OpponentSteps": True}, {"OpponentSteps": 2}, {"DecisionTimes": None}):
                with patch.dict(row, changes), self.assertRaises(ValueError):
                    self.run_report()
            row["DecisionTimes"].insert(0, row["DecisionTimes"][0])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                self.run_report()
            row["DecisionTimes"].pop(0)
        del self.primary[1]["OpponentSteps"]
        with self.assertRaisesRegex(ValueError, "Mixed"):
            self.run_report()

    def test_gumbel_fallbacks_and_stops_are_separate_after_swapping(self):
        for row in self.primary + self.swapped:
            seat = row["Seat"]
            row["OpponentSteps"] = 1
            row["DecisionTimes"] = [dict(Seat=s, Turn=t, Ms=1, LegalCount=2, LegalIndex=0)
                                    for s, t in [(1, 0), (2, 0)] + [(seat, 1)] * row["Steps"] + [(3 - seat, 2)]]
        self.assertNotIn("gumbel_fallbacks", self.run_report()["timing"]["candidate"])
        for row in self.primary + self.swapped:
            row["GumbelFallbacks"] = []
        self.primary[0]["GumbelFallbacks"] = [2]
        self.swapped[1]["GumbelFallbacks"] = [2, 4]
        fixed = self.run_report()["timing"]
        self.assertEqual(fixed["candidate"]["gumbel_fallbacks"], 2)
        self.assertEqual(fixed["baseline"]["gumbel_fallbacks"], 1)
        self.assertEqual(fixed["candidate"]["gumbel_fallbacks_with_stop"], 0)
        for row in self.primary + self.swapped:
            row["ScheduledTurnMs"] = 10
        for i in (3, 4):
            self.swapped[1]["DecisionTimes"][i]["StoppedForTime"] = True
        timed = self.run_report()
        for role in ("candidate", "baseline"):
            self.assertEqual(timed["turn_budget"][role]["search_stops"], 1)
            self.assertEqual(timed["timing"][role]["gumbel_fallbacks"], fixed[role]["gumbel_fallbacks"])
        self.assertEqual(timed["timing"]["candidate"]["gumbel_fallbacks_with_stop"], 1)
        self.assertEqual(timed["timing"]["baseline"]["gumbel_fallbacks_with_stop"], 0)
        for invalid in (None, 0, [True], [2.0], [-1], [1], [5], [3, 2], [2, 2]):
            with patch.dict(self.swapped[1], GumbelFallbacks=invalid), self.assertRaisesRegex(ValueError, "fallback"):
                self.run_report()
        with patch.dict(self.primary[0]["DecisionTimes"][2], LegalCount=1), self.assertRaisesRegex(ValueError, "fallback"):
            self.run_report()
        del self.primary[0]["GumbelFallbacks"]
        with self.assertRaisesRegex(ValueError, "Mixed"):
            self.run_report()

    def test_duel_indices_cover_both_seats_including_mulligans(self):
        for row in self.primary + self.swapped:
            row["OpponentSteps"] = 0
            row["DecisionTimes"] = [dict(Seat=s, Turn=0, Ms=1) for s in (1, 2)]
            row["DecisionTimes"] += [dict(Seat=row["Seat"], Turn=1, Ms=1) for _ in range(row["Steps"])]
        legacy = self.run_report()
        for row in self.primary + self.swapped:
            for sample in row["DecisionTimes"]:
                sample.update(LegalIndex=0, LegalCount=1)
        self.assertEqual(self.run_report(), legacy)
        for sample in (self.primary[0]["DecisionTimes"][0], self.swapped[-1]["DecisionTimes"][-1]):
            for change in (dict(LegalIndex=-1), dict(LegalIndex=1), dict(LegalIndex=False), dict(LegalCount=0)):
                with patch.dict(sample, change), self.assertRaisesRegex(ValueError, "Invalid duel action"):
                    self.run_report()
            with patch.dict(sample), self.assertRaisesRegex(ValueError, "Incomplete duel action"):
                del sample["LegalCount"]
                self.run_report()
        with patch.dict(sample), self.assertRaisesRegex(ValueError, "Incomplete duel action"):
            del sample["LegalIndex"], sample["LegalCount"]
            self.run_report()
        for entry in self.swapped[-1]["DecisionTimes"]:
            del entry["LegalIndex"], entry["LegalCount"]
        with self.assertRaisesRegex(ValueError, "Mixed"):
            self.run_report()

    def test_rewind_restarts_the_actors_clock_only_on_a_turn_change(self):
        for row in self.primary + self.swapped:
            row.update(Steps=3, OpponentSteps=1, DecisionTimes=[
                dict(Seat=actor, Turn=turn, Ms=ms, LegalCount=2, LegalIndex=0)
                for actor, turn, ms in [(1, 0, 1), (2, 0, 1), (row["Seat"], 1, 6),
                                        (row["Seat"], 2, 1), (row["Seat"], 1, 6), (3 - row["Seat"], 2, 2)]])
        report = analyze(self.plan, self.train, self.decks, self.primary, self.swapped, 10)
        self.assertEqual(report["turn_budget"]["total"], report["total"])
        self.assertEqual(len(report["turn_rewinds"]), 8)
        self.assertEqual(report["turn_rewinds"][4], dict(seed=1, seat=1, candidate=2, decision_index=3, restored_turn=1))
        for side in ("candidate", "baseline"):
            clock = report["turn_budget"][side]
            self.assertEqual((clock["first_timeouts"], clock["turns"], clock["p99_ms"]), (0, 24, 6))
        times = self.primary[0]["DecisionTimes"]
        for i, change in [(3, dict(LegalCount=3)), (3, dict(LegalIndex=1)), (3, dict(Seat=2)),
                          (4, dict(Turn=0)), (2, dict(Turn=2))]:
            with patch.dict(times[i], change), self.assertRaisesRegex(ValueError, "Invalid decision time"):
                self.run_report()

    def test_rewind_can_end_on_the_restored_turn(self):
        for row in self.primary + self.swapped:
            row.update(Turns=1, Steps=3, OpponentSteps=0, DecisionTimes=[
                dict(Seat=s, Turn=t, Ms=6, LegalCount=2, LegalIndex=0)
                for s, t in [(1, 0), (2, 0), (row["Seat"], 1), (row["Seat"], 2), (row["Seat"], 1)]])
        report = analyze(self.plan, self.train, self.decks, self.primary, self.swapped, 10)
        self.assertEqual(len(report["turn_rewinds"]), 8)
        self.assertEqual(report["turn_budget"]["total"], report["total"])
        times = self.primary[0]["DecisionTimes"]
        for i, change in [(-2, dict(LegalIndex=1)), (-1, dict(Turn=2))]:
            with patch.dict(times[i], change), self.assertRaisesRegex(ValueError, "Invalid decision time"):
                self.run_report()

    def test_clock_rejects_legacy_incomplete_or_invalid_timing(self):
        for budget in (0, float("nan"), 10):
            with self.assertRaises(ValueError):
                analyze(self.plan, self.train, self.decks, self.primary, self.swapped, budget)
        for ms in (-1, None, float("inf"), 1):
            self.primary[0]["DecisionTimes"] = [dict(Seat=1, Turn=1, Ms=ms)]
            with self.assertRaisesRegex(ValueError, "Invalid decision time" if ms != 1 else "Incomplete"):
                analyze(self.plan, self.train, self.decks, self.primary, self.swapped, 10)

    def test_incomplete_or_invalid_round_is_rejected(self):
        for field, value in (("Seat", 2), ("Error", "bad"), ("Error", ""), ("Winner", -1), ("Primary", "B #2"),
                             ("AvgDecisionMs", float("nan"))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.swapped[0] = dict(self.primary[0], **{field: value})
                self.run_report()
        self.swapped.pop(0)
        with self.assertRaises(ValueError):
            self.run_report()

"""仅用合成日志检查两轮实战的成本口径。"""
from collections import Counter
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from duel_costs import main, percentiles, resources, summarize
from deck_pool import Deck, read_plan
from duel_report import analyze, records


TIME = """\
    User time (seconds): 99
    System time (seconds): 2.5
    Elapsed (wall clock) time (h:mm:ss or m:ss): 1:02.50
    Maximum resident set size (kbytes): 4321
    Exit status: 0
"""


class CostTests(unittest.TestCase):
    def test_nearest_rank_and_empty(self):
        self.assertEqual(percentiles(range(100, 0, -1)), dict(p50_ms=50, p95_ms=95, p99_ms=99))
        self.assertIsNone(percentiles([])["p99_ms"])

    def test_gnu_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.time"
            self.assertIsNone(resources(path, 4, 10)["wall_s"])
            path.write_text(TIME.replace("1:02.50", "1:00:02.50"))
            self.assertEqual(resources(path, 4, 10)["wall_s"], 3602.5)
            for timing in (TIME * 2, TIME.replace("1:02.50", "0:01"), TIME.replace("status: 0", "status: 9")):
                path.write_text(timing)
                with self.assertRaises(ValueError):
                    resources(path, 4, 10)


class DuelCosts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "a.b"
        self.folder.mkdir()

        def deck(code):
            return Deck(2, "MAGE", Counter(code), Counter(), Counter())

        self.enterContext(patch("deck_pool.decode_deck", side_effect=deck))
        plan = dict(First=71, Pairs=[[0, 1], [1, 0]], Decks=[dict(Label=x, Code=x) for x in "ab"])
        (self.folder / "plan.json").write_text(json.dumps(plan))
        self.launch = dict(engine="engine", policy_server="svc", candidate="student", baseline="teacher",
                           candidate_port=11, baseline_port=12, shards=2, workers=6, first=71, seeds=2,
                           mulligan_only=0, search_mode="gumbel", rollout_k=16, lethal_k=64, lethal_ms=0,
                           mull_draws=4, plan_reuse=1, AUTOSTONE_BENCH_CLIENT_CACHE=1,
                           HEARTHPILOT_DECK_PREP=1, HEARTHPILOT_DECK_GRAPHS=0,
                           candidate_preparation="flat_v1 recent", baseline_preparation="unsupported")
        for phase, own, other in (("primary", "candidate", "baseline"), ("opponent", "baseline", "candidate")):
            self.launch[phase + ".model"] = own
            self.launch[phase + ".opp_model"] = other
        self.save_launch()
        half = dict(games=4, wins=2, losses=2, draws=0)
        self.native = dict(paired_seeds=2, primary=half, opponent=half,
                           combined=dict(games=8, wins=4, losses=4, draws=0))
        (self.folder / "duel.json").write_text(json.dumps(self.native))
        for phase, durations in (("primary", (3, 2)), ("opponent", (1, 5))):
            for i, seconds in enumerate(durations):
                log = "AutoStone opponent hand age: masked\n"
                if not i and phase == "primary":
                    log += "GUMBEL_REJECT seed=71 primary=1 group=0 worlds=0 actions=7 first actor=1\n"
                log += json.dumps(dict(games=2, valid=2, errors=0, seconds=seconds)) + "\ncache\n"
                (self.folder / f"{phase}-{i}.log").write_text(log)
                with (self.folder / f"{phase}-{i}.jsonl").open("w") as stream:
                    for seat in (1, 2):
                        c = seat if phase == "primary" else 3 - seat
                        samples = [(c, 0, 500), (3 - c, 0, 700), (c, 1, 1), (c, 1, 2), (3 - c, 2, 70), (c, 3, 4)]
                        g = dict(Seed=71 + i, Seat=seat, FirstSeat=1, Primary="ab"[i], Opponent="ba"[i],
                                 Winner=1, Turns=3, Steps=3 if c == seat else 1, OpponentSteps=1 if c == seat else 3,
                                 AvgDecisionMs=999, DecisionTimes=[dict(Seat=s, Turn=t, Ms=m) for s, t, m in samples])
                        print(json.dumps(g), file=stream)

    def save_launch(self):
        with (self.folder / "duel-run.tsv").open("w", newline="") as f:
            csv.writer(f, dialect="excel-tab").writerows(self.launch.items())

    def save_report(self, budget=500):
        decks = {}
        plan = read_plan(self.folder / "plan.json", decks)
        report = analyze(plan, {1: ("a", "b")}, decks, records(self.folder.glob("primary-*.jsonl")),
                         records(self.folder.glob("opponent-*.jsonl")), budget)
        (self.folder / "report.json").write_text(json.dumps(report))
        return report

    def test_costs(self):
        self.folder.with_name("a.b.time").write_text(TIME)
        output = io.StringIO()
        with redirect_stdout(output):
            main([str(self.folder)])
        row, = csv.DictReader(io.StringIO(output.getvalue()))
        self.assertNotIn("wins", row)
        self.assertNotIn("winrate", row)
        expected = dict(games=8, rejected_games=1, rejected_actions=7, primary_max_seconds=3,
                        opponent_max_seconds=5, estimated_engine_s=8, decisions_per_second=32 / 62.5,
                        estimated_engine_games_h=3600, wall_s=62.5, games_h=460.8,
                        max_process_rss_kib=4321, user_s=99, system_s=2.5,
                        candidate_decisions=24, candidate_avg_decision_ms=7 / 3, candidate_decision_p50_ms=2,
                        candidate_decision_p99_ms=4, candidate_turns=24, candidate_turn_p50_ms=4,
                        candidate_turn_p95_ms=500, candidate_play_turns=16, candidate_play_turn_p50_ms=3,
                        baseline_decisions=8, baseline_decision_p50_ms=70, baseline_turn_p99_ms=700)
        for key, value in expected.items():
            self.assertEqual(float(row[key]), value, key)
        # 旧记录没有 LegalIndex。两轮并列，换牌耗时更长也不参与。
        keys = [f"{side}_decision_max_{name}" for side in ("candidate", "baseline")
                for name in ("ms", "round", "seed", "primary_seat", "actor_seat", "turn", "index")]
        self.assertEqual(list(row)[-15:], ["decisions_per_second", *keys])
        self.assertEqual([row[k] for k in keys], [
            "4", "primary", "71", "1", "1", "3", "5",
            "70", "primary", "71", "1", "2", "2", "4"])

    def test_slowest_swapped(self):
        for part in self.folder.glob("*.jsonl"):
            games = list(map(json.loads, part.read_text().splitlines()))
            for game in games:
                for sample in game["DecisionTimes"]:
                    sample.update(LegalCount=8, LegalIndex=7)
            if part.name == "opponent-1.jsonl":
                times = games[1]["DecisionTimes"]
                times[2]["Ms"] = times[3]["Ms"] = 1234.5
                times[4]["Ms"] = 9999
            part.write_text("".join(json.dumps(g) + "\n" for g in games))
        row = summarize(self.folder)
        for side, expected in (("candidate", (1234.5, "opponent", 72, 2, 1, 1, 2)),
                               ("baseline", (9999, "opponent", 72, 2, 2, 2, 4))):
            self.assertEqual(tuple(v for k, v in row.items() if k.startswith(side + "_decision_max_")), expected)

    def test_slowest_tied_seats(self):
        part = self.folder / "primary-0.jsonl"
        part.write_text("\n".join(reversed(part.read_text().splitlines())) + "\n")
        row = summarize(self.folder)
        for role in ("candidate", "baseline"):
            self.assertEqual(row[f"{role}_decision_max_primary_seat"], 1)

    def test_no_play_decisions(self):
        for part in self.folder.glob("*.jsonl"):
            games = list(map(json.loads, part.read_text().splitlines()))
            for game in games:
                game.update(Steps=0, OpponentSteps=0, DecisionTimes=game["DecisionTimes"][:2])
            part.write_text("".join(json.dumps(g) + "\n" for g in games))
        output = io.StringIO()
        with redirect_stdout(output):
            main([str(self.folder)])
        row, = csv.DictReader(io.StringIO(output.getvalue()))
        self.assertEqual([v for k, v in row.items() if "_decision_max_" in k], [""] * 14)

    def test_report(self):
        report = self.save_report()
        clock = report["turn_budget"]
        self.assertEqual(clock["mode"], "posthoc")
        self.assertEqual(clock["baseline"]["first_timeouts"], 8)
        self.assertEqual(clock["total"]["wins"], 8)
        self.assertNotIn("gumbel_fallbacks", report["timing"]["candidate"])
        path = self.folder / "report.json"
        row = summarize(self.folder)
        self.assertEqual(row["search"], "fixed")
        self.assertTrue(row["report_checked"])
        self.assertIsNone(row["games_h"])
        self.assertIsNone(row["decisions_per_second"])
        self.assertEqual(json.loads(path.read_text()), report)
        with patch.dict(clock["baseline"]):
            del clock["baseline"]["first_timeouts"]
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "首次超时"):
                summarize(self.folder)
        clock["candidate"]["p99_ms"] = 4
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "计时"):
            summarize(self.folder)

    def test_fallback_format_and_legacy_reports(self):
        path = self.folder / "report.json"
        report = self.save_report(None)
        legacy = summarize(self.folder)
        report["timing"]["candidate"].update(gumbel_fallbacks=0, gumbel_fallbacks_with_stop=0)
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "回退字段"):
            summarize(self.folder)
        self.save_report(None)
        for part in self.folder.glob("*.jsonl"):
            games = [g | {"GumbelFallbacks": []} for g in records([part])]
            part.write_text("".join(json.dumps(g) + "\n" for g in games))
        with self.assertRaisesRegex(ValueError, "回退字段"):
            summarize(self.folder)
        report = self.save_report(None)
        self.assertEqual(list(summarize(self.folder).items()), list(legacy.items()))
        del report["timing"]["baseline"]["gumbel_fallbacks_with_stop"]
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "回退字段"):
            summarize(self.folder)
        path.unlink()
        self.assertFalse(summarize(self.folder)["report_checked"])
        part = self.folder / "opponent-1.jsonl"
        games = list(records([part]))
        del games[0]["GumbelFallbacks"]
        part.write_text("".join(json.dumps(g) + "\n" for g in games))
        with self.assertRaisesRegex(ValueError, "混用"):
            summarize(self.folder)

    def test_scheduled_first_timeout_rewind_and_fallbacks(self):
        self.launch["duel_turn_ms"] = 500
        self.save_launch()
        for part in self.folder.glob("*.jsonl"):
            games = list(records([part]))
            for game in games:
                game.update(ScheduledTurnMs=500, GumbelFallbacks=[])
                for action in game["DecisionTimes"]:
                    action.update(LegalCount=2, LegalIndex=0)
            if part.name == "opponent-0.jsonl":
                # 交换轮。第一局候选座 2 先超，对方随后也超。两边都有回退，仅候选同时停搜。
                a, b = games
                t = a["DecisionTimes"]
                t[1]["Ms"] = 1
                t[2].update(Ms=300, StoppedForTime=True)
                t[3].update(Ms=201, StoppedForTime=True)
                t[4]["Ms"] = 700
                a["GumbelFallbacks"] = [2, 4]
                # 第二局 T1 → T2 重来 → T1。两次 499 毫秒分开计时，恰好 500 的换牌也未超时。
                t = b["DecisionTimes"]
                t[1]["Ms"] = 1
                t[2]["Ms"] = 499
                t[3]["Turn"] = 2
                t[4].update(Seat=1, Turn=1, Ms=499)
                t[5].update(Seat=2, Turn=2)
            part.write_text("".join(json.dumps(g) + "\n" for g in games))
        report = self.save_report()
        clock = report["turn_budget"]
        self.assertEqual((clock["candidate"]["first_timeouts"], clock["baseline"]["first_timeouts"]), (1, 6))
        self.assertEqual(clock["total"]["wins"], 7)
        self.assertEqual(len(report["turn_rewinds"]), 1)
        self.assertTrue(summarize(self.folder)["report_checked"])
        detail = clock["candidate"]["search_stop_timing"]
        for section, key, value in [
                (clock["candidate"], "first_timeouts", 0), (detail["by_seat"]["2"], "first_timeouts", 0),
                (clock["total"], "wins", 6), (report["timing"]["candidate"], "gumbel_fallbacks", 2),
                (report["timing"]["baseline"], "gumbel_fallbacks_with_stop", 1)]:
            with self.subTest(key=key), patch.dict(section, {key: value}):
                (self.folder / "report.json").write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, "首次超时|gumbel_fallbacks"):
                    summarize(self.folder)

    def test_empty_play_side(self):
        for part in self.folder.glob("*.jsonl"):
            rows = list(map(json.loads, part.read_text().splitlines()))
            for row in rows:
                row["Steps" if part.name.startswith("primary") else "OpponentSteps"] = 0
                row["DecisionTimes"] = [s for s in row["DecisionTimes"] if s["Turn"] in (0, 2)]
            part.write_text("".join(json.dumps(r) + "\n" for r in rows))
        row = summarize(self.folder)
        self.assertEqual(row["candidate_decisions"], 0)
        self.assertIsNone(row["candidate_decision_p50_ms"])
        self.assertEqual(row["candidate_turn_p50_ms"], 500)
        self.assertIsNone(row["candidate_play_turn_p95_ms"])
        self.assertEqual(row["baseline_play_turn_p95_ms"], 70)
        self.assertIsNone(row["candidate_decision_max_ms"])
        self.assertEqual(row["baseline_decision_max_index"], 2)

    def test_scheduled(self):
        self.launch["duel_turn_ms"] = 500
        self.save_launch()
        for part in self.folder.glob("*.jsonl"):
            rows = list(map(json.loads, part.read_text().splitlines()))
            for row in rows:
                row["ScheduledTurnMs"] = 500
                row["DecisionTimes"][2]["StoppedForTime"] = True
            part.write_text("".join(json.dumps(r) + "\n" for r in rows))
        row = summarize(self.folder)
        self.assertEqual(row["search"], "scheduled")
        self.assertEqual(row["candidate_search_stops"], 8)
        self.assertEqual(row["baseline_search_stops"], 0)

    def test_duplicate_part(self):
        part = self.folder / "opponent-0.jsonl"
        part.unlink()
        part.symlink_to(self.folder / "primary-0.jsonl")
        with self.assertRaisesRegex(ValueError, "重复分片"):
            summarize(self.folder)

    def test_reject(self):
        part = self.folder / "opponent-0.jsonl"
        game, other = map(json.loads, part.read_text().splitlines())
        part.write_text(json.dumps({k: v for k, v in game.items() if k != "OpponentSteps"}) + "\n" + json.dumps(other))
        with self.assertRaises(ValueError):
            summarize(self.folder)
        for invalid in (dict(OpponentSteps=4), dict(DecisionTimes=game["DecisionTimes"][1:]),
                        dict(FirstSeat=2), dict(MulliganTrial={}), dict(DecisionTimes=game["DecisionTimes"][:-1]),
                        dict(Seed=72), dict(Seat=2), dict(Error=""), dict(ScheduledTurnMs=500)):
            part.write_text(json.dumps(game | invalid) + "\n" + json.dumps(other))
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                summarize(self.folder)
        part.write_text(json.dumps(game) + "\n" + json.dumps(other))
        self.launch["opponent.model"] = "candidate"
        self.save_launch()
        with self.assertRaisesRegex(ValueError, "duel conditions"):
            summarize(self.folder)


if __name__ == "__main__":
    unittest.main()

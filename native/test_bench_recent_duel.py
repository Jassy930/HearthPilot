"""无模型检查并发复验的角色、活动轮差分和失败条件。"""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from bench_recent_duel import client_counts, driver, early_delta, fields, games, profile, service_counts, snapshot


class RecentDuel(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name).resolve()
        self.manifest = self.run_dir / "duel-run.tsv"
        self.manifest.write_text("candidate_port\t11\nbaseline_port\t12\n")

    def test_driver(self):
        original = Path(__file__).with_name("sample.sh").read_text()
        script = driver(original)
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        self.assertNotIn("HEARTHPILOT_COMPACT_DECK_CACHE", script)
        self.assertNotIn("HEARTHPILOT_EARLY_POLICY", script)
        early = driver(original, early=True)
        subprocess.run(["bash", "-n"], input=early, text=True, check=True)
        self.assertIn('"HEARTHPILOT_EARLY_POLICY=$HEARTHPILOT_EARLY_POLICY"', early)
        self.assertNotIn("HEARTHPILOT_COMPACT_DECK_CACHE", early)
        self.assertIn('"HEARTHPILOT_COMPACT_DECK_CACHE=$HEARTHPILOT_COMPACT_DECK_CACHE"', driver(original, True))
        self.assertIn('policy_server="$BASELINE_SERVER" start_server "$baseline"', script)
        self.assertEqual(script.count('if [[ $run == "$MEASURE" ]]'), 2)
        self.assertEqual(script.count('"$PROBE" snapshot'), 3)
        with self.assertRaises(ValueError):
            driver(original.replace('start_server "$baseline"', "unknown"))

    def test_identity(self):
        info = {}
        with self.manifest.open("a") as f:
            for port, role in (("11", "candidate"), ("12", "baseline")):
                data = dict(static_weights=True, mask_hand_age=True, history_mode="none")
                public = role == "candidate"
                if public:
                    data.update(history_mode="public", use_deck_context=True, action_head="query", public_history="recent")
                info[port] = data
                path = self.run_dir / role
                with ZipFile(path, "w") as z:
                    z.writestr("f/extra/vocab.json", json.dumps(data))
                    z.writestr("f/extra/preprocess", "3 deck_v2" if public else "3 none_v2")
                print(role, path, file=f, sep="\t")
        with patch("bench_recent_duel.control", side_effect=lambda port, op: info[port] if op == "vocab" else {}):
            snapshot(self.run_dir, "warm")
            info["11"] = info["12"]
            with self.assertRaisesRegex(ValueError, "元数据"):
                snapshot(self.run_dir, "warm")
        self.manifest.write_text(self.manifest.read_text().replace("port\t12", "port\t11"))
        with self.assertRaises(ValueError):
            fields(self.run_dir)

    def test_service(self):
        log = self.run_dir / "server.log"
        log.write_text("Recent graph enabled\nREADY 11\n" + "".join(
            f"Deck prepared rows={n}\nRecent graph calls={k} captured=1 replayed={k-5}\n"
            for n, k in [(11, 5), (13, 6), (48, 7)]))
        stats = [dict(candidate=dict(rows=n, batches=b, ties=0, graphs=0, fallback=n))
                 for n, b in [(11, 5), (16, 7), (51, 9)]]
        rounds = service_counts(self.run_dir, "candidate", "B", stats)
        self.assertEqual(rounds["primary"]["unprepared"], 3)
        self.assertEqual(rounds["opponent"]["rows_per_batch"], 17.5)
        self.assertEqual(rounds["opponent"]["calls"], 1)
        with self.assertRaises(ValueError):
            service_counts(self.run_dir, "candidate", "A", stats)
        log.write_text(log.read_text().replace("calls=7", "calls=9"))
        with self.assertRaises(ValueError):
            service_counts(self.run_dir, "candidate", "B", stats)

    def test_cache(self):
        line = "AutoStone bench client cache slot=0 batches=2 rows=4 cache_hits=1 batch_hits=1 server_rows=2\n"
        for i in range(2):
            f = self.run_dir / f"primary-{i}.log"
            f.write_text(json.dumps(dict(games=2, seconds=1+i)) + "\n" + line)
        counts, elapsed = client_counts(self.run_dir, "primary", 2)
        self.assertEqual((counts["server_rows"], elapsed), (4, 2))
        for bad in (line + line, line.replace("rows=4", "rows=8")):
            f.write_text('{"games":2,"seconds":1}\n' + bad)
            with self.assertRaises(ValueError):
                client_counts(self.run_dir, "primary", 2)

    def test_storage(self):
        log = self.run_dir / "server.log"
        snapshots = [(4, "1 2 1 2 0 0 0 0 100"), (10, "1 4 2 5 0 1 40 80 140"), (20, "1 5 3 8 1 1 40 80 120")]
        text = "READY 11\n" + "".join(f"Deck prepared rows={n}\nDeck storage {s}\n" for n, s in snapshots)
        log.write_text(text)
        stats = [dict(candidate=dict(rows=n, batches=b, ties=0, graphs=0, fallback=n))
                 for n, b in [(4, 2), (10, 4), (20, 5)]]
        rounds = service_counts(self.run_dir, "candidate", "B", stats, True)
        self.assertEqual(rounds["primary"]["storage"]["saved_bytes"], 80)
        self.assertEqual(rounds["opponent"]["storage"], dict(calls=1, misses=1, encoded=3, clears=1,
                         copies=0, copied_bytes=0, saved_bytes=0, retained_bytes=120))
        with self.assertRaises(ValueError):
            service_counts(self.run_dir, "candidate", "A", stats, True)
        for bad in ("0 5 3 8 1 1 40 80 120", "1 6 3 8 1 1 40 80 120", "1 5 3 8 0 1 40 80 120",
                    "1 5 3 8 1 1 40 80 67108865", "1 5 3 8 1 1 40 80"):
            log.write_text(text.replace(snapshots[-1][1], bad))
            with self.assertRaises(ValueError):
                service_counts(self.run_dir, "candidate", "B", stats, True)

    def test_scheduled(self):
        def records(paths):
            return [dict(Seed=3, Seat=1, FirstSeat=2, ScheduledTurnMs=500,
                         DecisionTimes=[dict(Turn=1, Seat=1, Ms=480, StoppedForTime=True)])]
        with self.assertRaises(ValueError):
            games(self.run_dir, records)
        self.assertTrue(games(self.run_dir, records, 500)["primary", 3, 1, 2]["DecisionTimes"][0]["StoppedForTime"])

    def test_early(self):
        log = self.run_dir / "server.log"
        warm, first, last = "1 1 1 0 1 1 0 0", "1 2 2 1 2 2 1 0", "1 3 2 2 3 3 1 0"
        log.write_text("READY 11\n" + "".join(f"Deck prepared rows={n}\nDeck early {s}\n"
                                             for n, s in ((2, warm), (10, first), (19, last))))
        stats = [dict(candidate=dict(rows=n, batches=b, ties=0, graphs=0, fallback=n))
                 for n, b in [(2, 2), (10, 4), (19, 7)]]
        rounds = service_counts(self.run_dir, "candidate", "B", stats, early=True)
        self.assertEqual(rounds["primary"]["early"], dict(mixed=1, roots=1, branches=1, values=1,
                                                         sent=1, deferred=1, failed=0))
        self.assertEqual(rounds["opponent"]["early"]["deferred"], 0)
        self.assertEqual(early_delta("0 0 0 0 0 0 0 0", "0 1 2 1 1 0 0 0", False, 2, 4)["roots"], 2)
        for bad in (warm, first + " 0", "1 2 2 1 2 3 1 0", "1 2 2 1 2 2 1 1",
                    "1 2 2 1 1 2 1 0", "1 2 2 1 2 1 2 0", "1 3 2 1 3 2 1 0"):
            with self.assertRaises(ValueError):
                early_delta(warm, bad, True, 2, 8)
        with self.assertRaises(ValueError):
            service_counts(self.run_dir, "candidate", "A", stats, early=True)
        with self.assertRaises(ValueError):
            service_counts(self.run_dir, "candidate", "A", stats)

    def test_profile(self):
        # 一轮有两个策略请求、一个估值请求。策略缺一副牌表，按原批量重算。
        head = [1, 1, 0, 2, 150, 40, 4, 12]
        ops = [1, 1, 190, 40, 1, 6, 190, 150, 1, 39, 190, 40]
        policy = [0]*14 + [1, 40, 131, 40, 1, 131, 2] + [0]*14
        value = [1, 6, 35, 6, 0, 0, 0] + [0]*28
        counts = dict(rows=46, batches=2, prepared=46)
        line = " ".join(map(str, head + ops + policy + value))
        p = profile(line, counts)
        self.assertEqual(p["policy"]["33-64"]["encoded"], 2)
        self.assertEqual(p["ops"]["branch"]["other_ns"], 40)
        for bad in (line + " 0", line[:-2], line.replace("131 40", "131 39"),
                    line.replace("1 39", "1 40"), line.replace("150 40", "129 40")):
            with self.assertRaises(ValueError):
                profile(bad, counts)
        with self.assertRaises(ValueError):
            profile(line, counts | {"batches": 3})

    def test_only_times_removed(self):
        def run(ms, turn):
            return games(self.run_dir, lambda paths: [
                dict(Seed=3, Seat=1, FirstSeat=2, AvgDecisionMs=ms, DecisionTimes=[dict(Turn=turn, Seat=1, Ms=ms)])])
        self.assertEqual(run(1, 1), run(52, 1))
        self.assertNotEqual(run(1, 1), run(1, 2))

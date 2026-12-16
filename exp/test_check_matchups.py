from collections import Counter
from itertools import chain
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

from check_matchups import check, indexed_lines, offline_rollout_shards, read_shard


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

    def training_games(self):
        token = dict(CardId="H", Zone=1, Slot=0, Attrs=[0] * 44, CompIds=["A"], CompRoles=[1])

        def state(seat):
            dense = [0] * 128
            dense[33] = int(seat == 1)
            return dict(Turn=1, Dense128=dense, OwnDeck=[dict(Id="C", Count=1)], OppPlayed=[],
                        Tokens=[token, dict(token, Zone=2)])

        event = dict(Turn=0, TurnStep=0, EventType=12, IsOwn=True, SourceCardId="", TargetCardId="",
                     TargetSide=0, Delta6=[0] * 6)
        action = dict(ActionType=5, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=-1, ChooseOne=-1,
                      SourceCardId="", TargetCardId="", HasTarget=False, TargetIsOwnHero=False,
                      TargetIsEnemyHero=False, IsMinionPlayWithBoard=False)
        turn = dict(Turn=1, OwnHp=30, OppHp=30)

        def history(seat):
            return [dict(event, IsOwn=seat == 1), *(dict(event, Turn=1, EventType=6, IsOwn=i == seat) for i in (1, 2))]

        return [dict(game, Turns=2, EventsSeat1=history(1), EventsSeat2=history(2),
                     Turn0Samples=[dict(Seat=seat, State=state(seat)) for seat in (1, 2)],
                     EotSamples=[dict(turn, Seat=1, State=state(1), EventCursor=2)],
                     Steps=[dict(step, **turn, State=state(step["Seat"]), EventCursor=step["Seat"],
                                 OldLogProb=-1, OldValueProb=.5, OppHandIds=[], OppDeckCounts=[],
                                 Actions=[action, dict(action, ActionType=3)]) for step in game["Steps"]])
                for game in self.games[::2]]

    def test_training_initiative_follows_opening_seat(self):
        binary = Path(__file__).resolve().parents[1] / "native/build/check_matchups"
        with tempfile.TemporaryDirectory() as tmp:
            plan, shard = Path(tmp) / "plan.json", Path(tmp) / "rollout-0.jsonl"
            plan.write_text(json.dumps(self.plan))
            for field, seat, value in ((None, 0, 0), ("all", 2, 0), ("all", 1, 1), ("all", 1, .5),
                                       ("Steps", 1, 1), ("EotSamples", 2, 0)):
                games = self.training_games()
                game = games[0]
                game["EventsSeat1"], game["EventsSeat2"] = game["EventsSeat2"], game["EventsSeat1"]
                for stage in ("Turn0Samples", "Steps", "EotSamples"):
                    for row in game[stage]:
                        row["Seat"] = 3 - row["Seat"]
                        if row["Seat"] == seat and field in ("all", stage):
                            row["State"]["Dense128"][33] = value
                if field:
                    with self.assertRaisesRegex(ValueError, "initiative"):
                        check(self.plan, map(json.dumps, games), 1, audit=Counter())
                else:
                    check(self.plan, map(json.dumps, games), 1, audit=Counter())
                if binary.exists():
                    shard.write_text("\n".join(map(json.dumps, games)))
                    result = subprocess.run([binary, plan, "--training", shard], capture_output=True)
                    self.assertEqual(result.returncode == 0, field is None, result.stderr)
                    if field:
                        self.assertIn(b"initiative", result.stderr)

    def test_rewind_coverage_counts_both_orders_and_single_capped_score(self):
        games = self.training_games()
        for i, game in enumerate(games):
            step = game["Steps"][1]
            cards = ["TIME_000tb", "TIME_000ta"] if i % 2 else ["TIME_000ta", "TIME_000tb"]
            step["Actions"] = [dict(a, ActionType=4, TargetCardId=card)
                               for a, card in zip(step["Actions"], cards, strict=True)]
            for seat in (1, 2):
                game[f"EventsSeat{seat}"][2]["EventType"] = 5
        games[0]["Steps"][1]["SearchVisits"] = [8, 0]
        games[1]["Steps"][1].update(SearchVisits=[1, 0], SearchQ=[12., 0.])
        audit = Counter()
        check(self.plan, map(json.dumps, games), 1, audit=audit)
        self.assertEqual((audit["rewind_offers"], audit["rewind_taken"], audit["rewind_both_visited"],
                          audit["rewind_single_q12"]), (4, 2, 2, 1))

    def test_training_history_rejects_future_or_hidden_inputs(self):
        games = self.training_games()

        def verify():
            audit = Counter()
            check(self.plan, map(json.dumps, games), 1, audit=audit)
            return audit

        self.assertEqual(verify()["privileged_both"], 8)
        history = games[0]["EventsSeat1"]
        for patch, message in ((dict(Turn=2), "order"), (dict(EventType=8, IsOwn=False, SourceCardId="A"), "action"),
                               (dict(EventType=9, IsOwn=False, TargetCardId="A", TargetSide=5), "hand target")):
            first = history[0]
            history[0] = dict(first, **patch)
            with self.assertRaisesRegex(ValueError, message):
                verify()
            history[0] = first
        games[0]["EotSamples"][0]["Turn"] = 0
        with self.assertRaisesRegex(ValueError, "future"):
            verify()
        games[0]["EotSamples"][0]["Turn"] = 1
        games[0]["Steps"][0]["EventCursor"] = 2
        with self.assertRaisesRegex(ValueError, "cursor"):
            verify()

    def test_same_turn_future_cursor(self):
        games = self.training_games()
        game = games[0]
        first, other = game["Steps"]
        first["Actions"] = [dict(first["Actions"][0], ActionType=0), first["Actions"][1]]
        game["Steps"].insert(1, dict(first, EventCursor=3))
        game["Steps"].insert(2, dict(first, EventCursor=4, Actions=other["Actions"]))
        other["EventCursor"] = 5
        game["EotSamples"][0]["EventCursor"] = 5
        for seat in (1, 2):
            events = game[f"EventsSeat{seat}"]
            events[1]["EventType"] = 1
            events.insert(2, dict(events[1], EventType=13))
            events.insert(3, dict(events[1]))
            events.insert(4, dict(events[1], EventType=6))
        check(self.plan, map(json.dumps, games), 1, audit=Counter())
        first["EventCursor"] = 3
        with self.assertRaisesRegex(ValueError, "cursor"):
            check(self.plan, map(json.dumps, games), 1, audit=Counter())
        binary = Path(__file__).resolve().parents[1] / "native/build/check_matchups"
        if binary.exists():
            with tempfile.TemporaryDirectory() as tmp:
                plan, shard = Path(tmp) / "plan.json", Path(tmp) / "rollout-0.jsonl"
                plan.write_text(json.dumps(self.plan))
                for cursor in (1, 3):
                    first["EventCursor"] = cursor
                    shard.write_text("\n".join(map(json.dumps, games)))
                    result = subprocess.run([binary, plan, "--training", shard], capture_output=True)
                    self.assertEqual(result.returncode == 0, cursor == 1, result.stderr)
                    if cursor != 1:
                        self.assertIn(b"cursor", result.stderr)

    def test_training_checks_hand_bindings(self):
        binary = Path(__file__).resolve().parents[1] / "native/build/check_matchups"
        with tempfile.TemporaryDirectory() as tmp:
            plan, shard = Path(tmp) / "plan.json", Path(tmp) / "rollout-0.jsonl"
            plan.write_text(json.dumps(self.plan))
            for card in ("BE_EVENT_103e", "TLC_435e", "TLC_442e", "TLC_900e"):
                pair = card == "BE_EVENT_103e"
                a, b = .6931472, 1.0986123
                for zone, x, y, ok in ((6, a, b if pair else 0, True), (6, 0, 0, True), (7, 0, 0, False),
                                       (6, 0, a, pair), (6, a, a, False), (6, a, a + 1e-7, False),
                                       (6, 2.70805, 3.04452, False), (6, b, a, False)):
                    games = self.training_games()
                    tokens = games[0]["Steps"][0]["State"]["Tokens"]
                    tokens.extend(dict(tokens[0], Zone=3, Slot=s) for s in (0, 1))
                    tokens.append(dict(tokens[0], CardId=card, Zone=zone, Attrs=[0] * 8 + [x, y] + [0] * 34))
                    if ok:
                        check(self.plan, map(json.dumps, games), 1, audit=Counter())
                    else:
                        with self.assertRaisesRegex(ValueError, "private hand binding"):
                            check(self.plan, map(json.dumps, games), 1, audit=Counter())
                    if binary.exists():
                        shard.write_text("\n".join(map(json.dumps, games)))
                        result = subprocess.run([binary, plan, "--training", shard], capture_output=True)
                        self.assertEqual(result.returncode == 0, ok, result.stderr)
                        if not ok:
                            self.assertIn(b"private hand binding", result.stderr)

    def test_training_checks_stored_cards(self):
        binary = Path(__file__).resolve().parents[1] / "native/build/check_matchups"
        with tempfile.TemporaryDirectory() as tmp:
            plan, shard = Path(tmp) / "plan.json", Path(tmp) / "rollout-0.jsonl"
            plan.write_text(json.dumps(self.plan))
            for card, zone, column, role, error in (
                ("JAIL_504t", 6, 4, 1, None), ("JAIL_504t", 7, 4, 1, "Private Aya"),
                ("JAIL_504t2", 7, 4, 1, "Private Aya"), ("JAIL_504t3", 7, 4, 1, "Private Aya"),
                ("MEND_046t", 3, 3, 5, "Entity number"), ("TIME_704t", 3, 4, 5, "Entity number"),
                ("BE_055t", 3, 3, 5, "Entity number"), ("BE_055t", 7, 8, 7, None),
                ("EDR_454t", 5, 41, 6, "Entity number"), ("EDR_454t", 5, 42, 6, None),
                ("EDR_259e1", 6, 8, 5, "Entity number"), ("EDR_259e1", 6, 9, 5, None),
                ("EDR_259e1", 7, 9, 5, "Private stored spell"), ("BE_055t", 7, 8, 5, "Private stored spell"),
            ):
                games = self.training_games()
                tokens = games[0]["EotSamples"][0]["State"]["Tokens"]
                attrs = [0] * 44
                attrs[column] = 1
                tokens.append(dict(tokens[0], CardId=card, Zone=zone, Attrs=attrs, CompRoles=[role]))
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        check(self.plan, map(json.dumps, games), 1, audit=Counter())
                else:
                    check(self.plan, map(json.dumps, games), 1, audit=Counter())
                if binary.exists():
                    shard.write_text("\n".join(map(json.dumps, games)))
                    result = subprocess.run([binary, plan, "--training", shard], capture_output=True)
                    self.assertEqual(result.returncode == 0, error is None, result.stderr)
                    if error:
                        self.assertIn(error.encode(), result.stderr)

    def test_private_choices_only_in_privileged_labels(self):
        binary = Path(__file__).resolve().parents[1] / "native/build/check_matchups"
        with tempfile.TemporaryDirectory() as tmp:
            plan, shard = Path(tmp) / "plan.json", Path(tmp) / "rollout-0.jsonl"
            plan.write_text(json.dumps(self.plan))
            answer = "JAIL_EVENT_100t"
            for field in ("labels", "CardId", "CompIds", "OwnDeck", "OppPlayed", "action", "history", "aya"):
                games = self.training_games()
                step = games[0]["Steps"][0]
                step["OppHandIds"] = [answer]
                step["OppDeckCounts"] = [dict(Id=answer, Count=1)]
                if field in ("OwnDeck", "OppPlayed"):
                    step["State"][field] = step["OppDeckCounts"]
                elif field in ("CardId", "CompIds"):
                    step["State"]["Tokens"][0][field] = answer if field == "CardId" else [answer]
                elif field == "action":
                    step["Actions"][1]["TargetCardId"] = answer
                elif field == "history":
                    games[0]["EventsSeat2"][1]["SourceCardId"] = answer
                elif field == "aya":
                    step["State"]["Dense128"][98] = .25
                error = "Private Aya" if field == "aya" else "Watfin"
                if field == "labels":
                    check(self.plan, map(json.dumps, games), 1, audit=Counter())
                else:
                    with self.assertRaisesRegex(ValueError, error):
                        check(self.plan, map(json.dumps, games), 1, audit=Counter())
                if binary.exists():
                    shard.write_text("\n".join(map(json.dumps, games)))
                    result = subprocess.run([binary, plan, "--training", shard], capture_output=True)
                    self.assertEqual(result.returncode == 0, field == "labels", result.stderr)
                    if field != "labels":
                        self.assertIn(error.encode(), result.stderr)

    def test_native_training(self):
        binary = Path(__file__).resolve().parents[1] / "native/build/check_matchups"
        if not binary.exists():
            self.skipTest("make -C native build/check_matchups")
        with tempfile.TemporaryDirectory() as tmp:
            plan, shard = Path(tmp) / "plan.json", Path(tmp) / "rollout-0.jsonl"
            plan.write_text(json.dumps(self.plan))
            for path, invalid in (("", None), ("Turn0Samples.0.Seat", 2), ("EotSamples", []),
                                  ("EventsSeat2.0.Delta6", []), ("Steps.0.EventCursor", 2),
                                  ("Steps.0.State.Dense128", [0] * 127), ("Steps.0.State.Tokens.0.Attrs", []),
                                  ("Steps.1.State.Dense128", [0] * 88 + [1] + [0] * 39),
                                  ("Steps.0.State.Tokens.0.CompRoles", []), ("Steps.0.State.Tokens.0.CompIds", None),
                                  ("Steps.0.OppHandIds", None), ("Steps.0.OppDeckCounts", None),
                                  ("Steps.0.State.OwnDeck.0.Count", 0), ("Steps.0.State.OppPlayed", None),
                                  ("Steps.1.Actions.0.SourceTokenIdx", 3), ("Steps.0.OldValueProb", None)):
                games = self.training_games()
                if path:
                    obj = games[0]
                    *keys, last = path.split(".")
                    for key in keys:
                        obj = obj[int(key) if key.isdigit() else key]
                    if invalid is None:
                        del obj[last]
                    else:
                        obj[last] = invalid
                shard.write_text("\n".join(map(json.dumps, games)))
                result = subprocess.run([binary, plan, "--training", shard], capture_output=True)
                self.assertEqual(result.returncode, int(bool(path)), (path, result.stderr))
                self.assertEqual(bool(result.stdout), not path)

    def test_partial_and_duplicate(self):
        for games in (self.games[:-1], self.games[:-1] + self.games[:1],
                      [dict(self.games[0], Error="aborted"), *self.games[1:]]):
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

    def test_rollout_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, packed = root / "rollout-0.jsonl", root / "sibling-0.jsonl.zst"
            for name in (raw, packed, root / "warm.jsonl", root / "rollout-1.jsonl.zst.tmp", root / "warm.jsonl.zst"):
                name.touch()
            self.assertEqual(offline_rollout_shards(root), [raw, packed])
            packed.with_suffix("").touch()
            with self.assertRaisesRegex(ValueError, "Both raw and compressed"):
                offline_rollout_shards(root)

    def test_zstd(self):
        binary = Path(__file__).resolve().parents[1] / "native/build/check_matchups_zstd"
        if not binary.exists():
            self.skipTest("make -C native build/check_matchups_zstd")
        try:
            from compression import zstd
        except ImportError:
            from backports import zstd
        with tempfile.TemporaryDirectory() as tmp:
            plan, a, b = (Path(tmp) / name for name in ("plan.json", "a.jsonl", "b.jsonl.zst"))
            plan.write_text(json.dumps(self.plan))
            a.write_text("\n".join(map(json.dumps, self.games[::2])), encoding="utf-8-sig")
            odd = self.games[1::2]
            odd[0]["Extra"] = random.Random(3).randbytes(150000).hex()
            raw = "\r\n".join(map(json.dumps, odd)).encode("utf-8-sig")
            packed = subprocess.check_output([binary, "--pack"], input=raw)
            self.assertEqual(zstd.decompress(packed), raw)
            b.write_bytes(packed)

            def run():
                return subprocess.run([binary, plan, b, a, "--group-k", "2"], capture_output=True)

            stats = check(self.plan, chain(read_shard(a), read_shard(b)), 2)
            self.assertEqual(json.loads(run().stdout), stats)
            for path, games in ((a, self.games[::2]), (b, odd)):
                rows = list(indexed_lines(path))
                self.assertEqual([json.loads(line) for _, line in rows], games)
                for pos, line in reversed(rows):
                    self.assertEqual(next(indexed_lines(path, pos)), (pos, line))
            for corrupt in (b"", packed[:-1], packed[:-1] + bytes([packed[-1] ^ 1]),
                            packed + b"x", zstd.compress(raw)):
                b.write_bytes(corrupt)
                result = run()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                with self.assertRaises((ValueError, zstd.ZstdError)):
                    list(read_shard(b))
            b.write_bytes(packed[:rows[-1][0]])
            self.assertNotEqual(run().returncode, 0)
            with self.assertRaisesRegex(ValueError, "Expected 8 games"):
                check(self.plan, chain(read_shard(a), read_shard(b)), 2)

    @unittest.skipUnless(sys.platform == "linux", "Linux 采样管道")
    def test_mulligan_only_requires_fixed_duel(self):
        script = Path(__file__).resolve().parents[1] / "native/sample.sh"
        for flags in (["--zstd"], ["--turn-budget-ms", "500", "--duel"]):
            proc = subprocess.run(["bash", script, "--mulligan-only", *flags], capture_output=True)
            self.assertEqual(proc.returncode, 2)
            self.assertIn(b"--duel", proc.stderr)

    @unittest.skipUnless(sys.platform == "linux", "Linux 采样管道")
    def test_sample_zstd(self):
        native = Path(__file__).resolve().parents[1] / "native"
        binary = native / "build/check_matchups_zstd"
        if not binary.exists():
            self.skipTest("make -C native build/check_matchups_zstd")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = root / "native/build"
            (build / "cpp").mkdir(parents=True)
            (build / binary.name).symlink_to(binary)
            script = root / "native/sample.sh"
            shutil.copy(native / "sample.sh", script)
            (root / "plan.json").write_text(json.dumps(self.plan))
            raw = root / "games.jsonl"
            original = "".join(json.dumps(game) + "\n" for game in self.training_games())
            raw.write_text(original)

            with raw.open("rb") as src, open("/dev/full", "wb") as full:
                failed = subprocess.run([binary, "--pack"], stdin=src, stdout=full, stderr=subprocess.PIPE)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(b"Write error", failed.stderr)
            self.assertEqual(raw.read_text(), original)

            def stub(name, code):
                path = build / name
                path.write_text("#!/bin/bash\nset -eu\n" + code)
                path.chmod(0o755)

            stub("matchups", "cat plan.json")
            stub("policy_server", "echo READY 1; exec sleep 30")
            stub("cpp/Experiment", """
out=${!#}
if [[ $out != out=/dev/fd/3 ]]; then exit 0; fi
echo diagnostics
if [[ ${LEGACY:-0} == 0 ]]; then echo 'AutoStone opponent hand age: masked' >&2; fi
cat games.jsonl > /dev/fd/3
exit "$PRODUCER_EXIT"
""")
            for code in (0, 7):
                run = root / str(code)
                proc = subprocess.run(["bash", script, "--zstd", root / "plan.json", run,
                                       "100", "42", "2", "1"], capture_output=True, timeout=10,
                                      env=dict(os.environ, PRODUCER_EXIT=str(code)))
                self.assertEqual(proc.returncode == 0, code == 0, proc.stderr)
                self.assertEqual((run / "checked.json").exists(), code == 0)
                self.assertEqual((run / "rollout-0.jsonl.zst").exists(), code == 0)
                self.assertFalse((run / "rollout-0.jsonl").exists())
                self.assertEqual(raw.read_text(), original)
                if code:
                    self.assertGreater((run / "rollout-0.jsonl.zst.tmp").stat().st_size, 0)
            for reason in ("unconfirmed", "legacy", "incomplete"):
                run = root / reason
                if reason == "incomplete":
                    raw.write_text("\n".join(map(json.dumps, self.games[::2])))
                flags = ["--population", root / "plan.json"] if reason == "unconfirmed" else []
                proc = subprocess.run(["bash", script, *flags, "--zstd", root / "plan.json", run,
                                       "100", "42", "2", "1"], capture_output=True, timeout=10,
                                      env=dict(os.environ, PRODUCER_EXIT="0", LEGACY=str(int(reason == "legacy"))))
                self.assertNotEqual(proc.returncode, 0)
                if flags:
                    self.assertIn("没有确认".encode(), proc.stderr)
                if reason == "legacy":
                    self.assertIn("手牌年龄".encode(), proc.stderr)
                self.assertFalse((run / "checked.json").exists())
                self.assertFalse((run / "rollout-0.jsonl.zst").exists())

    def test_native_duels(self):
        binary = Path(__file__).resolve().parents[1] / "native/build/check_matchups"
        if not binary.exists():
            self.skipTest("make -C native build/check_matchups")
        with tempfile.TemporaryDirectory() as tmp:
            plan, a, b, c = (Path(tmp) / name for name in ("plan.json", "a.jsonl", "b.jsonl", "c.jsonl"))
            plan.write_text(json.dumps(self.plan))

            def duels(winners):
                return [dict(row, Steps=12, Turns=5, Winner=w) for row, w in zip(self.games[::2], winners)]

            def write(path, rows):
                path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8-sig")

            def run(*paths):
                return subprocess.run([binary, plan, "--duel", *paths], capture_output=True, text=True)

            primary = duels([1, 1, 2, 1])
            opponent = duels([2, 0, 1, 2])
            write(a, primary[:2])
            write(b, primary[2:])
            write(c, reversed(opponent))
            stats = json.loads(run(b, a, "--swap", c).stdout)
            self.assertEqual(stats["paired_seeds"], 2)
            self.assertEqual(stats["primary"]["first_wins"], 1)
            self.assertEqual(stats["opponent"]["second_wins"], 1)
            both = stats["combined"]
            self.assertEqual((both["games"], both["wins"], both["losses"], both["draws"]), (8, 2, 5, 1))
            self.assertEqual(both["winrate"], .25)
            self.assertEqual(both["seed_win_histogram"], [1, 0, 1, 0, 0])
            self.assertEqual(both["seed_wr_ci95"][0], 0.)
            self.assertAlmostEqual(both["seed_wr_ci95"][1], .25 + 1.95996398454 * .25)
            for paths in ((a, b), (a, b, "--swap"), (a, b, "--swap", b, a)):
                self.assertNotEqual(run(*paths).returncode, 0)
            for rows in (opponent[:-1], opponent + opponent[:1], [dict(opponent[0], Winner=-1), *opponent[1:]],
                         [dict(opponent[0], Error="aborted"), *opponent[1:]],
                         [dict(opponent[0], Primary="A"), *opponent[1:]], [dict(opponent[0], Turns=0), *opponent[1:]],
                         [dict(opponent[0], Steps=[]), *opponent[1:]]):
                write(c, rows)
                result = run(a, b, "--swap", c)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
            plan.write_text(json.dumps(dict(self.plan, Pairs=self.plan["Pairs"][:1])))
            write(c, opponent[:2])
            self.assertEqual(json.loads(run(a, "--swap", c).stdout)["combined"]["seed_wr_ci95"], [None, None])
            for swap, (path, rows) in enumerate(((a, primary[:2]), (c, opponent[:2]))):
                for row in rows:
                    seat = row["Seat"]
                    row["MulliganTrial"] = dict(Seat=3-seat if swap else seat, Cards=["x", "x"], Kept=[True, False])
                write(path, rows)
                if not swap:
                    self.assertNotEqual(run(a, "--swap", c).returncode, 0)
            self.assertTrue(json.loads(run(a, "--swap", c).stdout)["mulligan_only"])
            for invalid in [dict(Kept=[False]), dict(Seat=opponent[0]["Seat"]), dict(Cards=["x", "GAME_005"])]:
                bad = dict(opponent[0], MulliganTrial=dict(opponent[0]["MulliganTrial"], **invalid))
                write(c, [bad, opponent[1]])
                self.assertNotEqual(run(a, "--swap", c).returncode, 0)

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

"""仅用合成对局、回放和二进制帧覆盖隐藏对照，离线运行。"""
from collections import Counter
from contextlib import ExitStack, nullcontext, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import duel_hidden_rpc as probe
from deck_pool import Deck
from test_trace_duel_rpc import answer, fixture, trace, write


def put(path, value):
    path.write_text(json.dumps(value))


class Hidden(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(probe, "SEEDS", (42,)))
        stack.enter_context(patch.object(probe, "decode_deck",
                             lambda code: Deck(2, "MAGE", Counter({code: 30}), Counter(), Counter())))
        self.pop = self.root / "population.json"
        self.pool = {str(i): f"code{i}" for i in range(100)}
        put(self.pop, self.pool)
        (self.root / "seeds").write_text("42\n")
        for arm in probe.ARMS:
            self.arm(arm)
        self.registry = probe.register(self.root, self.pop) | dict(identity={"candidate": "test"},
                                                                 starting={"42": [[2, 1, 0, 1]]})
        put(self.root / "registry.json", self.registry)

    def arm(self, arm):
        path = self.root / f"42-{arm}"
        games, calls = fixture(path)
        rival = "2" if arm == "b3" else "1"
        plan = dict(First=42, Decks=[dict(Label=k, Code=v) for k, v in self.pool.items()], Pairs=[[0, int(rival)]])
        put(self.root / f"{arm[0]}-42.json", plan)
        put(path / "plan.json", plan)
        put(path / "population.json", self.pool)
        rows = []
        for g in games:
            g.update(Primary="0", Opponent=rival, Turns=1, GumbelFallbacks=[])
            g["DecisionTimes"][0]["Ms"] = len(arm) + int(arm[1])
            seat = g["Seat"]
            t = dict.fromkeys(probe.VISIBLE, 0)
            t.update(Seat=seat, Seed=42, GameTurns=1, Winner=2, Turn=1, ActorSeat=1, TelemetryErrorCount=0,
                     Deck="0" if seat == 1 else rival, OppDeck=rival if seat == 1 else "0",
                     StartOwnHandCardIds=["private-card"], StartOppHandCount=6, Actions=["move"])
            rows.append(t)
        for i, (role, req, reply) in enumerate(calls[2:], 2):
            c = trace.Call(i, role, req, reply).decode()
            raw = bytearray(req)
            for offset in c.dense_offsets:
                struct.pack_into("<f", raw, offset + 33 * 4, int(i not in (2, 7)))
                if c.turn == 0 and role == "baseline":
                    struct.pack_into("<f", raw, offset, float(rival))
            calls[i][1] = bytes(raw)
        write(path, games, calls)
        (path / "turns.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (path / "replay.log").write_text("PASS duels=2\n")
        (path / "primary-0.log").write_text(
            'Public population installed: 100\nAutoStone opponent hand age: masked\n{"games":2,"seconds":1}\n'
            'AutoStone bench client cache slot=0 batches=1 rows=1 cache_hits=0 batch_hits=0 server_rows=1\n')
        put(path / "trace.json", dict(identity={"candidate": "test"}, arm=arm, seed=42, cache=True,
                                      frames=len(calls), client=trace.client_counts(path, "primary", 1)[0]))

    def read(self, arm="a1"):
        return probe.load_arm(self.root, self.registry, 42, arm)

    def test_matched_and_invalid_arm(self):
        result = probe.report(self.root)
        self.assertEqual(result["counts"], {"matched": 1})
        self.assertEqual(result["verified_games"], 8)
        self.assertEqual(result["results"][42]["change"]["frames"], 3)
        self.assertNotIn("private-card", json.dumps(result))
        (self.root / "42-a4/replay.log").write_text("FAIL\n")
        result = probe.report(self.root)
        self.assertEqual(result["counts"], {"invalid": 1})
        self.assertEqual(result["verified_games"], 6)
        self.assertIn("a4", result["results"][42]["errors"])

    def test_control_instability_has_priority(self):
        path = self.root / "42-a2/turns.jsonl"
        path.write_text(path.read_text().replace("move", "other"))
        row = probe.report(self.root)["results"][42]
        self.assertEqual(row["status"], "unstable")
        self.assertEqual(row["change"]["status"], "matched")
        self.assertEqual(row["controls"]["a2"]["first"], dict(index=2, kind="action"))

    def test_public_change_does_not_mask_mulligan_difference(self):
        a, b = self.read(), self.read("b3")
        b[1]["StartOppHandCount"] = 7
        changed = probe.compare(a, b, False)
        self.assertEqual(changed["status"], "public_change")
        self.assertEqual(changed["changed"], ["StartOppHandCount"])
        self.assertNotIn("roots", changed)
        choice, c = b[0][2, "candidate"]
        c.number += 21
        self.assertEqual(probe.compare(a, b, False), changed)
        choice["LegalIndex"] = 1
        self.assertEqual(probe.compare(a, b, False)["status"], "mulligan_diff")
        choice["LegalIndex"] = 0
        c.request += b"x"
        self.assertEqual(probe.compare(a, b, False)["mulligan_diff"][0]["kind"], "request")

    def test_first_difference_and_actions_without_frames(self):
        a, b = self.read(), self.read("b3")
        x = b[3][2][1]
        x.reply = answer(x.request, logits=(0., 1.))
        x.decode()
        delta = probe.compare(a, b, False)["first"]
        self.assertEqual((delta["kind"], delta["frame"], delta["top1"]), ("reply", 1, 1))
        x.request += b"x"
        self.assertEqual(probe.compare(a, b, False)["first"]["kind"], "request")
        b[3].clear()
        self.assertEqual(probe.compare(a, b, False)["first"]["kind"], "frames")
        a[3].clear()
        self.assertEqual(probe.compare(a, b, False)["status"], "unobserved")
        for side in (a, b):
            side[2][0][0]["LegalCount"] = 1
        self.assertEqual(probe.compare(a, b, False)["status"], "no_root")
        b[2].append(b[2][0])
        self.assertEqual(probe.compare(a, b, False)["first"]["kind"], "prefix_length")

    def test_population_and_schedule(self):
        with self.assertRaisesRegex(ValueError, "先验"):
            probe.validate(self.registry, dict(reversed(self.pool.items())))
        with self.assertRaisesRegex(ValueError, "同职业"):
            probe.validate(self.registry | dict(pairs={"42": [0, 1, 1]}), self.pool)
        self.registry["starting"]["42"][0][0] = 5
        with self.assertRaisesRegex(ValueError, "起始牌表"):
            self.read()
        (self.root / "seeds").write_text("42\n42\n")
        with self.assertRaisesRegex(ValueError, "种子"):
            probe.register(self.root, self.pop)

    def test_explicit_server_population(self):
        with patch.object(trace.subprocess, "Popen") as popen, ExitStack() as stack:
            engine = self.root / "frozen"
            trace.start(stack, self.root, (1, 2), "plan.json", 42, True, engine=engine, population=self.pop)
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[0], engine.resolve())
            self.assertIn(f"population={self.pop}", cmd)
            self.assertIn("workers=1", cmd)
            self.assertIn("lethal_k=64", cmd)
            self.assertIn("rollout_k=16", cmd)

    def test_record_uses_frozen_services_and_fresh_output(self):
        duel = self.root / "duel"
        duel.mkdir()
        put(duel / "plan.json", dict(Decks=self.registry["decks"]))
        put(duel / "duel.json", {})
        info = trace.SEARCH | {"primary.model": "candidate", "primary.opp_model": "baseline",
                "candidate": "query", "baseline": "base", "candidate_port": "3", "baseline_port": "4",
                "engine": "frozen", "policy_server": "service", "mulligan_only": "0",
                "AUTOSTONE_BENCH_CLIENT_CACHE": "1", "HEARTHPILOT_DECK_PREP": "1",
                "HEARTHPILOT_DECK_GRAPHS": "0", "candidate_preparation": "flat_v1 recent",
                "baseline_preparation": "unsupported"}
        (duel / "duel-run.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in info.items()))
        vocab = dict(static_weights=True, mask_hand_age=True, action_head="query", public_history="recent", vocab={})
        models = {"query": (vocab, b"deck_v2"), "base": (vocab, b"none_v2")}
        modules = dict(bench_policy_service=SimpleNamespace(server=lambda *args: nullcontext((0, 1, None))),
                       multideck=SimpleNamespace(deck_tokens=lambda *args: [[2, 1, 0, 1]]))
        out = self.root / "fresh"
        with patch.dict(os.environ), patch.dict(sys.modules, modules), redirect_stderr(StringIO()), \
                patch.object(trace, "control", return_value=vocab), patch.object(probe, "model_info", models.get), \
                patch.object(trace, "capture", return_value={"frames": 10}) as run, \
                patch.object(probe.subprocess, "run") as verify:
            probe.record(self.root, self.pop, duel, out)
            with self.assertRaises(FileExistsError):
                probe.record(self.root, self.pop, duel, out)
        self.assertEqual([x.args[0].name for x in run.call_args_list], ["42-" + k for k in probe.ARMS])
        self.assertEqual(verify.call_count, 4)
        for x, y in zip(run.call_args_list, verify.call_args_list, strict=True):
            self.assertEqual(x.kwargs, dict(engine=Path("frozen"), population=out / "population.json"))
            self.assertIn(f"population={out / 'population.json'}", y.args[0])
            self.assertIn(f"matchups={x.args[1]}", y.args[0])


if __name__ == "__main__":
    unittest.main()

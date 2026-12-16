"""纯合成帧和客户端替身，不加载权重或模型。"""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import trace_duel_rpc as trace


def request(role, op, turn=1, step=0, n=1, *, history=()):
    prefix = struct.pack("<5i", 1, 2, 1, 0, 1) + bytes(128) if role == "candidate" else b""
    dense = bytearray(512)
    struct.pack_into("<f", dense, 4, turn/10)
    struct.pack_into("<f", dense, 428, step/10)
    tok = struct.pack("<3i", 0, 0, 1) + bytes(212)
    ev = struct.pack("<i", len(history)) + bytes(8 * len(history))
    ev += b"".join(bytes([kind, 1, 0, 0, t]) for kind, t in history) + bytes(24 * len(history))
    moves = b"" if op == 2 else struct.pack("<i", 2) + bytes(68)
    head = struct.pack("<BBH", op | (128 if prefix else 0), 0, 0 if op == 1 else n)
    return head + (prefix + dense + tok + ev + moves)*n


def answer(req, value=0., logits=(1., 0.), public=False):
    if req[0] == 0:
        return b"\0" + json.dumps(dict(history_mode="public" if public else "none", use_deck_context=public)).encode()
    tag, _, n = struct.unpack_from("<BBH", req)
    row = struct.pack("<f", value)
    if tag & 127 != 2:
        row += struct.pack("<iff", 2, *logits)
    return b"\0" + (struct.pack("<i", n) if n else b"") + row*(n or 1)


def fixture(path):
    games, calls = [], []
    for role in trace.ROLES:
        calls.append([role, b'\0{"op":"vocab","slot":0}'])
    for seat in (1,2):
        roles = trace.ROLES if seat == 1 else trace.ROLES[::-1]
        times = [dict(Turn=t, Seat=s, Ms=1, LegalCount=2, LegalIndex=0) for s, t in [(2,0), (1,0), (1,1)]]
        games.append(dict(Seed=42, Seat=seat, FirstSeat=1, Winner=2, Primary="X", Opponent="Y",
                          Steps=int(seat==1), OpponentSteps=int(seat==2), DecisionTimes=times))
        for role in roles[::-1]:
            calls.append([role, request(role, 2, 0, n=8)])
        for op in (1,3,2):
            calls.append([roles[0], request(roles[0], op, step=1, history=[(13, 1)])])
    for call in calls:
        call.append(answer(call[1], public=call[0] == "candidate"))
    path.mkdir()
    (path / "plan.json").write_text(json.dumps(dict(First=42, Decks=["X", "Y"], Pairs=[[0, 1]])))
    return games, calls


def write(path, games, calls, cache=True):
    with gzip.open(path / "rpc.gz", "wb") as stream:
        for role, req, reply in calls:
            stream.write(bytes([trace.ROLES.index(role)]) + trace.packet(req) + trace.packet(reply))
    (path / "primary-0.jsonl").write_text("".join(json.dumps(g)+"\n" for g in games))
    (path / "trace.json").write_text(json.dumps(dict(identity={}, frames=len(calls), cache=cache, client={}, service={})))


class Trace(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.a, self.b = (Path(temp.name) / k for k in ("a","b"))
        write(self.a, *fixture(self.a))
        self.games, self.calls = fixture(self.b)

    def test_default_off(self):
        self.assertNotIn("trace_duel_rpc", Path(__file__).with_name("sample.sh").read_text())
        result = subprocess.run([sys.executable, "-B", trace.__file__], capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"usage:", result.stderr)

    def test_truncated_or_wrong_width(self):
        role, req, reply = self.calls[5]
        for bad in (reply[:-1], reply+b"x", b"\1"+reply[1:], reply[:1]+struct.pack("<i",3)+reply[5:],
                    reply[:9]+struct.pack("<i",1)+reply[13:], answer(req, float("nan"))):
            with self.assertRaises(ValueError):
                trace.Call(0, role, req, bad).decode()
        with self.assertRaises(ValueError):
            trace.Call(0, "baseline", req, reply).decode()
        with gzip.open(self.b / "rpc.gz", "wb") as stream:
            stream.write(b"\0" + trace.packet(req) + trace.packet(reply)[:-1])
        with self.assertRaisesRegex(ValueError, "截断"):
            list(trace.tape(self.b, 1))
        self.calls[0][2] = self.calls[1][2]
        write(self.b, self.games, self.calls)
        with self.assertRaisesRegex(ValueError, "词表回包"):
            list(trace.tape(self.b))

    def test_first_and_alignment(self):
        self.games[0]["DecisionTimes"][-1]["LegalIndex"] = 1
        self.calls[2][2] = answer(self.calls[2][1], value=1.)
        self.calls[4][2] = answer(self.calls[4][1], logits=(0., 1.))
        del self.calls[5]
        write(self.b, self.games, self.calls)
        summary = trace.compare(self.a, self.b)
        self.assertEqual(summary["unplaced"], 0)
        s = summary["seats"][1]
        self.assertEqual(s["first_values"]["index"], 0)
        self.assertEqual(s["first_values"]["masks"], [0,0])
        self.assertEqual(s["first_request_diff"]["index"], 2)
        self.assertEqual(s["at_action_request_diff"], s["first_request_diff"])
        self.assertEqual(s["first_top1"]["first_flip"], [0,0,1])
        self.assertEqual(s["action"]["index"], 2)
        self.assertEqual(s["changed_replies"], 2)
        self.assertNotIn("first_request_diff", summary["seats"][2])
        self.assertIsNone(summary["seats"][2]["action"])

    def test_cache_boundary_and_unknown_position(self):
        write(self.b, self.games, self.calls, False)
        with self.assertRaisesRegex(ValueError, "缓存"):
            trace.compare(self.a, self.b)
        self.calls[4][1] = request("candidate", 1, step=15)
        write(self.b, self.games, self.calls)
        summary = trace.compare(self.a, self.b)
        self.assertEqual(summary["unplaced"], 3)
        self.assertEqual(summary["cutoff"], {1: 1})
        self.assertNotIn("first_request_diff", summary["seats"][1])
        self.calls[4][1] = request("candidate", 1, step=1)
        write(self.b, self.games, self.calls)
        with self.assertRaisesRegex(ValueError, "错位"):
            trace.compare(self.a, self.b)

    def test_unchanged_and_different_plan(self):
        write(self.b, self.games, self.calls)
        for seat in trace.compare(self.a, self.b)["seats"].values():
            self.assertEqual(seat, dict(action=None, same_requests=5, changed_replies=0))
        (self.b / "plan.json").write_text(json.dumps(dict(First=42, Decks=["Y", "X"], Pairs=[[0, 1]])))
        with self.assertRaisesRegex(ValueError, "牌池"):
            trace.compare(self.a, self.b)

    def test_saturated_root_requires_complete_unfiltered_history(self):
        def step(role, history, turn=17):
            req = request(role, 1, turn=turn, step=15, history=history)
            return trace.Call(0, role, req, answer(req)).decode().step

        prior = [(1, 16)] * 69
        self.assertEqual(step("baseline", prior + [(1, 17)] * 15), 15)
        self.assertEqual(step("baseline", prior + [(5, 17)] * 16 + [(13, 17)]), 16)
        self.assertIsNone(step("baseline", prior + [(1, 17)] * 14))
        self.assertIsNone(step("candidate", [(1, 17)] * 15))
        self.assertIsNone(step("baseline", [(1, 17)] * 256))
        self.assertIsNone(step("baseline", [(1, 30)] * 15, 30))

    def test_later_clipped_root_cannot_hide_previous_search(self):
        g = self.games[1]
        g["OpponentSteps"] = 16
        g["DecisionTimes"][2:] = [dict(g["DecisionTimes"][2], Turn=17, LegalCount=10) for _ in range(16)]
        self.calls[9][1] = request("baseline", 1, turn=17, step=4, history=[(1, 17)] * 4)
        for path, action, step in [(self.a, 9, 11), (self.b, 5, 15)]:
            g["DecisionTimes"][8]["LegalIndex"] = action
            branch = request("baseline", 3, turn=17, step=action)
            end = request("baseline", 1, turn=17, step=step, history=[(1, 17)] * step)
            tail = [branch, end, request("baseline", 2, turn=17)]
            write(path, self.games, self.calls + [["baseline", r, answer(r)] for r in tail])
        result = trace.compare(self.a, self.b)
        self.assertEqual((result["unplaced"], result["cutoff"]), (0, {}))
        self.assertEqual([key for key, _ in trace.anchored(self.b, self.games)][-2:], [(2, 17), (2, 17)])
        seat = result["seats"][2]
        self.assertEqual(seat["action"]["frames"], [0, 0])
        self.assertEqual(seat["action"]["index"], 8)
        self.assertEqual(seat["previous_root"]["index"], 6)
        self.assertEqual(seat["previous_root"]["same_requests"], 3)
        self.assertEqual(seat["previous_root"]["changed_replies"], 0)
        self.assertEqual(seat["previous_root"]["first_request_diff"]["left"]["rpc"], 12)
        self.assertEqual(seat["first_request_diff"]["index"], 6)

    def test_unknown_later_public_root_preserves_earlier_comparison(self):
        g = self.games[0]
        g["Steps"] = 16
        g["DecisionTimes"].extend([g["DecisionTimes"][2]] * 15)
        self.calls[4][2] = answer(self.calls[4][1], value=1.)
        req = request("candidate", 1, step=15, history=[(1, 1)] * 15)
        self.calls.insert(7, ["candidate", req, answer(req)])
        write(self.b, self.games, self.calls)
        result = trace.compare(self.a, self.b)
        self.assertEqual(result["cutoff"], {1: 1})
        self.assertEqual(result["cutoff_index"], {1: 3})
        self.assertTrue(result["seats"][1]["action"]["unaligned"])
        self.assertEqual(result["seats"][1]["first_values"]["index"], 2)

    def test_repeated_shape(self):
        call = trace.Call(0, *self.calls[4]).decode()
        def rpc(q):
            req = q.payload[4:]
            return answer(req, value=1. if req[2] == 8 else 0.)
        probe = trace.shape(call, rpc)
        self.assertTrue(probe["same_bytes"])
        self.assertEqual(probe["solo_vs_repeated"]["values"], 1)
        with self.assertRaisesRegex(ValueError, "重放不稳定"):
            trace.shape(call, Mock(side_effect=[call.reply, answer(call.request, 1.)]))

    def test_record_and_replay_own_pair(self):
        root = self.b.parent
        engine = root / "Experiment"
        engine.write_text(f"#!{sys.executable} -B\n" + r"""
import json, os, socket, struct, sys
from pathlib import Path
args = dict(x.split("=", 1) for x in sys.argv[2:])
path = Path(args["out"])
print("AutoStone opponent hand age: masked")
links = [int(args[k].split(":")[-1].split("/")[0]) for k in ("model","opp_model")]
if path == Path(os.devnull):
    assert links == [11,12] or args["first"] == "41" and links == [12,11]
    sys.exit(0)
assert args["workers"] == "1" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
socks = [socket.create_connection(("127.0.0.1", p), timeout=3) for p in links]
streams = [s.makefile("rb") for s in socks]
for role, data, expected in json.loads(Path(__file__).with_name("case.json").read_text()):
    payload = bytes.fromhex(data)
    socks[role].sendall(struct.pack(">I", len(payload)) + payload)
    n, = struct.unpack(">I", streams[role].read(4))
    assert streams[role].read(n).hex() == expected
path.write_text(Path(__file__).with_name("games").read_text())
if os.environ["AUTOSTONE_BENCH_CLIENT_CACHE"] == "1":
    print("AutoStone bench client cache slot=0 batches=1 rows=3 cache_hits=1 batch_hits=1 server_rows=1")
print('{"games":2,"seconds":1}')
""")
        engine.chmod(0o700)
        (root / "case.json").write_text(json.dumps([[trace.ROLES.index(r), x.hex(), y.hex()] for r,x,y in self.calls]))
        (root / "games").write_text((self.a / "primary-0.jsonl").read_text())
        source = self.b
        m = trace.SEARCH | {"engine": str(engine), "policy_server":str(engine), "candidate":"A", "baseline":"B",
            "candidate_port":"100", "baseline_port":"101", "first":"42", "workers":"1", "shards":"2", "seeds":"2",
            "primary.model":"candidate", "primary.opp_model":"baseline", "mulligan_only":"0",
            "HEARTHPILOT_DECK_PREP":"1", "HEARTHPILOT_DECK_GRAPHS":"0", "AUTOSTONE_BENCH_CLIENT_CACHE":"1",
            "candidate_preparation":"flat_v1 public_counts", "baseline_preparation":"unsupported"}
        (source / "duel-run.tsv").write_text("".join(f"{k}\t{v}\n" for k,v in m.items()))
        (source / "duel.json").write_text("{}")
        self.games[1]["DecisionTimes"][-1]["LegalIndex"] = 1
        (source / "primary-0.jsonl").write_text("".join(json.dumps(g)+"\n" for g in self.games))
        (source / "warm").mkdir()
        for path, first in ((source,42),(source / "warm",41)):
            (path / "plan.json").write_text(json.dumps(dict(First=first, Decks=["X", "Y"], Pairs=[[0,1]]*2)))
        @contextmanager
        def server(_, path, env):
            public = path.name == "A"
            yield 0, 11 if public else 12, lambda query: answer(query.payload[4:], public=public)

        record, replay = root / "record", root / "replay"
        record.mkdir()
        replay.mkdir()
        with patch.object(trace, "ENGINE", engine), patch.object(trace, "SERVER", engine), patch.dict(trace.os.environ):
            with patch.dict(sys.modules, bench_policy_service=SimpleNamespace(server=server)), \
                    patch.object(trace, "control", return_value={"rows":10}):
                result = trace.record(source, record, True, [1,2])
                uncached = root / "uncached"
                uncached.mkdir()
                self.assertIsNone(trace.record(source, uncached, False, None)["client"])
            self.assertTrue(result["vs_source"][1]["same_summary"])
            self.assertEqual(result["vs_source"][2]["first"], 2)
            self.assertEqual({p.name for p in record.iterdir()},
                             {"plan.json", "primary-0.jsonl", "primary-0.log", "rpc.gz", "trace.json"})
            self.assertEqual(result["frames"], len(self.calls))
            self.assertEqual(len(result["shapes"]), 3)
            self.assertEqual(trace.replay(record, replay)["replay"], "ok")
            meta = json.loads((record / "trace.json").read_text())
            meta["client"]["server_rows"] += 1
            (record / "trace.json").write_text(json.dumps(meta))
            (root / "bad-cache").mkdir()
            with self.assertRaisesRegex(ValueError, "缓存"):
                trace.replay(record, root / "bad-cache")
            self.calls[4][1] = request("candidate", 1)
            write(record, self.games, self.calls)
            (record / "trace.json").write_text(json.dumps(meta))
            (root / "bad-request").mkdir()
            with self.assertRaisesRegex(ValueError, "回放请求错位"):
                trace.replay(record, root / "bad-request")


if __name__ == "__main__":
    unittest.main()

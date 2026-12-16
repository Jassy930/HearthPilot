"""只用合成帧和替身程序检查并发回放。"""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench_worker_split as bench


def frame(data):
    return len(data).to_bytes(4, "big") + data


VOCAB = frame(b'\0{"op":"vocab","slot":0}') + frame(b"\0{}")
ROOT = frame(b"\1\0\0\0") + frame(b"\0R")
BRANCH = frame(b"\3\0\2\0") + frame(b"\0B")
GAME = ROOT + BRANCH + BRANCH


def pack(path, data):
    with path.open("wb") as f:
        subprocess.run(["zstd", "-q", "-c", "--single-thread"], input=data, stdout=f, check=True)


class ReplayTest(unittest.TestCase):
    def test_vocab(self):
        control = b'\0{"op":"vocab"}'
        self.assertEqual(bench.recording(BytesIO(frame(control) + frame(b"\0{}") + GAME))[0], control)
        with self.assertRaisesRegex(ValueError, "词表"):
            bench.recording(BytesIO(VOCAB.replace(b":0", b":1") + GAME))

    def test_invalid_tape(self):
        for data in (b"", VOCAB, VOCAB + ROOT[:-1], VOCAB + ROOT + ROOT[:-1] + b"X",
                     VOCAB + frame(b"\x83\0\1\0"), VOCAB + ROOT + b"\1",
                     VOCAB + frame(b"\3\0\0\0") + frame(b"\0B")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                bench.recording(BytesIO(data))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / "plan.json"
        self.plan.write_text(json.dumps({"First": 10, "Pairs": [[0, 1]] * 4}))
        (self.root / "record.checked").write_text('{"games":8,"search_visits":128,"steps":8}')
        self.raw = b"".join(f"{seed}-{seat}\n".encode() for seed in range(10, 14) for seat in (1, 2))
        (self.root / "cpp").mkdir()
        engine = self.root / "cpp/Experiment"
        engine.write_text(f"#!{sys.executable}\n" + r"""
from contextlib import ExitStack
import socket, sys
assert sys.argv[1] == "autostone-rollout"
params = dict(arg.split("=", 1) for arg in sys.argv[2:])
first, n = int(params["first"]), int(params["seeds"])
assert int(params["workers"]) == 2 * n
address = ("127.0.0.1", int(params["model"].split(":")[-1][:-2]))
with ExitStack() as stack, open(params["out"], "wb") as out:
    clients = []
    def ask(req, answer):
        for s, f in clients:
            s.sendall(len(req).to_bytes(4, "big") + req)
        for s, f in clients:
            assert f.read(4 + len(answer)) == len(answer).to_bytes(4, "big") + answer
    for i in range(2*n):
        s = stack.enter_context(socket.create_connection(address, 3))
        clients.append((s, stack.enter_context(s.makefile("rb"))))
        if not i:
            ask(b'\0{"op":"vocab","slot":0}', b"\0{}")
    ask(b"\1\0\0\0", b"\0R")
    ask(b"\3\0\2\0", b"\0B")
    ask(b"\3\0\2\0", b"\0B")
    for seed in reversed(range(first, first+n)):
        for seat in (2, 1):
            out.write(f"{seed}-{seat}\n".encode())
print("AutoStone opponent hand age: masked")
print(f"AutoStone bench client cache slot=0 batches={4*n} rows={10*n} cache_hits={n} batch_hits={n} server_rows={8*n}")
""")
        engine.chmod(0o755)
        checker = self.root / "check_matchups_zstd"
        checker.write_text("""#!/bin/sh
if [ "$1" = --pack ]; then exec zstd -q -c --single-thread; fi
[ "$2" = --training ] || exit 2
echo '{"games":8,"search_visits":128,"steps":8}'
""")
        checker.chmod(0o755)

    def replay(self, n, data, raw):
        pack(self.root / "record.jsonl.zst", raw)
        with patch.object(bench, "process_cpu", return_value=0.0):
            return bench.run(self.root, self.plan, bench.recording(BytesIO(data)), self.root / f"out-{n}", n)

    def compare(self, *options):
        pack(self.root / "requests.zst", VOCAB + GAME * 8)
        pack(self.root / "games.zst", self.raw)
        (self.root / "rpc.zst").symlink_to("requests.zst")
        (self.root / "record.jsonl.zst").symlink_to("games.zst")
        args = ["bench", str(self.root), str(self.root), str(self.root / "out"), *options]
        with (patch.object(bench, "process_cpu", return_value=0.0), patch.object(sys, "argv", args),
              redirect_stdout(StringIO()) as out):
            bench.main()
        first, second, ok = out.getvalue().splitlines()
        self.assertEqual(ok, "REPLAY_OK")
        return json.loads(first), json.loads(second)

    def test_split(self):
        for n, result in zip((2, 1), self.compare("--reverse")):
            self.assertNotIn("paced", result)
            self.assertEqual((result["workers"] * n, result["connections"]), (8, 8))
            if n == 1:
                self.assertEqual(result["peak_connections"], 8)
                self.assertGreater(result["eight_seconds"], 0)
            self.assertEqual((result["requests"], result["rows"], result["cache"]["server_rows"]), (24, 40, 32))
            self.assertEqual((result["branch_requests"], result["consecutive"]), (16, 8))

    def test_pace_replies(self):
        # 替身在收齐整轮八个应答前不会发下轮，三个名额须能自行过期。
        paced, normal = self.compare("--pace-replies", "--reverse")
        for arm in (paced, normal):
            self.assertEqual((arm["processes"], arm["workers"], arm["requests"]), (1, 8, 24))
            self.assertEqual((arm["branch_requests"], arm["consecutive"]), (16, 8))
            self.assertEqual(sum(arm["recent_peers"].values()), 24)
            self.assertAlmostEqual(arm["after_vocab_visits_per_s"] * arm["after_vocab"], 128)
            self.assertAlmostEqual(arm["engine_cpu_us_per_visit"] * 128, (arm["user"] + arm["system"]) * 1e6)
            self.assertEqual(arm["after_vocab_cpu_us_per_visit"], arm["engine_cpu_us_per_visit"])
        self.assertTrue(paced["paced"])
        self.assertGreater(paced["held_replies"], 0)
        self.assertGreater(paced["head_wait_seconds"], 0)
        self.assertLess(max(map(int, paced["recent_peers"])), 3)
        self.assertFalse(normal["paced"])
        self.assertEqual((normal["held_replies"], normal["head_wait_seconds"]), (0, 0))

    def test_recent_expiry(self):
        last = {"old": (ROOT, 0), "current": (BRANCH, .005)}
        self.assertEqual(bench.recent_replies(last, .008), [.005 + .008])
        self.assertEqual(bench.recent_replies(last, .005 + .008), [])

    def test_exit_before_vocab(self):
        (self.root / "cpp/Experiment").write_text("#!/bin/sh\necho 'missing library' >&2\nexit 127\n")
        with self.assertRaisesRegex(RuntimeError, r"词表连接前退出.*127.*rollout-0\.log"):
            self.replay(1, VOCAB + GAME * 8, self.raw)
        self.assertEqual((self.root / "out-1/rollout-0.log").read_text(), "missing library\n")

    def test_branch_order(self):
        with self.assertRaisesRegex(ValueError, "分支前序"):
            self.replay(1, VOCAB + ROOT * 8 + BRANCH * 16, self.raw)

    def test_wrong_count(self):
        with self.assertRaisesRegex(ValueError, "多余请求"):
            self.replay(2, VOCAB + GAME * 7, self.raw)
        with self.assertRaisesRegex(ValueError, "未用完"):
            self.replay(1, VOCAB + GAME * 9, self.raw)

    def test_wrong_game(self):
        with self.assertRaisesRegex(ValueError, "轨迹不一致"):
            self.replay(2, VOCAB + GAME * 8, self.raw[:-1])

    def test_wrong_cache(self):
        engine = self.root / "cpp/Experiment"
        engine.write_text(engine.read_text().replace("cache_hits={n}", "cache_hits=0"))
        with self.assertRaisesRegex(ValueError, "分片缓存"):
            self.replay(1, VOCAB + GAME * 8, self.raw)


if __name__ == "__main__":
    unittest.main()

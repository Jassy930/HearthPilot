"""用替身核对 sample.sh 的两轮实参与启动记录，不加载模型或启动推理。"""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class Sample(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        build = self.root / "native/build"
        build.mkdir(parents=True)
        shutil.copyfile(Path(__file__).with_name("sample.sh"), build.parent / "sample.sh")

        def stub(name, body):
            path = self.root / name
            path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
            path.chmod(0o755)

        stub("native/build/matchups", "echo '{}'")
        stub("native/build/check_matchups", "echo '{\"checked\":true}'")
        stub("native/build/check_matchups_zstd", r"""
if [[ $1 == --pack ]]; then exec cat; fi
[[ $2 == --training ]]
echo '{"checked":true}'
""")
        stub("server", r"""
if [[ -e launched ]]; then
    port=31202
    prep='No supported deck preparation, using original methods'
else
    port=1
    prep='Deck preparation flat_v1 recent'
fi
printf '%s\0' "$0" "$1" >> launched
if [[ $HEARTHPILOT_DECK_PREP == 1 && -z ${OLD_SERVER-} ]]; then echo "$prep" >&2; fi
echo "READY $port"
exec sleep 10
""")
        stub("Experiment", r"""
for arg; do
    case $arg in
        out=*) out=${arg#out=} ;;
        duel_turn_ms=*) echo "AutoStone scheduled turn budget: ${arg#*=} ms" ;;
        mulligan_only=*) echo "AutoStone mulligan only: ${arg#*=}" ;;
    esac
done
echo 'AutoStone opponent hand age: masked'
echo "$0"
printf '%s\0' "$@" > "$out"
""")
        (build / "cpp").symlink_to(self.root)
        (build / "policy_server").symlink_to(self.root / "server")
        # 若记录逻辑尝试读权重，打开无写端的管道就会超时。
        self.candidate = self.root / '候选 ="A"\t.pt'
        os.mkfifo(self.candidate)
        os.mkfifo(self.root / "base.pt")
        (self.root / "alias.pt").symlink_to(self.candidate)
        self.run_dir = self.root / "out"

    def sample(self, *args, prep="0", old=""):
        env = dict(os.environ, HEARTHPILOT_DECK_PREP=prep, HEARTHPILOT_DECK_GRAPHS="0", OLD_SERVER=old)
        subprocess.run(["bash", "native/sample.sh", *args, "out", "100", "012", "2", "8", "3"],
                       cwd=self.root, env=env, capture_output=True, check=True, timeout=5)

    def manifest(self):
        with (self.run_dir / "duel-run.tsv").open(newline="") as f:
            fields = list(csv.reader(f, dialect="excel-tab", strict=True))
        self.assertEqual(len(fields), len(dict(fields)))
        return dict(fields)

    def test_duel(self):
        self.sample("--duel", "alias.pt", "base.pt", prep="1")
        m = self.manifest()
        self.assertEqual([m["candidate"], m["baseline"]], [str(self.candidate), str(self.root / "base.pt")])
        self.assertEqual([m["engine"], m["policy_server"]], [str(self.root / "Experiment"), str(self.root / "server")])
        self.assertEqual((self.root / "launched").read_bytes().decode().split("\0"),
                         [m["policy_server"], m["candidate"], m["policy_server"], m["baseline"], ""])
        self.assertEqual([m["candidate_port"], m["baseline_port"]], ["1", "31202"])
        self.assertEqual([m["candidate_preparation"], m["baseline_preparation"]], ["flat_v1 recent", "unsupported"])
        self.assertEqual([m["first"], m["seeds"], m["shards"], m["workers"]], ["12", "2", "2", "3"])
        self.assertEqual([m["HEARTHPILOT_DECK_PREP"], m["HEARTHPILOT_DECK_GRAPHS"], m["mulligan_only"]], ["1", "0", "0"])
        self.assertEqual(m["AUTOSTONE_BENCH_CLIENT_CACHE"], "1")
        keys = ("search_mode", "rollout_k", "lethal_k", "lethal_ms", "mull_draws", "plan_reuse")
        self.assertEqual([m[key] for key in keys], ["gumbel", "16", "64", "0", "4", "1"])
        self.assertNotIn("duel_turn_ms", m)
        self.assertFalse((self.run_dir / "warm/duel-run.tsv").exists())
        self.assertEqual((self.run_dir / "duel.json").read_text(), '{"checked":true}\n')
        for prefix, roles in (("primary", ("candidate", "baseline")), ("opponent", ("baseline", "candidate"))):
            for i in range(2):
                self.assertIn(m["engine"], (self.run_dir / f"{prefix}-{i}.log").read_text().splitlines())
                args = (self.run_dir / f"{prefix}-{i}.jsonl").read_bytes().decode().split("\0")
                self.assertEqual(args[0], "autostone-duel")
                actual = dict(arg.split("=", 1) for arg in args[1:-1])
                for key, role in zip(("model", "opp_model"), roles):
                    self.assertEqual(m[f"{prefix}.{key}"], role)
                    self.assertEqual(actual[key], f"gpu:127.0.0.1:{m[role + '_port']}/0")
                for key in (*keys, "workers"):
                    self.assertEqual(m[key], actual[key])

    def test_missing_model(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.sample("--duel", "alias.pt", "missing.pt")
        self.assertFalse((self.root / "launched").exists())
        self.assertFalse((self.run_dir / "duel-run.tsv").exists())

    def test_scheduled(self):
        self.sample("--turn-budget-ms", "500", "--duel", "alias.pt", "base.pt")
        m = self.manifest()
        self.assertEqual([m["duel_turn_ms"], m["candidate_preparation"], m["baseline_preparation"]], ["500", "off", "off"])

    def test_mulligan_only(self):
        self.sample("--mulligan-only", "--duel", "base.pt", "base.pt", prep="1", old="1")
        m = self.manifest()
        self.assertEqual(m["candidate"], m["baseline"])
        self.assertEqual([m["mulligan_only"], m["candidate_preparation"]], ["1", "unconfirmed"])

    def check_rollout(self, suffix):
        self.assertFalse((self.run_dir / "duel-run.tsv").exists())
        self.assertEqual((self.run_dir / "checked.json").read_text(), '{"checked":true}\n')
        args = (self.run_dir / f"rollout-0.jsonl{suffix}").read_bytes().decode().split("\0")
        self.assertEqual(args[:3], ["autostone-rollout", "model=gpu:127.0.0.1:1/0", "opp_model=self"])
        for flag in ("group_k=1", "plan_reuse=0", "include_privileged=1"):
            self.assertIn(flag, args)

    def test_rollout(self):
        self.sample("alias.pt")
        self.check_rollout("")

    def test_rollout_zstd(self):
        self.sample("--zstd", "alias.pt", prep="1", old="1")
        self.check_rollout(".zst")


if __name__ == "__main__":
    unittest.main()

"""编译 C++20 配对器，检查真实快照和已知分布。"""
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


HERE = Path(__file__).parent
POOL = HERE / "hsguru-37.2.2-20261214.tsv"


class Matchups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.binary = Path(tmp.name) / "matchups"
        subprocess.run(["c++", "-std=c++20", "-O2", HERE / "matchups.cpp", "-o", cls.binary], check=True)

    def sample(self, top, first, seeds, pool=POOL):
        return json.loads(subprocess.check_output([self.binary, pool, str(top), str(first), str(seeds)]))

    def test_shards(self):
        full = self.sample(100, 7000000, 32)
        self.assertEqual(len(full["Decks"]), 100)
        self.assertEqual(full["Pairs"][:2], [[24, 29], [52, 1]])
        self.assertEqual(full["Pairs"][15], [63, 63])
        self.assertEqual(full["Pairs"][7:], self.sample(100, 7000007, 25)["Pairs"])
        small = self.sample(10, 0, 128)
        self.assertEqual(len(small["Decks"]), 10)
        self.assertEqual(set(sum(small["Pairs"], [])), set(range(10)))

    def test_distribution(self):
        # A 流派两套，B 流派一套。第三套在热度、流派两种模式下分别占 10%、50%。
        pool = self.binary.with_suffix(".tsv")
        pool.write_text("id\tarchetype\tgames\tcode\n1\tA\t80\ta\n2\tA\t10\tb\n3\tB\t10\tc\n")
        pairs = self.sample(3, 0, 50000, pool)["Pairs"]
        for subset in (pairs, pairs[::10]):
            for side in zip(*subset):
                counts = Counter(side)
                for i, p in enumerate((.525, .175, .3)):
                    self.assertAlmostEqual(counts[i] / len(side), p, delta=.025)
            self.assertAlmostEqual(subset.count([2, 2]) / len(subset), .13, delta=.02)

    def test_reject(self):
        for args in (("101", "0", "1"), ("10", "2147483647", "2"), ("10", "0", "0")):
            result = subprocess.run([self.binary, POOL, *args], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)


if __name__ == "__main__":
    unittest.main()

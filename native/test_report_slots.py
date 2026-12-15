import os
from pathlib import Path
import subprocess
import unittest

from report_slots import parse, symbols

build = Path(__file__).resolve().parent / "build"


class SlotTests(unittest.TestCase):
    log = ("unrelated\nHP_SLOT a1 2 64 4 128\nHP_SLOT b2 2 64 0 0\n"
           "HP_SLOT_TOTAL 101 4 1 1 0 1 2 4 128\n")

    def test_mixed(self):
        a, b, stats = parse(self.log.splitlines())
        self.assertEqual(a[0xb2], 64)
        self.assertEqual(b[0xa1], 128)
        self.assertEqual(stats["kept"], 1)
        self.assertEqual(stats["mixed"], 2)
        self.assertEqual(symbols([
            "000000a1 B il2cxx::t__type_of<il2cxx::t_System_2eInt32_5b_5d>::v__instance",
            "b2 D il2cxx::t__type_of<il2cxx::t_EntityData>::v__instance",
        ], a.keys()), {0xa1: "System.Int32[]", 0xb2: "EntityData"})

    @unittest.skipUnless((build / "test_slot_probe").is_file() and (build / "slot_probe.so").is_file(),
                         "需先编译 Linux 原生夹具")
    def test_native(self):
        run = subprocess.run([build / "test_slot_probe"], check=True, capture_output=True, text=True,
                             env={**os.environ, "LD_PRELOAD": str(build / "slot_probe.so")})
        lines = run.stderr.splitlines()
        expected, = (row.split() for row in lines if row.startswith("EXPECT "))
        slots, mixed, size = map(int, expected[1:])
        actual, first, stats = parse(lines)
        self.assertEqual(stats, dict(calls=96, sampled=5, kept=2, crossed=1, tail=1, overflow=0,
                                     foreign=1, mixed=mixed, slots=slots))
        self.assertEqual(actual.total(), size)
        self.assertEqual(sorted(first.values()), [0, size])
        self.assertEqual(len(actual), 2)

    def test_reject(self):
        for log in ("", self.log.replace("HP_SLOT a1 2 64 4 128", ""), self.log.split("HP_SLOT_TOTAL")[0],
                    self.log.replace("64 4 128", "64 5 128"), self.log.replace("4 128", "3 128"),
                    self.log.replace("2 64 0 0", "2 32 0 0"), self.log.replace("4 1 1 0 1", "4 2 1 0 1")):
            with self.assertRaises(ValueError):
                parse(log.splitlines())
        with self.assertRaises(ValueError):
            symbols([], {0xb2})


if __name__ == "__main__":
    unittest.main()

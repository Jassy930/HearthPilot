import base64
from collections import Counter
import csv
from pathlib import Path
import re
import unittest

from deck_pool import _catalog, decode_deck


ROOT = Path(__file__).resolve().parents[1]


def encode(*numbers):
    data = bytearray()
    for n in numbers:
        while n >= 128:
            data.append(128 | (n & 127))
            n >>= 7
        data.append(n)
    return base64.b64encode(data).decode()


class DeckPoolTests(unittest.TestCase):
    def test_pool(self):
        with (ROOT / "native/hsguru-37.2.2-20261214.tsv").open() as f:
            pool = {r["id"]: decode_deck(r["code"]) for r in csv.DictReader(f, delimiter="\t")}
        self.assertEqual(len({d.hero_class for d in pool.values()}), 11)
        self.assertEqual(Counter(d.main.total() for d in pool.values()), {20: 3, 30: 91, 40: 6})
        self.assertEqual(len(set().union(*(d.main for d in pool.values()))), 336)
        self.assertEqual(pool["40753372"].sideboards, {("JAIL_397", "JAIL_328"): 1})
        self.assertEqual(pool["43785375"].companions.total(), 9)

    def test_companions_match_engine(self):
        text = (ROOT / "fasterstone/engine/SabberStoneCore/src/Actions/FabledRules.cs").read_text()
        bundles = {child: owner for owner, entries in
                   re.findall(r'\["(\w+)"\] = Array.AsReadOnly\(new\[\] \{ (.*?) \}', text)
                   for child in re.findall(r'"(\w+)"', entries)}
        self.assertEqual(len(bundles), 29)
        self.assertEqual(_catalog()[2], bundles)
        a = decode_deck(encode(0, 1, 2, 1, 671, 1, 119918, 0, 0))
        b = decode_deck(encode(0, 1, 2, 1, 671, 3, 119919, 119920, 119918, 0, 0, 0))
        self.assertEqual(a, b)
        self.assertEqual(a.main.total(), 3)
        self.assertEqual(a.companions["TIME_009", "TIME_009t2"], 1)

    def test_multiple_copies_and_sideboard_order(self):
        deck = decode_deck(encode(0, 1, 1, 1, 64739, 0, 1, 9, 1, 8, 3, 1, 0, 0, 1, 4, 9, 8))
        self.assertEqual(deck.hero_class, "WARRIOR")
        self.assertEqual(deck.main, {"CS1_113": 3, "EX1_350": 2})
        self.assertEqual(deck.sideboards, {("CS1_113", "EX1_350"): 4})

    def test_reject_invalid(self):
        for suffix in ((9, 0), (9999999, 0, 0), (9, 0, 0, 1, 1, 9, 8, 0, 0), (9, 0, 0, 0, 1)):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                decode_deck(encode(0, 1, 2, 1, 7, 1, *suffix))

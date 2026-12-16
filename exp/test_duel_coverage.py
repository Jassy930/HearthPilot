"""合成的排表、卡表和导出元数据。没有实战记录、模型或轨迹。"""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from deck_pool import Deck
import duel_coverage as audit
from test_duel_external import deck, plan


class CoverageTest(unittest.TestCase):
    def test_deck_roles_and_non_discriminating_prior(self):
        a, b = deck("aab"), deck("ac")
        a.sideboards["JAIL_397", "s"] = 1
        other = Deck(2, "MAGE", Counter("abbcsx"), Counter({("a", "b"): 1}),
                     Counter({("JAIL_397", "s"): 1, ("JAIL_831", "y"): 3}))
        report = audit.coverage([a, b], [other], [a, b])
        self.assertEqual(report["slots"], dict(main=6, new_any_role=1, decks_with_new=1,
                                               opening_extra=10, opening_extra_new=0))
        self.assertEqual(report["new_ids"], dict(main_vs_main=2, side_vs_side=1, union_vs_union=2))
        self.assertEqual(report["companions"]["new_links"], 1)
        self.assertEqual(report["sideboards"]["new_links"], 1)
        self.assertEqual(report["main_pairs"], dict(seen=2, both_seen_separately=1, includes_new_main=7))
        self.assertEqual(report["same_class_public"], Counter(multi_decks=1, absent=2, variable=4))
        self.assertEqual(report["train_same_class_public"], Counter(multi_decks=2, variable=5))
        b.main["a"] = 2
        self.assertEqual(audit.coverage([a, b], [other], [a, b])["same_class_public"]["constant_positive"], 1)
        other.hero_class = "ROGUE"
        self.assertEqual(audit.coverage([a, b], [other], [a])["same_class_public"],
                         Counter(no_decks=1, no_candidate=6))

    def test_validation_only_card_is_in_prior_but_not_training_and_rows_matter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            population = {"A": "AAAAAB", "B": "CCCCCC", "C": "DDDDDD"}
            external = {"unclassified #1": "AABBCCDD", "unclassified #2": "AAAAACCC"}
            train = plan(root / "train", 10, population)
            train.write_text(json.dumps(dict(json.loads(train.read_text()), Pairs=[[2, 2], [0, 1]])))
            frozen = plan(root / "frozen", 100, external)
            facts = root / "fasterstone/facts/violet-hold-2026-09.json"
            facts.parent.mkdir(parents=True)
            cards = [dict(id=c, text="[x]Test", tags=[[1720, int(c == "D")]]) for c in "ABCD"]
            facts.write_text(json.dumps(dict(cards=cards, overlay=dict(cards=[]))))
            for name, order in (("left", "ABCD"), ("right", "BACD"), ("baseline", "ABC")):
                with ZipFile(root / name, "w") as z:
                    z.writestr("policy/extra/vocab.json", json.dumps(dict(vocab=dict(zip(order, range(1, 5))))))
                    z.writestr("policy/extra/preprocess", f"3 none_v2 {len(order)} 12 0 0")
            left, right = root / "one", root / "two"
            for folder, name in ((left, "left"), (right, "right")):
                plan(folder, 100, external)
                (folder / "population.json").write_text(json.dumps(population))
                (folder / "duel-run.tsv").write_text(f"candidate\t{root / name}\nbaseline\t{root / 'baseline'}\n")
            with (patch("deck_pool.decode_deck", deck), patch("duel_report.duel_conditions"),
                  patch.object(audit, "__file__", str(root / "exp/duel_coverage.py"))):
                result = audit.analyze(left, right, [train], frozen)
            self.assertEqual((result["training_seeds"], result["train"]["decks"], result["public_decks"]), (1, 2, 3))
            self.assertEqual(result["slots"]["new_any_role"], 2)
            self.assertEqual(result["same_class_public"]["variable"], 16)
            self.assertEqual(result["seed_pairs_by_high_decks"], {1: 1})
            self.assertEqual(result["printed"]["new"]["tradeable"], 1)
            self.assertFalse(result["identical_vocab"])
            self.assertEqual(result["vocab"]["candidate"]["mode"], "none_v2")
            self.assertIsNone(result["vocab"]["baseline"]["card_init"])
            self.assertEqual(result["vocab"]["baseline"]["external_oov"], 1)
            self.assertEqual(result["vocab"]["candidate"]["external_oov"], 0)
            self.assertNotIn("unclassified", json.dumps(result))


if __name__ == "__main__":
    unittest.main()

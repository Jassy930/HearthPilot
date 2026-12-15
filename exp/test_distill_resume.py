import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from export_native_policy import export
from test_train_distill import VOCAB, game
import train_autostone as auto
import train_distill as distill


def tiny(size, seed, multideck=False):
    torch.manual_seed(seed)
    config = auto.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                             state_layers=1, policy_hidden=16, value_hidden=16, history_mode="none",
                             mask_eot_dead_features=True, eot_mask_version=3, use_deck_context=multideck,
                             use_omniscient_critic=False)
    model = auto.AutoStoneNet(size, config)
    model.sem_emb[1:].normal_()
    return model


class ResumeTests(unittest.TestCase):
    def test_split_cache_resume_and_model_identity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            collector, index, held = root / "collector.pt", root / "index.pt", root / "held.json"
            auto.save_checkpoint(collector, tiny(5, 7), VOCAB)
            held.write_text("[2,20]")
            games = []
            for seed in (1, 2, 3, 10, 20):
                for seat in (1, 2):
                    g = dict(game(), Seed=seed, Seat=seat)
                    g["Steps"][0]["State"]["Dense128"][0] = seed
                    games.append(g)
            path = root / "rollout-0.jsonl"
            path.write_text("".join(json.dumps(g) + "\n" for g in games))

            def fit(name, student, *extra):
                argv = ["train_distill.py", "--collector", str(collector), "--offline-dirs", str(root),
                        "--data-index", str(index), "--holdout-seeds", str(held), "--out", str(root / name),
                        "--student", student, "--epochs", "2", "--batch-games", "3", "--save-every", "1", *extra]
                decks = {"mine": ((1, 1, 0, 1),), "other": ((2, 2, 0, 1),)}
                with (patch.object(sys, "argv", argv), patch.object(distill, "random_model", tiny),
                      patch("multideck.load_decks", return_value=decks)):
                    distill.main()

            fit("base", "base")
            self.assertTrue(index.is_file())
            with patch.object(auto, "set_dense_stats", side_effect=AssertionError("unexpected rescan")):
                fit("full", "multideck")
                fit("part", "multideck", "--max-updates", "1")
                self.assertFalse((root / "part/final.pt").exists())
                with self.assertRaisesRegex(ValueError, "Resume requires"):
                    fit("part", "base", "--resume")
                fit("part", "multideck", "--resume")
            expected, _ = auto.load_checkpoint(root / "full/final.pt", "cpu")
            resumed, _ = auto.load_checkpoint(root / "part/final.pt", "cpu")
            self.assertEqual(resumed.dense_mean[0].item(), 2.)
            torch.testing.assert_close(resumed.state_dict(), expected.state_dict(), atol=0, rtol=0)
            for name in ("base", "part", "full"):
                rows = list(map(json.loads, (root / name / "metrics.jsonl").read_text().splitlines()))
                self.assertEqual([r["step"] for r in rows], list(range(5)))
                self.assertEqual([rows[-1][k] for k in ("train_games", "val_games", "holdout_games")], [4, 2, 4])
                self.assertIn("holdout_policy_kl", rows[-1])
                self.assertIn("probe_policy_kl", rows[1])
            with self.assertRaisesRegex(ValueError, "requested student"):
                export(root / "part/final.pt", path, root / "wrong", device="cpu", expect_student="base")
            held.write_text("[20]")
            with self.assertRaisesRegex(ValueError, "fresh data index"):
                fit("changed", "base")

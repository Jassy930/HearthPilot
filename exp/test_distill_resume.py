import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from export_native_policy import export
import random_selfplay
from test_train_distill import VOCAB, game
import train_autostone as auto
import train_distill as distill


def tiny(size, seed, multideck=False, **variants):
    torch.manual_seed(seed)
    config = auto.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                             state_layers=1, policy_hidden=16, value_hidden=16, history_mode="none",
                             mask_eot_dead_features=True, eot_mask_version=3, use_deck_context=multideck,
                             use_omniscient_critic=False, **variants)
    model = auto.AutoStoneNet(size, config)
    model.sem_emb[1:].normal_()
    return model


class ResumeTests(unittest.TestCase):
    def test_public_v4_cold_start_does_not_load_a_teacher_or_text_vectors(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root / "plan.json"
            plan.write_text("{}")
            out = root / "first"
            argv = ["random_selfplay.py", "--plan", str(plan), "--out", str(out), "--v4-s",
                    "--multideck-example", "own-round.jsonl", "--native-server", "policy_server"]
            with (patch.object(sys, "argv", argv), patch.object(random_selfplay, "public_vocab", return_value=VOCAB),
                  patch.object(random_selfplay, "random_model", tiny),
                  patch("torch.load", side_effect=AssertionError("unexpected checkpoint")),
                  patch("build_v82_embeddings.urlopen", side_effect=AssertionError("unexpected text embeddings")),
                  patch("export_native_policy.export") as trace, patch("subprocess.Popen") as launcher,
                  patch("autostone_gpu_server.control_rpc", return_value=dict(vocab=VOCAB, use_deck_context=True))):
                launcher.return_value.__enter__.return_value.stdout.readline.return_value = "READY 1002"
                with self.assertRaisesRegex(ValueError, "configuration"):
                    random_selfplay.main()
            trace.assert_called_once_with(out / "collector.pt", Path("own-round.jsonl"), out, expect_student="multideck")
            model, vocab = auto.load_checkpoint(out / "collector.pt", "cpu")
            self.assertEqual(vocab, VOCAB)
            self.assertTrue(model.config.mask_hand_age)
            self.assertEqual(model.config.variants(), dict(token_init="both", action_head="flat", public_history="public_counts"))
            original = tiny(5, 42, True, action_head="flat", public_history="public_counts")
            state = original.state_dict()
            state["zone_attr_proj.weight"] *= 4
            state["slot_emb.weight"] *= .25
            torch.testing.assert_close(model.state_dict(), state, atol=0, rtol=0)
            with patch.object(sys, "argv", argv + ["--init", "teacher.pt"]), self.assertRaises(SystemExit):
                random_selfplay.main()

    def test_multideck_self_update_starts_at_the_exact_collector(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            collector = root / "collector.pt"
            start = tiny(5, 31, True)
            start.dense_mean.fill_(0.75)
            auto.save_checkpoint(collector, start, VOCAB)
            (root / "rollout-0.jsonl").write_text("".join(
                json.dumps(dict(game(), Seed=seed)) + "\n" for seed in (1, 10)))
            out = root / "update"
            argv = ["train_distill.py", "--student", "multideck", "--from-collector", "--collector", str(collector),
                    "--offline-dirs", str(root), "--out", str(out)]
            original = distill.update

            def step(model, prior, *args):
                self.assertIsNot(model, prior)
                for net in (model, prior):
                    torch.testing.assert_close(net.state_dict(), start.state_dict(), atol=0, rtol=0)
                result = original(model, prior, *args)
                torch.testing.assert_close(prior.state_dict(), start.state_dict(), atol=0, rtol=0)
                return result

            with (patch.object(sys, "argv", argv), patch.object(distill, "update", side_effect=step),
                  patch("multideck.load_decks", return_value={"mine": ((1, 1, 0, 1),)}),
                  patch.object(distill, "random_model", side_effect=AssertionError("student reset"))):
                distill.main()
            wrong = root / "other-round.pt"
            auto.save_checkpoint(wrong, tiny(5, 99, True), VOCAB)
            with (patch.object(sys, "argv", argv + ["--collector", str(wrong)]),
                  self.assertRaisesRegex(ValueError, "saved with this round")):
                distill.main()
            # V3 自博弈输出只有 random.pt，不能拿另一个 C 的权重还原其搜索先验。
            v3 = root / "v3"
            v3.mkdir()
            auto.save_checkpoint(v3 / "random.pt", tiny(5, 33), VOCAB)
            with (patch.object(sys, "argv", argv + ["--offline-dirs", str(v3)]),
                  self.assertRaisesRegex(ValueError, "saved with this round")):
                distill.main()
            updated, _ = auto.load_checkpoint(out / "final.pt", "cpu")
            self.assertFalse(torch.equal(updated.pol_head2.weight, start.pol_head2.weight))
            self.assertTrue(torch.equal(updated.dense_mean, start.dense_mean))

            # 下一轮只能向声明支持牌表上下文的服务提交这份策略。
            next_out = root / "round2"
            plan = root / "plan.json"
            plan.write_text("{}")
            example = root / "rollout-0.jsonl"
            argv = ["random_selfplay.py", "--plan", str(plan), "--out", str(next_out), "--full-search",
                    "--multideck-example", str(example), "--native-server", "policy_server",
                    "--init", str(out / "final.pt")]
            with (patch.object(sys, "argv", argv), patch.object(random_selfplay, "public_vocab", return_value=VOCAB),
                  patch.object(auto, "gpu_server", side_effect=AssertionError("legacy server")),
                  patch("export_native_policy.export") as trace, patch("subprocess.Popen") as launcher,
                  patch("autostone_gpu_server.control_rpc", return_value=dict(vocab=VOCAB))):
                launcher.return_value.__enter__.return_value.stdout.readline.return_value = "READY 1002"
                with self.assertRaisesRegex(ValueError, "deck context"):
                    random_selfplay.main()
            trace.assert_called_once_with(next_out / "collector.pt", example, next_out, expect_student="multideck")
            loaded, _ = auto.load_checkpoint(next_out / "collector.pt", "cpu")
            torch.testing.assert_close(loaded.state_dict(), updated.state_dict(), atol=0, rtol=0)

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
                fit("part", "multideck", "--workers", "2", "--max-updates", "1")
                self.assertFalse((root / "part/final.pt").exists())
                with self.assertRaisesRegex(ValueError, "Resume requires"):
                    fit("part", "base", "--resume")
                with self.assertRaisesRegex(ValueError, "Resume requires"):
                    fit("part", "multideck", "--resume", "--search-change-weight", "3")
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

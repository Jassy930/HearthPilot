from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import autostone_fast_inference as fast
from deck_pool import Deck
from distill_data import prepare_data
from export_native_policy import export
from multideck import deck_tokens
import random_selfplay
import train_autostone as auto
from train_distill import random_model, update


VOCAB = {card: i for i, card in enumerate(("a", "b", "c", "s"), 1)}


def game():
    state = dict(Turn=1, Dense128=[1], OwnDeck=[dict(Id="a", Count=1), dict(Id="b", Count=2)],
                 OppPlayed=[], Tokens=[dict(CardId="b", Zone=3, Slot=0, Attrs=[0], CompIds=["a"], CompRoles=[1])])
    actions = [dict(ActionType=kind, SourceTokenIdx=src, TargetTokenIdx=-1, Position=-1, ChooseOne=-1,
                    **dict.fromkeys(auto.ACTION_FLAGS, 0)) for kind, src in ((0, 1), (5, -1))]
    step = dict(Seat=1, Turn=1, State=state, Actions=actions, EventCursor=2, ChosenIdx=1,
                SearchQ=[0., 1.], SearchVisits=[2, 1], RootValueLogit=0.,
                OppHandIds=["s"], OppDeckCounts=[dict(Id="c", Count=1)])
    events = [dict(EventType=kind, IsOwn=own, TargetSide=0, TurnStep=i, Turn=1, Delta6=[0] * 6)
              for i, (kind, own) in enumerate(((1, 0), (5, 0), (6, 1)))]
    return dict(Seed=1, Winner=1, Turns=3, Seat=2, Primary="other", Opponent="mine", Steps=[step],
                EventsSeat1=events, EventsSeat2=[], Turn0Samples=[dict(Seat=1, State=state)])


class DistillTests(unittest.TestCase):
    def setUp(self):
        self.deck = Deck(2, "MAGE", Counter(a=1, b=2, c=1), Counter({("a", "c"): 1}), Counter({("b", "s"): 1}))
        self.args = SimpleNamespace(decks={"mine": deck_tokens(self.deck, VOCAB)}, device="cpu", bf16=False,
                                    in_turn_vf_weight=0.25, turn0_weight=1.5, gumbel_cvisit=10.,
                                    gumbel_cscale=0.5, q_norm="none", q_norm_eps=0.01)

    def test_parallel_index_preserves_order_and_training_only_moments(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            held = root / "held.json"
            held.write_text("[2]")
            for i, seeds in enumerate(((1, 2, 10), (3, 4, 20))):
                with (root / f"rollout-{i}.jsonl").open("w") as shard:
                    for seed in seeds:
                        g = dict(game(), Seed=seed)
                        g["Steps"][0]["State"]["Dense128"] = [float(seed)] * 128
                        g["EotSamples"] = g["Turn0Samples"]
                        shard.write(json.dumps(g) + "\n")
            config = auto.AutoConfig(mask_hand_age=True, mask_eot_dead_features=True, eot_mask_version=3)
            def build(workers):
                stats = SimpleNamespace(config=config, dense_mean=torch.zeros(128), dense_std=torch.zeros(128))
                args = SimpleNamespace(offline_dirs=[root], data_index=root / f"{workers}.pt", holdout_seeds=held,
                                       evaluate=None)
                return prepare_data(args, stats, index_workers=workers), stats.dense_mean, stats.dense_std
            expected, mean, std = build(0)
            actual, got_mean, got_std = build(2)
            self.assertEqual(expected, actual)
            self.assertEqual([[g.seed for g in split] for split in actual[:3]], [[1, 3, 4], [10, 20], [2]])
            self.assertTrue(torch.equal(mean, got_mean) and torch.equal(std, got_std))
            self.assertAlmostEqual(mean[0].item(), 8/3, places=6)
            self.assertAlmostEqual(mean[76].item(), 16/9, places=6)
            self.assertEqual(mean[84].item(), 0.)

    def test_set_and_causal_visibility(self):
        tokens = self.args.decks["mine"]
        self.assertEqual(tokens, ((1, 1, 0, 1), (2, 2, 0, 1), (3, 1, 1, 2), (4, 1, 2, 3)))
        self.deck.main = Counter(dict(reversed(self.deck.main.items())))
        self.assertEqual(tokens, deck_tokens(self.deck, VOCAB))
        model = random_model(5, 42, True).eval()

        def encode(g):
            inputs, _ = auto.trajectory_batch([g], VOCAB, "cpu", self.args, config=model.config)
            with torch.no_grad():
                return inputs[0], model.forward_game_trajectory(*inputs)

        g = game()
        batch, scores = encode(g)
        self.assertEqual(batch["start_rows"].tolist(), [0, 0])
        self.assertEqual(batch["start_cards"].shape, (1, 4, 4))
        self.assertEqual(batch["event_counts"].nonzero().tolist(), [[0, 1]])
        self.assertFalse(auto.PRIVATE_FIELDS.keys() & batch.keys())
        step = g["Steps"][0]
        step["State"]["OwnDeck"].reverse()
        step.update(OppHandIds=["b"], OppDeckCounts=[], ChosenIdx=0, SearchQ=[3., 0.], RootValueLogit=1.)
        g.update(Primary="unseen", Winner=2, Turns=5)
        g["EventsSeat1"][2].update(EventType=1, SourceCardId="s", Delta6=[3] * 6)
        changed, output = encode(g)
        torch.testing.assert_close(batch, changed, rtol=0, atol=0)
        torch.testing.assert_close(scores, output, rtol=0, atol=0)
        # 同牌表改名、换座不应改变策略。仅改变备牌则应影响策略。
        g.update(Primary="renamed", Seat=1)
        self.args.decks = {"renamed": tokens}
        torch.testing.assert_close(scores, encode(g)[1], rtol=0, atol=0)
        self.args.decks["renamed"] = tokens[:-1]
        self.assertFalse(torch.equal(scores["policy_logits"], encode(g)[1]["policy_logits"]))
        step["EventCursor"] = 3
        self.assertEqual(encode(g)[0]["event_counts"].nonzero().tolist(), [[0, 1], [0, 17]])
        with self.assertRaisesRegex(ValueError, "starting deck"):
            model({})

    def test_native_export_uses_dynamic_decks_and_full_prefix(self):
        cfg = auto.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                              state_layers=1, policy_hidden=16, value_hidden=16, history_mode="none",
                              mask_eot_dead_features=True, eot_mask_version=3, use_deck_context=True)
        model = auto.AutoStoneNet(5, cfg).eval()
        model.sem_emb[1:].normal_()
        with self.assertRaisesRegex(ValueError, "starting decks"):
            fast.pack_eager_batch([], [], "cpu", cfg)
        with self.assertRaisesRegex(ValueError, "starting decks"):
            fast.predict_fast(model, len(VOCAB), cfg, 1, [], device="cpu", bf16=False)

        # trace 只见一副牌，重载后检查两副不同长度的牌表和超过 256 条的历史。
        self.args.decks["other"] = ((1, 2, 0, 1),)
        g = game()
        g["Turn0Samples"] = []
        g["EventsSeat2"] = [g["EventsSeat1"][0]] * 300
        g["Steps"] = g["Steps"] * 8 + [dict(g["Steps"][0], Seat=2, EventCursor=300)] * 24
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            root = Path(folder)
            auto.save_checkpoint(root / "init.pt", model, VOCAB)
            (root / "rollout-0.jsonl").write_text(json.dumps(g))
            with patch("export_native_policy.load_decks", return_value=self.args.decks):
                export(root / "init.pt", root / "rollout-0.jsonl", root / "export", device="cpu")
            meta = {"vocab.json": "", "preprocess": ""}
            traced = torch.jit.load(str(root / "export/policy.pt"), _extra_files=meta)
            self.assertTrue(json.loads(meta["vocab.json"])["use_deck_context"])
            self.assertEqual(meta["preprocess"].split()[1], b"deck_v1")
            inputs, _ = auto.trajectory_batch([g], VOCAB, "cpu", self.args, config=cfg)
            batch = inputs[0]
            with torch.autocast("cpu", dtype=torch.bfloat16):
                expected = model(batch)
            with torch.jit.optimized_execution(False):
                memory, mask = traced.encode_decks(batch.pop("start_cards"))
                batch.update(start_memory=memory, start_mask=mask)
                self.assertEqual(mask.sum(1).tolist(), [5, 2])
                torch.testing.assert_close(batch["event_counts"][8, 1], torch.tensor(301.).log())
                torch.testing.assert_close(traced(batch)[:, 1:], expected["policy_logits"], rtol=0, atol=0)
                values = traced.values({k: v for k, v in batch.items() if not k.startswith("act_")})
                torch.testing.assert_close(values[:, 0], expected["value_logit"], rtol=0, atol=0)

    def test_value_wire_eot_uses_last_non_burn_in_window(self):
        from check_multideck_policy import value_is_eot
        end = dict(EventType=6, IsOwn=True)
        burn = dict(EventType=13, IsOwn=False)
        self.assertTrue(value_is_eot([end] + [burn] * 255, 256))
        self.assertFalse(value_is_eot([end] + [burn] * 256, 256))
        self.assertFalse(value_is_eot([end, dict(end, IsOwn=False), burn], 256))
        self.assertFalse(value_is_eot([end, dict(end, EventType=1), burn], 256))
        self.assertFalse(value_is_eot([], 256))

    def test_exit_without_private_input(self):
        cfg = auto.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32,
                              history_layers=1, state_layers=1, policy_hidden=16, value_hidden=16,
                              history_mode="none", mask_eot_dead_features=True, eot_mask_version=3)
        model = auto.AutoStoneNet(5, cfg)
        # 验证 A′ 即使加载带特权头的检查点，训练和验证也不打包、更不读取私有字段。
        original = auto.AutoStoneNet.forward_game_trajectory

        def check(net, batch, *args, **kwargs):
            self.assertFalse(auto.PRIVATE_FIELDS.keys() & batch.keys())
            return original(net, batch, *args, **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            auto.save_checkpoint(root / "init.pt", model, VOCAB)
            g = game()
            (root / "rollout-0.jsonl").write_text(json.dumps(g) + "\n" + json.dumps(dict(g, Seed=10)))
            argv = ["train_autostone.py", "exit", "--init", str(root / "init.pt"), "--out", str(root / "fit"),
                    "--offline-dirs", folder, "--device", "cpu", "--update-epochs", "1", "--no-omniscient-critic"]
            with patch.object(sys, "argv", argv), patch.object(auto.AutoStoneNet, "forward_game_trajectory", check):
                auto.main()
            fitted, _ = auto.load_checkpoint(root / "fit/final.pt", "cpu")
            torch.testing.assert_close(fitted.priv_critic.state_dict(), model.priv_critic.state_dict(), rtol=0, atol=0)
            self.assertFalse(torch.equal(model.pol_head2.weight, fitted.pol_head2.weight))
            # 保持同一公开局面和搜索结果，只替换对手的手牌和牌库真值。
            g["Steps"][0].update(OppHandIds=["a", "b"], OppDeckCounts=[dict(Id="s", Count=7)])
            (root / "rollout-0.jsonl").write_text(json.dumps(g) + "\n" + json.dumps(dict(g, Seed=10)))
            index = root / "index.pt"
            args = SimpleNamespace(offline_dirs=[root], data_index=index, holdout_seeds=None, evaluate=None)
            stats = deepcopy(model)
            prepare_data(args, stats)
            self.assertFalse(torch.equal(stats.dense_mean, model.dense_mean))
            argv[argv.index(str(root / "fit"))] = str(root / "indexed")
            argv.extend(["--data-index", str(index)])
            with (patch.object(sys, "argv", argv), patch.object(auto.AutoStoneNet, "forward_game_trajectory", check),
                  patch.object(auto.AutoStoneNet, "predict_omniscient_value", side_effect=AssertionError("private value")),
                  patch.object(auto, "index_offline_games", side_effect=AssertionError("unexpected rescan"))):
                auto.main()
            indexed, _ = auto.load_checkpoint(root / "indexed/final.pt", "cpu")
            torch.testing.assert_close(indexed.state_dict(), fitted.state_dict(), rtol=0, atol=0)

    def test_native_selfplay_bootstraps_its_own_random_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root / "plan.json"
            plan.write_text(json.dumps(dict(First=1, Decks=[dict(Label="other"), dict(Label="mine")], Pairs=[[0, 1]])))
            out = root / "run"
            argv = ["random_selfplay.py", "--plan", str(plan), "--out", str(out), "--native-server", "policy_server",
                    "--full-search", "--workers", "8"]
            commands = []

            def run(command):
                commands.append(command)
                path = Path(next(arg[4:] for arg in command if arg.startswith("out=")))
                g = game()
                g["Steps"].append(dict(g["Steps"][0], Seat=2))
                path.write_text("".join(json.dumps(dict(g, GroupId=0, Seat=i)) + "\n" for i in (1, 2)))
                return dict(errors=0)

            with (patch.object(sys, "argv", argv), patch.object(auto, "gpu_server") as cpu,
                  patch.object(auto, "run_worker", side_effect=run), patch("subprocess.Popen") as launcher,
                  patch("export_native_policy.export") as export_native, patch("autostone_gpu_server.control_rpc") as rpc,
                  patch("torch.load", side_effect=AssertionError("unexpected external checkpoint")),
                  patch("build_v82_embeddings.urlopen", side_effect=AssertionError("unexpected embeddings API"))):
                cpu.return_value.__enter__.return_value = 1001
                server = launcher.return_value.__enter__.return_value
                server.stdout.readline.return_value = "READY 1002"
                rpc.return_value = dict(vocab=random_selfplay.public_vocab())
                random_selfplay.main()
            export_native.assert_called_once_with(out / "random.pt", out / "warm.jsonl", out, expect_student="base")
            self.assertEqual(launcher.call_args.args[0], [Path("policy_server"), out / "policy.pt"])
            server.terminate.assert_called_once()
            self.assertEqual(len(commands), 2)
            self.assertIn("workers=1", commands[0])
            self.assertIn("workers=8", commands[1])
            for command, port, k, lethal, draws in zip(commands, (1001, 1002), (2, 16), (2, 64), (1, 4)):
                self.assertIn(f"rollout_k={k}", command)
                self.assertIn(f"lethal_k={lethal}", command)
                self.assertIn(f"mull_draws={draws}", command)
                self.assertIn(f"model=gpu:127.0.0.1:{port}/0", command)
                self.assertIn("opp_model=self", command)
                self.assertIn("include_privileged=0", command)
            model, vocab = auto.load_checkpoint(out / "random.pt", "cpu")
            self.assertEqual(vocab, random_selfplay.public_vocab())
            torch.testing.assert_close(model.state_dict(), random_model(len(vocab) + 1, 42).state_dict(), atol=0, rtol=0)

    def test_collector_only_affects_the_reconstructed_target(self):
        from test_distill_resume import tiny

        for deck in (False, True):
            options = dict(action_head="flat", public_history="public_counts") if deck else {}
            results, targets = [], []
            for seed in (1, 2):
                prior = tiny(5, seed).eval().requires_grad_(False)
                student = tiny(5, 42, deck, **options)
                inputs, y = auto.trajectory_batch([game()], VOCAB, "cpu", self.args, config=student.config)
                output = prior.forward_game_trajectory(*inputs)
                targets.append(auto.search_policy_target(output, inputs[0], y, y["has_search_q"], self.args))
                # 固定重建分布后，更换先验不能隐式增加第二项教师 KL 或价值锚定。
                with patch.object(auto, "search_policy_target", return_value=targets[0]) as rebuild:
                    update(student, prior, auto.online_optimizer(student, 3e-4), inputs, y, self.args)
                rebuild.assert_called_once()
                results.append(student.state_dict())
            self.assertFalse(torch.equal(*targets))
            torch.testing.assert_close(*results, rtol=0, atol=0)

    def test_changed_search_weight_affects_only_policy_loss(self):
        from test_distill_resume import tiny

        prior = tiny(5, 1).eval().requires_grad_(False)
        prior.pol_head2.weight.zero_()
        student = tiny(5, 2).eval()
        g = game()
        g["Steps"] += [deepcopy(g["Steps"][0]), dict(g["Steps"][0], SearchVisits=[0, 0])]
        inputs, y = auto.trajectory_batch([g], VOCAB, "cpu", self.args, config=student.config)
        rows = y["policy_rows"][y["has_search_q"]]
        target = torch.tensor([[.8, .2], [.1, .9]])
        ce = -(target * student(inputs[0])["policy_logits"][rows].log_softmax(-1)).sum(-1)
        losses, metrics = [], []
        for weight in (1., 3.):
            self.args.search_change_weight = weight
            with (patch.object(auto, "search_policy_target", return_value=target),
                  patch.object(auto, "optimize") as optimize):
                metrics.append(update(student, prior, None, inputs, y, self.args))
                losses.append(optimize.call_args.args[2])
        self.assertEqual(metrics[0], metrics[1])
        self.assertEqual(metrics[0][0], 2)
        torch.testing.assert_close(losses[1] - losses[0], (ce[1] - ce[0]) / 4)

    def test_frozen_collector_and_random_students(self):
        collector = random_model(5, 1).eval().requires_grad_(False)
        for multideck in (False, True):
            with (patch("torch.load", side_effect=AssertionError("external weights")),
                  patch.object(auto, "load_semantic", side_effect=AssertionError("text vectors"))):
                student = random_model(5, 42, multideck)
            torch.manual_seed(42)
            reference = auto.AutoStoneNet(5, student.config)
            reference.sem_emb[1:].normal_(std=student.config.sem_dim ** -.5)
            torch.testing.assert_close(student.state_dict(), reference.state_dict(), rtol=0, atol=0)
            self.assertIsNone(student.priv_critic)
            self.assertFalse(torch.equal(student.sem_emb, collector.sem_emb))
            self.assertFalse(torch.equal(student.sem_emb[1], student.sem_emb[2]))
            g = game()
            zero = deepcopy(g["Steps"][0])
            zero["SearchVisits"] = [0, 0]
            g["Steps"].append(zero)
            before = student.pol_head2.weight.detach().clone()
            batch = auto.trajectory_batch([g], VOCAB, self.args.device, self.args, config=student.config)
            count, kl = update(student, collector, auto.online_optimizer(student, 3e-4), *batch, self.args)
            self.assertEqual(count, 1)
            self.assertGreater(kl, 0.)
            self.assertFalse(torch.equal(before, student.pol_head2.weight))
            self.assertTrue(all(p.grad is None for p in collector.parameters()))
            if multideck:
                self.assertGreater(student.deck_role.weight.grad.norm().item(), 0)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "student.pt"
                auto.save_checkpoint(path, student, VOCAB)
                loaded, vocab = auto.load_checkpoint(path, "cpu")
                self.assertEqual(vocab, VOCAB)
                self.assertEqual(loaded.config, student.config)
                torch.testing.assert_close(loaded.state_dict(), student.state_dict(), rtol=0, atol=0)

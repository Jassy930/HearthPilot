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

from deck_pool import Deck
from multideck import deck_tokens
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

    def test_frozen_collector_and_random_students(self):
        collector = random_model(5, 1).eval().requires_grad_(False)
        for multideck in (False, True):
            student = random_model(5, 42, multideck)
            self.assertIsNone(student.priv_critic)
            self.assertFalse(torch.equal(student.sem_emb, collector.sem_emb))
            self.assertFalse(torch.equal(student.sem_emb[1], student.sem_emb[2]))
            g = game()
            zero = deepcopy(g["Steps"][0])
            zero["SearchVisits"] = [0, 0]
            g["Steps"].append(zero)
            before = student.pol_head2.weight.detach().clone()
            count, kl = update(student, collector, auto.online_optimizer(student, 3e-4), [g], VOCAB, self.args)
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

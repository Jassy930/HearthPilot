"""只生成排表和断点元数据，不读取权重或轨迹。"""

from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from scale_audit import check_index, training_budget
from test_duel_external import deck, plan


class ScaleAuditTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pool = {"A #1": "abcde", "B #1": "fghij", "C #1": "klmno"}
        self.collector, self.index = ("prior.pt", 4, 1), ("index.pt", 7, 1)
        for i in (1, 2):
            p = plan(self.root / str(i), i * 10, self.pool)
            p.write_text(json.dumps(dict(json.loads(p.read_text()), Pairs=[[0, 1]] * 4)))
        decode = patch("deck_pool.decode_deck", deck)
        decode.start()
        self.addCleanup(decode.stop)

    def data(self, n=1, held=()):
        files = [(str(self.root / str(i + 1) / name), 100, 1)
                 for name in ("rollout-0.jsonl.zst", "plan.json") for i in range(n)]
        source = dict(files=files, held=list(held), mask_hand_age=True, dense_dim=128, eot=(True, 3))
        splits = [[], [], []]
        for i in range(n):
            for offset in range(8):
                seed = (i + 1) * 10 + offset // 2
                splits[2 if seed in held else int(seed % 10 == 0)].append((i, offset, seed))
        return dict(source=source, splits=splits)

    def test_physical_prefix_and_public_pool(self):
        small, large = self.data(), self.data(2)
        first = check_index(small, small["source"]["files"])
        files = large["source"]["files"]
        check_index(large, files, first)
        for section in (0, 1):
            wrong = deepcopy(large)
            split = wrong["splits"][section]
            split[0], split[1] = split[1], split[0]
            with self.assertRaisesRegex(ValueError, "prefix"):
                check_index(wrong, files, first)
        with self.assertRaisesRegex(ValueError, "source"):
            check_index(large, files[::-1])
        (self.root / "2/population.json").write_text(json.dumps(dict(list(self.pool.items())[:2])))
        with self.assertRaisesRegex(ValueError, "population"):
            check_index(large, files, first)

    def test_held_out_and_duplicate_offsets(self):
        for i in (1, 2):
            (self.root / str(i) / "population.json").write_text(json.dumps(dict(list(self.pool.items())[:2])))
        small, large = self.data(held=[12]), self.data(2, [12, 21])
        first = check_index(small, small["source"]["files"])
        files = large["source"]["files"]
        check_index(large, files, first)
        with self.assertRaisesRegex(ValueError, "prefix"):
            check_index(self.data(2, [21]), files, first)
        train, val, holdout = large["splits"]
        val.append(val[0])
        with self.assertRaisesRegex(ValueError, "split"):
            check_index(large, files)
        val.pop()
        train.append(holdout.pop())
        with self.assertRaisesRegex(ValueError, "split"):
            check_index(large, files)

    def test_distinct_teachers_and_unblinding_are_rejected(self):
        data = self.data()
        opts = dict(source=data["source"], collector=self.collector, student="multideck",
                    seed=42, batch_games=4, epochs=1, bf16=True)
        last = dict(train_games=6, val_games=2, holdout_games=0, step=1, search_policy_steps=37)

        def read(**extra):
            return training_budget(dict(settings=opts | extra, history=[last]), data, self.collector, self.index, 1)

        legacy = read()
        self.assertEqual(legacy["total_steps"], 2)
        self.assertIsNone(legacy["peak_lr"])
        self.assertEqual(legacy["step_lrs"], [])
        self.assertEqual(read(from_v3=True, initial_weights=self.collector)["mode"], "transfer")
        self.assertEqual(read(from_collector=True)["mode"], "self")
        for wrong in (dict(collector=self.index), dict(from_v3=True, initial_weights=self.index),
                      dict(from_collector=True, student="base"), dict(source=self.data(2)["source"]),
                      dict(single_win_odds=2)):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                read(**wrong)
        data = self.data(held=[12])
        opts.update(source=data["source"])
        last.update(train_games=4, holdout_games=2)
        with self.assertRaisesRegex(ValueError, "holdout"):
            read()
        self.assertEqual(read(defer_holdout=True)["holdout_games"], 2)
        last["holdout_policy_kl"] = .5
        with self.assertRaisesRegex(ValueError, "holdout"):
            read(defer_holdout=True)

    def test_exit_snapshot_prior_index_and_order(self):
        data = self.data()
        files = [*data["source"]["files"], self.collector, self.index]
        opts = dict(seed=42, batch_games=4, bf16=True, mode="exit", update_epochs=1, anchor=None, offline_pairs=[],
                    bc_aux_weight=0, mask_hand_age=True, omniscient_critic=False, gumbel_cvisit=10, gumbel_cscale=.5,
                    q_norm="none", lr=3e-6)
        ids = list(range(6))
        random.Random(42).shuffle(ids)

        def read(stamps=files, step=1, policy=37, step_lr=3e-6, **extra):
            saved = dict(settings=json.dumps(dict(options=opts | extra, files=stamps)), epoch=1, ids=ids,
                         optimizer=dict(param_groups=[dict(lr=step_lr)]),
                         updates=[dict(search_policy_steps=37, policy_steps=policy)])
            return training_budget(saved, data, self.collector, self.index, step)

        self.assertEqual(read()["step_lrs"], [3e-6])
        with self.assertRaisesRegex(ValueError, "learning rate"):
            read(step_lr=3e-5)
        self.assertEqual(read(lr=3e-5, step_lr=3e-5)["peak_lr"], 3e-5)
        self.assertEqual(read(flat_lr_scale=5.475312)["search_policy_steps"], 37)
        for wrong in (dict(stamps=files[:-1]), dict(stamps=files[:-2] + files[-2:][::-1]),
                      dict(anchor="other.pt"), dict(omniscient_critic=True), dict(step=2), dict(q_norm="minmax"),
                      dict(policy=38)):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                read(**wrong)
        ids.reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            read()

    def test_half_and_final_step_have_different_learning_rates(self):
        data = self.data()
        opts = dict(source=data["source"], collector=self.collector, student="base",
                    seed=42, batch_games=4, epochs=1, bf16=True, lr=3e-4)
        row = dict(holdout_games=0, step=11250, search_policy_steps=37)
        groups = [dict(lr=3e-5), dict(lr=3e-5)]
        saved = dict(settings=opts, history=[row], optimizer=dict(param_groups=groups))

        def read(n):
            data["splits"] = [range(n), range(n // 9), ()]
            row.update(train_games=n, val_games=n // 9)
            return training_budget(saved, data, self.collector, self.index, 11250)

        self.assertEqual(read(45000)["step_lrs"], [3e-5])
        with self.assertRaisesRegex(ValueError, "learning rate"):
            read(90000)
        lr = 0.00017614821163876486
        groups[0]["lr"] = lr
        with self.assertRaisesRegex(ValueError, "learning rate"):
            read(90000)
        opts.update(action_head="flat", branch_lr_scale=10, from_v3=True, initial_weights=self.collector)
        groups[1].update(lr=10 * lr, lr_scale=10)
        self.assertEqual(read(90000)["step_lrs"], [lr, 10 * lr])
        warmup = dict(step=1, lr=3e-4 / 562)
        saved["history"].insert(0, warmup)
        with self.assertRaisesRegex(ValueError, "history"):
            read(90000)
        warmup["lr"] = 3e-4 / 1125
        self.assertEqual(read(90000)["total_steps"], 22500)

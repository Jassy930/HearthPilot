"""只用合成摘要、元数据和短输入，检查独立服务的排表和统计。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from bench_compact_decks import duel_cost, main, packages, pressure_pairs
from bench_recent_duel import deck_preparation


def training():
    games, plan, cards = [], {}, {}
    for i in range(19):
        seed = 11 + i * 10
        a, b = f"a{i}", f"b{i}"
        plan[seed] = a, b
        cards[a], cards[b] = (a,) * 16, (b,) * (30 if i == 1 else 18)
        steps = [dict(Seat=s, EventCursor=1, Actions=[{}, {}]) for s in (1, 2)]
        games.append(dict(Seed=seed, Seat=2, GroupId=0, Primary=a, Opponent=b, Steps=steps,
                          EotSamples=steps, EventsSeat1=[1, 2], EventsSeat2=[3, 4]))
    cards["a0"] = cards["b0"]
    return games, plan, cards


class Compact(unittest.TestCase):
    def test_pairs(self):
        games, plan, cards = training()
        pairs, source = pressure_pairs(games, plan, cards)
        self.assertEqual(len({cards[p[3][1]] for p in pairs}), 36)
        self.assertEqual(source[0], (21, 2, 1))
        self.assertEqual(pairs[0][2][1:], ("b1", [1]))
        self.assertIn(("a1", [3]), [p[3][1:] for p in pairs])
        for bad in (games[:-1], [games[0], *games], [games[0] | {"Seed": 10}, *games[1:]]):
            with self.assertRaises(ValueError):
                pressure_pairs(bad, plan, cards)
        games[0]["Steps"][0]["EventCursor"] = 3
        with self.assertRaisesRegex(ValueError, "游标"):
            pressure_pairs(games, plan, cards)

    def test_packages(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "cpp").mkdir()
            for name in ("cpp/Experiment", "policy_server"):
                (root / name).touch()
            def write(name, mode, **options):
                p = root / name / "policy.pt"
                p.parent.mkdir(parents=True, exist_ok=True)
                with ZipFile(p, "w") as z:
                    z.writestr("f/extra/vocab.json", json.dumps(dict(static_weights=True, mask_hand_age=True, **options)))
                    z.writestr("f/extra/preprocess", "3 " + mode)
                return p
            other = write("r12a-18", "none_v2", history_mode="none")
            for label, head, history in (("mixed-flat", "flat", "public_counts"), ("lexquery", "query", "recent")):
                opts = dict(token_init="both", history_mode="public", use_deck_context=True,
                            action_head=head, public_history=history)
                if head == "query":
                    opts.update(card_init="lexical", card_seed=42)
                else:
                    with self.assertRaises(ValueError):
                        deck_preparation(opts, False)
                name = "strict43-8192-seed42/export-" + label
                policy = write(name, "deck_v2", **opts)
                run = root / f"duel43-8192-42-search-standard-{label}-9410000"
                run.mkdir()
                manifest = dict(engine=root/"cpp/Experiment", policy_server=root/"policy_server",
                                candidate=policy, baseline=other, candidate_port=1, baseline_port=2,
                                candidate_preparation="flat_v1 " + history, baseline_preparation="unsupported")
                (run/"duel-run.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in manifest.items()))
                self.assertEqual(packages(root, root, label), (policy, other))
                write(name, "deck_v2", **(opts | {"token_init": None}))
                with self.assertRaises(ValueError):
                    packages(root, root, label)

                policy = write(f"strict48-50000-seed42/export-{label}", "deck_v2", **opts)
                run = root / f"duel48-50000-42-search-standard-{label}-9410000"
                run.mkdir()
                manifest.update(candidate=policy, first=9410000, seeds=1024, shards=8, workers=6, search_mode="gumbel",
                                rollout_k=16, lethal_k=64, lethal_ms=0, mull_draws=4, plan_reuse=1, mulligan_only=0,
                                AUTOSTONE_BENCH_CLIENT_CACHE=1, HEARTHPILOT_DECK_PREP=1, HEARTHPILOT_DECK_GRAPHS=0)
                for change in ({}, {"rollout_k": 8}, {"lethal_k": 16}, {"duel_turn_ms": 500}):
                    (run/"duel-run.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in (manifest | change).items()))
                    if change:
                        with self.assertRaisesRegex(ValueError, "固定搜索"):
                            packages(root, root, label, (48, 50000))
                    else:
                        self.assertEqual(packages(root, root, label, (48, 50000)), (policy, other))

    def test_batch14(self):
        with TemporaryDirectory() as folder, patch("bench_compact_decks.check") as check, \
                patch("bench_compact_decks.invoke") as invoke, patch("bench_compact_decks.duel_cost", return_value={}):
            root = Path(folder).resolve()
            plans = [root / f"strict48-{9000000+2048*i}-2048/plan.json" for i in range(12)]
            plans.append(root / "strict48-9024576-424/plan.json")
            index, shard = root / "index-strict48-50000/data.pt", plans[0].parent / "rollout-0.jsonl.zst"
            pair = (root / "candidate", root / "baseline")
            for path in [root/"target", root/"policy_server", root/"cpp/Experiment", *plans, index, shard, *pair]:
                path.parent.mkdir(exist_ok=True)
                path.touch()
            def run(phase):
                args = ["bench", phase, str(root), str(root/"target"), str(root), str(root/"out"),
                        "--batch14-50k", "--model", "mixed-flat", "--order", "A"]
                with patch("sys.argv", args), patch("bench_compact_decks.packages", return_value=pair):
                    main()
            run("check")
            self.assertEqual(check.call_args.args[4:6], (shard, index))
            for phase, mode in (("fixed", "posthoc"), ("timed", "scheduled")):
                invoke.return_value = [f"COMPACT_DUEL_OK {mode} A 8 6 256 games per arm"]
                run(phase)
                command = invoke.call_args.args[0]
                self.assertEqual(command[command.index("--training")+1:command.index("--first")], plans)
                self.assertEqual(command[command.index("--order")+2:], ["--turn-budget-ms", "500"] if phase == "timed" else [])
            with self.assertRaisesRegex(ValueError, "调度"):
                run("fixed")
            plans[-1].write_text("changed")
            with self.assertRaisesRegex(ValueError, "已变化"):
                run("timed")

    def test_cost(self):
        def phase(n, b, m):
            return dict(rows=n, batches=b, unprepared=0, storage=dict(calls=b, misses=m, encoded=2*m, retained_bytes=42))
        summary = dict(arm="2-B", changed_from_first=1, costs=dict(games_h=100), candidate=dict(first_timeouts=2),
                       baseline=dict(first_timeouts=1), service=dict(candidate=dict(
                           primary=phase(90, 9, 1), opponent=phase(10, 1, 1))))
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "summary.json").write_text(json.dumps(summary))
            row = duel_cost("lexquery", path)
        self.assertEqual((row["miss_rate"], row["encoded_per_row"], row["games_h"]), (.2, .04, 100))
        self.assertEqual((row["candidate_first_timeouts"], row["baseline_first_timeouts"]), (2, 1))
        self.assertNotIn("retained_bytes", row)


if __name__ == "__main__":
    unittest.main()

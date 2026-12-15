from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from decision_probe import Probe, public_batch, public_sets, run, search_scores, select
from decision_probe_visibility import peak_prior
from distill_data import data_files
import train_autostone as auto


def game():
    tokens = [dict(Zone=zone, CardId=card, Slot=i, Attrs=[0.] * 44)
              for i, (zone, card) in enumerate(((1, "own"), (2, "opp"), (4, "a"), (3, "b"), (3, "GAME_005")))]
    tokens[0]["Attrs"][3] = tokens[2]["Attrs"][0] = .4
    tokens[0]["Attrs"][11] = tokens[3]["Attrs"][0] = .2
    state = dict(Turn=3, Dense128=[0.] * 128, OwnDeck=[dict(Id="b", Count=1)], OppPlayed=[], Tokens=tokens)
    state["Dense128"][3] = .4
    state["Dense128"][127] = 4 / 14
    actions = []
    for kind, src in ((1, 3), (2, 1), (0, 4), (0, 5), (5, -1)):
        face = kind in (1, 2)
        actions.append(dict(ActionType=kind, SourceTokenIdx=src, TargetTokenIdx=2 if face else -1,
                            SourceCardId=tokens[src - 1]["CardId"] if src > 0 else None,
                            HasTarget=face, TargetIsEnemyHero=face, TargetIsOwnHero=False,
                            IsMinionPlayWithBoard=False, Position=-1, ChooseOne=-1))
    step = dict(Seat=1, Turn=3, EventCursor=1, State=state, Actions=actions, ChosenIdx=0,
                SearchQ=[1, 0, 12, 0, 0], SearchVisits=[2, 1, 0, 0, 0], RootValueLogit=0.,
                OppHandIds=["b"], OppDeckCounts=[dict(Id="a", Count=1)])
    events = [dict(EventType=kind, IsOwn=False, TargetSide=0, TurnStep=0, Turn=2, Delta6=[0] * 6)
              for kind in (1, 6)]
    return dict(Seed=10, GroupId=0, Winner=1, Seat=2, Primary="other", Opponent="mine", Turns=3,
                Steps=[step], EventsSeat1=events, EventsSeat2=[], Turn0Samples=[dict(Seat=1, State=state)])


class ProbeTests(unittest.TestCase):
    def test_pool_uses_base_class_and_depletes_copies(self):
        peak = peak_prior([SimpleNamespace(hero_class="MAGE", main=Counter(cards)) for cards in ("aab", "abc")])
        self.assertEqual(peak("MAGE", ()), .5)
        self.assertEqual(peak("ROGUE", ()), 0.)
        self.assertAlmostEqual(peak("MAGE", (("a", 1),)), 1.9 / 2.9)
        self.assertAlmostEqual(peak("MAGE", (("a", 2),)), 1.9 / 2.)
        self.assertAlmostEqual(peak("MAGE", (("a", 3),)), 1.9 / 2.)

    def test_public_face_and_resource_require_visible_sources(self):
        step = game()["Steps"][0]
        self.assertEqual(public_sets(step), dict(face_attack={0, 1}, pass_with_mana={4}, coin={3}))
        tokens = step["State"]["Tokens"]
        for i in (5, 17):
            tokens[1]["Attrs"][i] = 1
            self.assertFalse(public_sets(step)["face_attack"])
            tokens[1]["Attrs"][i] = 0
        step["State"]["Dense128"][3] = .5
        self.assertFalse(public_sets(step)["face_attack"])
        step["State"]["Dense128"][3] = .4
        for pointer in (0, -1, 6):
            step["Actions"][0]["SourceTokenIdx"] = pointer
            self.assertEqual(public_sets(step)["face_attack"], {1})
        for cost in (0, .3):
            tokens[3]["Attrs"][0] = cost
            self.assertFalse(public_sets(step)["pass_with_mana"])
        tokens[3]["Attrs"][0] = tokens[0]["Attrs"][11] = .1
        self.assertFalse(public_sets(step)["pass_with_mana"])

    def test_visited_only_and_last_step_distinct_from_first_decision(self):
        g = game()
        step = g["Steps"][0]
        g["Steps"].append(dict(step, ChosenIdx=1, SearchQ=[12, 0, 0, 0, 0]))
        first, last = list(select(g, Counter()))
        self.assertEqual(first[2]["search_gap"], {0})
        self.assertNotIn("search_cap", first[2])
        self.assertEqual(last[2], dict(search_cap={0}, observed_finish={1}))
        self.assertNotIn("observed_finish", list(select(dict(g, Turns=4), Counter()))[-1][2])
        for visits, label in (([0] * 5, "zero_visits"), ([1] + [0] * 4, "one_visited"), (None, "no_search")):
            row = dict(step, SearchVisits=visits, SearchQ=step["SearchQ"] if visits else None)
            counts = Counter()
            self.assertNotIn("search_gap", next(select(dict(g, Steps=[row]), counts))[2])
            self.assertEqual(counts[label], 1)
        self.assertEqual(search_scores(dict(step, SearchVisits=[0] * 5)), {})
        for visits in (None, [1], [-1] * 5):
            with self.assertRaises(ValueError):
                search_scores(dict(step, SearchVisits=visits))

    def test_forced_draw_and_missing_openings(self):
        g = game()
        step = g["Steps"][0]
        step["Actions"] = step["Actions"][:1]
        p = Probe({})
        p.add(dict(g, Winner=0))
        p.add(dict(g, Turn0Samples=[]))
        p.add(g)
        report = p.report()
        self.assertEqual(report["coverage"]["opening_draw"], 1)
        self.assertEqual(report["coverage"]["missing_openings"], 4)
        self.assertEqual(report["coverage"]["forced"], 3)
        self.assertEqual(report["opening"]["mulligan_choice_labels"], 0)
        self.assertEqual(report["opening"]["all"]["decisive"], 1)
        self.assertEqual(report["segments"]["observed_finish"]["rows"], 0)

    @patch("decision_probe.combo_cards", return_value={"b"})
    def test_sequence_labels_stay_on_the_recorded_turn(self, _):
        g = game()
        step = g["Steps"][0]
        start = deepcopy(step)
        start["State"]["Tokens"].extend(dict(start["State"]["Tokens"][2], Zone=5) for _ in range(3))
        start["Actions"] += [dict(start["Actions"][2], SourceCardId="x")] * 3
        start.update(SearchQ=None, SearchVisits=None, ChosenIdx=3)
        third = deepcopy(step)
        third["Actions"][2]["SourceCardId"] = "x"
        third["ChosenIdx"] = 2
        g["Steps"] = [start, dict(step, ChosenIdx=2), third, step]
        groups = next(select(g, Counter(), sequences=True))[2]
        for name in ("observed_clear", "observed_win_chain", "observed_combo_setup", "observed_three_cards"):
            self.assertEqual(groups[name], {3})
            self.assertNotIn(name, next(select(g, Counter()))[2])
        start["State"]["Tokens"][-1]["Attrs"] = [0] * 6 + [1] + [0] * 37
        self.assertNotIn("observed_clear", next(select(g, Counter(), sequences=True))[2])
        g["Steps"] = [dict(step, ChosenIdx=4), dict(step, Turn=4, Seat=2, ChosenIdx=3),
                      dict(step, Turn=5, ChosenIdx=2), dict(step, Turn=7, ChosenIdx=3)]
        g.update(Winner=2, Turns=7)
        groups = next(select(g, Counter(), sequences=True))[2]
        self.assertEqual(groups["played_next_turn"], {2})
        self.assertEqual(groups["observed_hold"], {4})
        self.assertNotIn("observed_combo_setup", groups)
        self.assertNotIn("observed_win_chain", groups)
        g["Steps"].insert(0, dict(step, ChosenIdx=2))
        self.assertFalse(any({"played_next_turn", "observed_hold"} & row[2].keys()
                             for row in select(g, Counter(), sequences=True)))

    def test_paired_decisions_weight_rows_and_cluster_both_seats_by_seed(self):
        def model():
            config = auto.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                                     state_layers=1, policy_hidden=16, value_hidden=16, history_mode="none",
                                     mask_eot_dead_features=True, eot_mask_version=3)
            return auto.AutoStoneNet(3, config), {}, {}

        models = {"base": model(), "student": model()}
        with self.assertRaisesRegex(ValueError, "reference"):
            Probe(models, reference="missing")
        probe = Probe(models, reference="base")
        self.assertTrue(all(m.config.mask_hand_age and not m.training for m, _, _ in models.values()))
        group = "observed_clear"
        probe.examples[group] = {}
        for seed, hit in ((10, True), (10, True), (20, False)):
            probe.results[group].append((seed, True, False, dict(base=(False, .25, None),
                                                              student=(hit, .75 if hit else .25, None))))
        result = probe.report()["segments"][group]
        self.assertEqual((result["rows"], result["seeds"]), (3, 2))
        diff = result["paired"]["student"]
        self.assertAlmostEqual(diff["top_rate"]["mean"], 2 / 3)
        self.assertAlmostEqual(diff["top_rate"]["ci95"][0], 2 / 3 - 1.96 * 4 / 9)
        self.assertAlmostEqual(diff["mass"]["mean"], 1 / 3)
        probe.results[group].pop()
        self.assertIsNone(probe.report()["segments"][group]["paired"]["student"]["top_rate"]["ci95"])

    @torch.inference_mode()
    def test_training_equivalence_and_prefix_only(self):
        g = game()
        vocab = {"a": 1, "b": 2}
        decks = {"mine": ((2, 2, 0, 1),)}
        args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=decks)
        config = auto.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                                 state_layers=1, policy_hidden=16, value_hidden=16, history_mode="none",
                                 mask_eot_dead_features=True, eot_mask_version=3, use_deck_context=True)
        model = auto.AutoStoneNet(3, config).eval()

        def batch(record):
            return public_batch(record, record["Steps"] + record["Turn0Samples"], config, vocab, decks)

        ref, _ = auto.trajectory_batch([g], vocab, "cpu", args, config=config)
        x = batch(g)
        torch.testing.assert_close(x, ref[0], rtol=0, atol=0)
        self.assertFalse(auto.PRIVATE_FIELDS.keys() & x.keys())
        self.assertEqual(x["event_counts"].nonzero().tolist(), [[0, 1]])
        altered = deepcopy(g)
        altered.update(Winner=2, Primary="absent", Seed=77, EventsSeat2=[{}])
        altered["EventsSeat1"][1]["EventType"] = 2
        altered["Steps"][0].update(OppHandIds=["a"], OppDeckCounts=[], SearchQ=[], ChosenIdx=4)
        other = batch(altered)
        torch.testing.assert_close(x, other, rtol=0, atol=0)
        torch.testing.assert_close(model(x), model(other), rtol=0, atol=0)
        p = Probe({"C": (model, vocab, decks)})
        p.add(g)
        report = p.report()
        self.assertIsNone(report["opening"]["all"]["models"]["C"]["auc"])
        self.assertIsNone(report["opening"]["no_low_cost"]["models"]["C"]["brier"])
        altered["Steps"][0]["EventCursor"] = 3
        with self.assertRaisesRegex(ValueError, "cursor"):
            batch(altered)

    def test_holdout_excludes_validation_and_checks_both_seats(self):
        with TemporaryDirectory() as tmp, patch("deck_pool.decode_deck", side_effect=str):
            path = Path(tmp)
            plan = dict(First=10, Pairs=[[0, 1]] * 11,
                        Decks=[dict(Label="other", Code="a"), dict(Label="mine", Code="b")])
            (path / "plan.json").write_text(json.dumps(plan))
            (path / "held.json").write_text("[10]")
            args = SimpleNamespace(offline_dirs=[path], holdout_seeds=path / "held.json", per_dir=1, model=[])
            g = game()
            g["Steps"].insert(0, dict(g["Steps"][0], Seat=2))
            lines = [json.dumps(dict(g, Seed=s, Seat=t)) + "\n" for s in (10, 11, 20) for t in (1, 2)]
            shard = path / "rollout-0.jsonl"
            shard.write_text("".join(lines))
            metrics = run(args)
            for split, seed in (("holdout", 10), ("validation", 20)):
                self.assertEqual(metrics[split]["coverage"]["games"], 2)
                self.assertEqual(metrics[split]["segments"]["coin"]["example"]["seed"], seed)
            args.data_index = path / "data.pt"
            offsets = [(0, len("".join(lines[:i]).encode()), json.loads(line)["Seed"]) for i, line in enumerate(lines)]
            source = dict(files=data_files([path])[1], held=[10])
            torch.save(dict(source=source, splits=[offsets[2:4], offsets[4:], offsets[:2]]), args.data_index)
            with patch("decision_probe.read_shard", side_effect=AssertionError("unexpected rescan")):
                self.assertEqual(run(args), metrics)
            args.defer_holdout = True
            with patch.object(auto, "load_indexed_games", wraps=auto.load_indexed_games) as load:
                self.assertEqual(run(args), {"validation": metrics["validation"]})
                self.assertEqual([call.args[0][0].seed for call in load.call_args_list], [20, 20])
            with patch.object(args, "holdout_seeds", None), self.assertRaisesRegex(ValueError, "requires"):
                run(args)
            args.defer_holdout = False
            torch.save(dict(source=source, splits=[[], [(0, 0, 20)], offsets[:2]]), args.data_index)
            with self.assertRaisesRegex(ValueError, "indexed seed"):
                run(args)
            shard.write_text("".join(lines) + "\n")
            with self.assertRaisesRegex(ValueError, "fresh data index"):
                run(args)
            args.data_index = None
            for malformed in (lines[:-1], lines * 2):
                shard.write_text("".join(malformed))
                with self.assertRaises(ValueError):
                    run(args)

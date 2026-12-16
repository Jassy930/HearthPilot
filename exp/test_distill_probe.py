from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from distill_probe import DistillProbe, groups, scores, value_metrics
from decision_probe import public_batch
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from v4_table import rows
import train_autostone as auto


@pytest.mark.parametrize("level", ["type", "source", "target", "branch"])
def test_kl_chain_localizes_single_difference(level):
    actions = torch.tensor([[[0, 1, -1, 0, -1], [0, 1, -1, 1, -1], [0, 0, 0, 0, 0]]])
    cards = torch.zeros((1, 3, 2), dtype=torch.long)
    if level == "type":
        actions[0, 1, 0] = 5
    elif level == "source":
        actions[0, :, 1] = -1
        cards[0, 1, 0] = 1
    elif level == "target":
        actions[0, 1, 2] = 1
        cards[0, 0, 1] = 1
    batch = dict(act_mask=torch.tensor([[True, True, False]]), act_info=actions, act_ids=cards)
    p = torch.tensor([[1., 0., 0.]], dtype=torch.double)
    result = scores(batch, groups(batch), p, p, torch.tensor([[0., 0., -torch.inf]]))
    for key in ("type", "source", "target", "branch", "kl"):
        assert result[key].item() == pytest.approx(.69314718 if key in ("kl", level) else 0.)


def test_top_three_ranks_legal_ties_in_original_order():
    info = torch.zeros((2, 5, 5), dtype=torch.long)
    batch = dict(act_mask=torch.tensor([[True] * 4 + [False]] * 2), act_info=info, act_ids=info[:, :, :2])
    target = torch.eye(5, dtype=torch.double)[2:4]
    logits = torch.zeros_like(target).masked_fill(~batch["act_mask"], -torch.inf)
    s = scores(batch, groups(batch), target, target, logits)
    assert s["top3"].tolist() == [1., 0.]
    assert s["top1"].tolist() == [0., 0.]
    assert s["top1_gap"].tolist() == [1., 1.]


def test_top1_gap_distinguishes_tied_and_near_tied_targets():
    info = torch.zeros((3, 3, 5), dtype=torch.long)
    batch = dict(act_mask=torch.tensor([[True, True, False]] * 3), act_info=info, act_ids=info[:, :, :2])
    target = torch.tensor([[.5, .5, 0.], [.505, .495, 0.], [.1, .9, 0.]], dtype=torch.double)
    logits = torch.tensor([[0., 1., -torch.inf]] * 3)
    s = scores(batch, groups(batch), target, target, logits)
    assert s["top1"].tolist() == [0., 0., 1.]
    assert s["top1_gap"].tolist() == pytest.approx([0., .01, 0.])


def test_value_metrics_draws_and_empty_class():
    outcome = np.array([0., .5, 1.])
    m = value_metrics(outcome, np.zeros(3))
    assert m["auc"] == .5 and m["decisive"] == 2
    assert m["brier"] == pytest.approx(1 / 6) and m["log_loss"] == pytest.approx(np.log(2))
    assert m["ece"] == 0.
    assert value_metrics(outcome[:2], np.array([-1000., 1000.]))["auc"] is None
    assert value_metrics(outcome[:0], outcome[:0]) == dict(rows=0)


def test_full_report_uses_acting_deck_and_distinct_value_phases():
    g = game()
    g["EotSamples"] = [dict(g["Steps"][0])]
    models = {"collector": (tiny(5, 1).eval(), VOCAB, {}),
              "C": (tiny(5, 2, True).eval(), VOCAB, {"mine": ((2, 2, 0, 1),)})}
    pool = {"mine": SimpleNamespace(hero_class="MAGE"), "other": SimpleNamespace(hero_class="ROGUE")}
    probe = DistillProbe(models, pool, mask_hand_age=True)
    probe.add(g)
    report = probe.report()["models"]["C"]
    assert report["parameters"]["total"] >= report["parameters"]["active"] > 0
    assert report["segments"]["class_MAGE"]["rows"] == 1
    assert "class_ROGUE" not in report["segments"]
    assert report["segments"]["deck_0_5"]["top3"] == 1.
    assert {k: r["rows"] for k, r in report["values"].items()} == {"decision": 1, "eot": 1, "opening": 1}


def test_single_pass_can_pair_each_student_with_its_parent():
    models = {name: (tiny(5, i).eval(), VOCAB, {}) for i, name in enumerate(("collector", "C", "D", "E"))}
    probe = DistillProbe(models, references=[("C", "collector"), ("E", "D")])
    for seed in (1, 2):
        probe.add(dict(game(), Seed=seed))
    scores = probe.report()["models"]
    for model, base in (("C", "collector"), ("D", "C"), ("E", "D")):
        delta = scores[model]["kl"] - scores[base]["kl"]
        diff = scores[model]["delta_kl_vs_" + base]
        assert diff["ci95"] == pytest.approx([delta, delta])
        for key in ("type", "source", "target", "branch", "top1", "top1_gap"):
            part = scores[model][key] - scores[base][key]
            assert diff[key]["ci95"] == pytest.approx([part, part])
    assert "delta_kl_vs_C" not in scores["E"]
    for refs in ([("E", "E")], [("E", "X")], [("X", "C")], [("collector", "C")], [("E", "D"), ("E", "C")]):
        with pytest.raises(ValueError, match="paired KL"):
            DistillProbe(models, references=refs)


def test_public_tables_keep_splits_paired_deltas_and_empty_buckets():
    models = {name: (tiny(5, i + 1).eval(), VOCAB, {}) for i, name in enumerate(("collector", "B", "D"))}
    pool = {"mine": SimpleNamespace(hero_class="MAGE"), "other": SimpleNamespace(hero_class="ROGUE")}
    probe = DistillProbe(models, pool, mask_hand_age=True)
    probe.add(game())
    with pytest.raises(ValueError, match="two seats"):
        list(rows({"validation": probe.report()}))
    probe.add(dict(game(), Seat=1, Winner=2))
    data = probe.report()
    report = {"validation": data, "holdout": deepcopy(data)}
    table = list(rows(report))
    assert len(table) == 6 and table[2]["split"] == "validation" and table[-1]["split"] == "holdout"
    assert table[2]["reference"] == "B" and table[2]["ci95_low"] is None
    assert table[2]["delta"] == pytest.approx(table[2]["kl"] - table[1]["kl"])
    for metric in ("top1", "top1_gap"):
        assert table[2][metric + "_delta"] == pytest.approx(table[2][metric] - table[1][metric])
    assert table[2]["actions_8_plus_kl"] is None and table[2]["eot_rows"] == 0
    assert {r["segment"] for r in rows(report, True)} >= {"class_MAGE", "class_ROGUE"}
    data["models"]["B"]["segments"]["actions_2"]["rows"] += 1
    with pytest.raises(ValueError, match="incomplete partition"):
        list(rows(report))


def test_complex_kl_uses_only_seeds_with_complex_decisions():
    models = {name: (tiny(5, i).eval(), VOCAB, {}) for i, name in enumerate(("collector", "C", "D"))}
    pool = {k: SimpleNamespace(hero_class="MAGE") for k in ("mine", "other")}
    probe = DistillProbe(models, pool, mask_hand_age=True)
    for seed in (10, 20, 30):
        for seat in (1, 2):
            g = dict(game(), Seed=seed, Seat=seat)
            if seed == 30:
                step = g["Steps"][0]
                for key in ("Actions", "SearchVisits", "SearchQ"):
                    step[key] *= 4
            probe.add(g)
    result = probe.report()
    table = list(rows({"validation": result}))
    assert table[-1]["actions_8_plus_rows"] == 2
    assert table[-1]["actions_8_plus_seeds"] == 1
    assert table[-1]["actions_8_plus_ci95_low"] is None
    assert table[-1]["actions_8_plus_delta"] == pytest.approx(
        table[-1]["actions_8_plus_kl"] - table[-2]["actions_8_plus_kl"])
    result["models"]["D"]["delta_kl_vs_C"]["source"]["mean"] += .5
    with pytest.raises(ValueError, match="source"):
        list(rows({"validation": result}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_public_forward_matches_cpu_with_mixed_history():
    decks = {"mine": ((2, 2, 0, 1),)}
    pool = {"mine": SimpleNamespace(hero_class="MAGE")}
    models = {"collector": (tiny(5, 1).eval(), VOCAB, {})}
    for mode in ("counts", "recent"):
        models[mode] = tiny(5, 2, True, public_history=mode).eval(), VOCAB, decks
    reports = []
    for device in ("cpu", "cuda"):
        probe = DistillProbe(models, pool, mask_hand_age=True, device=device)
        probe.add(game())
        reports.append(probe.report())
    cpu, gpu = reports
    assert cpu["rows"] == gpu["rows"] == 1
    for name in models:
        a, b = cpu["models"][name], gpu["models"][name]
        assert a["parameters"] == b["parameters"]
        for key in ("kl", "source", "target", "type", "branch", "top1", "top3"):
            assert a[key] == pytest.approx(b[key], abs=1e-5)
        assert a["values"]["decision"]["brier"] == pytest.approx(b["values"]["decision"]["brier"], abs=1e-5)


@pytest.mark.parametrize("modes", [("recent", "counts"), ("counts", "turns"), ("public_counts", "counts")])
def test_mixed_history_probes_match_each_training_prefix(modes):
    g = game()
    g["EventsSeat1"][1].update(EventType=12, IsOwn=True)
    decks = {"mine": ((2, 2, 0, 1),)}
    models = {"collector": (tiny(5, 1).eval(), VOCAB, {})}
    for mode in modes:
        models[mode] = tiny(5, 2, True, public_history=mode).eval(), VOCAB, decks
    probe = DistillProbe(models, mask_hand_age=True)
    received = {}
    for mode in modes:
        net = models[mode][0]
        net.register_forward_pre_hook(lambda _, args, name=mode: received.update({name: args[0]}))
    probe.add(g)
    for mode in modes:
        cfg = models[mode][0].config
        ref = auto.trajectory_batch([g], VOCAB, "cpu", probe.args, config=cfg)[0][0]
        public = public_batch(g, g["Steps"] + g["Turn0Samples"], cfg, VOCAB, decks)
        torch.testing.assert_close(received[mode], ref, rtol=0, atol=0)
        torch.testing.assert_close(public, ref, rtol=0, atol=0)
        assert bool(public["event_counts"][0, 28]) == (mode == "counts")
    g["EventsSeat1"][0]["Turn"] = 99
    with pytest.raises(ValueError, match="future"):
        probe.add(g)
    with pytest.raises(ValueError, match="Future"):
        public_batch(g, g["Steps"], probe.config, VOCAB, decks)


def test_same_visited_rows_as_training_no_privileged_or_future_information():
    g = game()
    g["Steps"][0]["SearchVisits"] = [2, 0]
    g["Steps"].append(dict(g["Steps"][0], SearchVisits=[0, 0]))
    teacher = tiny(5, 1).eval()
    base = tiny(5, 2).eval()
    deck = tiny(5, 3, True).eval()
    models = {"collector": (teacher, VOCAB, {}), "B": (base, VOCAB, {}),
              "C": (deck, VOCAB, {"mine": ((2, 2, 0, 1),)})}
    probe = DistillProbe(models, mask_hand_age=True)
    probe.add(g)
    metrics = probe.report()
    assert metrics["rows"] == 1
    assert metrics["models"]["C"]["delta_kl_vs_B"]["ci95"] is None
    inputs, labels = auto.trajectory_batch([g], VOCAB, "cpu", probe.args, config=teacher.config)
    output = teacher.forward_game_trajectory(*inputs)
    target = auto.search_policy_target(output, inputs[0], labels, labels["has_search_q"], probe.args)
    logp = base.forward_game_trajectory(*inputs)["policy_logits"][0].log_softmax(-1)
    assert metrics["models"]["B"]["kl"] == pytest.approx((target * (target.log() - logp)).sum().item(), abs=1e-6)
    altered = deepcopy(g)
    altered["Steps"][0].update(OppHandIds=[], OppDeckCounts=[], RootValueLogit=-8.)
    altered["Steps"][0]["State"]["Dense128"] = [1.] + [0.] * 83 + [2.] * 5
    altered["EventsSeat1"][2]["EventType"] = 2
    altered.update(Primary="hidden", Winner=2)
    same = DistillProbe(models, mask_hand_age=True)
    same.add(altered)
    assert same.report() == metrics
    with pytest.raises(ValueError, match="vocabularies"):
        DistillProbe(dict(models, B=(base, {}, {})))

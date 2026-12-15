from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from decision_probe_transfer import TransferProbe, aligned_inputs, unseen_decks
from deck_pool import Deck
from test_decision_probe_causality import complete
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
import train_autostone as auto


def rollout():
    g = complete()
    base = game()
    g.update(Winner=2, Primary="other", Opponent="mine")
    for step in g["Steps"]:
        row = deepcopy(base["Steps"][0])
        row["Actions"][0].update(SourceCardId="b", TargetCardId="c")
        step.update(Actions=row["Actions"], State=dict(row["State"], Turn=step["Turn"]),
                    ChosenIdx=int(step["Actions"][0]["ActionType"] == 5), SearchQ=[-12., 12.], SearchVisits=[1, 1],
                    RootValueLogit=-1., OppHandIds=["s"], OppDeckCounts=row["OppDeckCounts"])
    g["Steps"][1]["SearchVisits"] = [0, 0]
    g["Steps"][2].update(Actions=g["Steps"][2]["Actions"][1:], ChosenIdx=0, SearchQ=[0.], SearchVisits=[1])
    g["Steps"][3]["SearchQ"].reverse()
    for row in g["Turn0Samples"] + g["EotSamples"]:
        row["State"].update({k: v for k, v in base["Steps"][0]["State"].items() if k != "Turn"})
    for seat in (1, 2):
        for i, event in enumerate(g[f"EventsSeat{seat}"]):
            event.update(TargetSide=0, TurnStep=i, Delta6=[0] * 6)
    return g


def models(history="public_counts"):
    prior = tiny(5, 1).eval()
    prior.pol_head2.weight.detach().zero_()
    student = tiny(5, 2, True, public_history=history, action_head="flat").eval()
    swapped = deepcopy(student)
    vocab = dict(VOCAB, b=3, c=2)
    for table in (swapped.sem_emb, swapped.card_delta.weight.detach()):
        table[[2, 3]] = table[[3, 2]]
    return dict(collector=(prior, VOCAB, {}),
                same=(student, VOCAB, {"mine": ((2, 2, 0, 1),), "other": ((3, 1, 0, 1),)}),
                cold=(swapped, vocab, {"mine": ((3, 2, 0, 1),), "other": ((2, 1, 0, 1),)}))


@pytest.mark.parametrize("history", ["public_counts", "recent", "turns", "decay"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_separate_vocabularies_same_policy_and_search_corrections(history, device):
    spec = models(history)
    probe = TransferProbe(spec, {"mine"}, device)
    probe.add(rollout())
    probe.add(dict(rollout(), Seed=3))
    results = probe.report()["models"]
    a, b = results["same"], results["cold"]
    assert a["values"] == b["values"]
    assert a["values"]["eot"]["rows"] == a["values"]["opening"]["rows"] == 2
    assert results["collector"]["segments"]["changed"]["top1"] == 0
    assert results["collector"]["segments"]["unchanged"]["top1"] == 1
    for key, part in b["segments"].items():
        assert part["rows"] == (4 if key == "all" else 2)
        assert part["kl"] == a["segments"][key]["kl"]
        assert part["delta_kl_vs_same"] == dict(mean=0., ci95=[0., 0.])
        assert sum(part[k] for k in ("type", "source", "target", "branch")) == pytest.approx(part["kl"])


@pytest.mark.parametrize("history", ["public_counts", "recent", "turns", "decay"])
def test_private_labels_and_excluded_events_do_not_change_any_score(history):
    spec = models(history)
    g = rollout()
    ref = TransferProbe(spec, {"mine"})
    ref.add(g)
    for row in g["Steps"]:
        row.update(OppHandIds=["a"], OppDeckCounts=[], RootValueLogit=5.)
        row["State"]["Dense128"] = [1.] + [0.] * 83 + [3.] * 5
    for seat in (1, 2):
        g[f"EventsSeat{seat}"][0].update(SourceCardId="c", Delta6=[1.] * 6)
    other = TransferProbe(spec, {"mine"})
    other.add(g)
    assert other.report() == ref.report()
    batch, _ = aligned_inputs(g, spec["cold"], other.args, None)
    assert not batch.keys() & auto.PRIVATE_FIELDS.keys()
    assert not batch["dense"][:, 84:89].any() and not batch["event_counts"][:, [12, 28]].any()
    assert batch["event_counts"][3, 13 + 16].item() == pytest.approx(.69314718)
    assert batch["tok_ids"][0, 0] == batch["start_cards"][batch["start_rows"][0], 0, 0] == 3


def test_alignment_history_and_label_failures():
    spec = models()
    g = rollout()
    probe = TransferProbe(spec, set())
    state, _ = aligned_inputs(g, spec["same"], probe.args, None)
    state["act_info"][0, 0, 1] = -1
    with pytest.raises(ValueError, match="act_info"):
        aligned_inputs(g, spec["cold"], probe.args, state)
    with patch.object(auto, "trajectory_batch", return_value=((state,), {})):
        with pytest.raises(ValueError, match="card IDs"):
            aligned_inputs(g, spec["cold"], probe.args, None)
    g["Steps"][0]["EventCursor"] += 1
    with pytest.raises(ValueError, match="cursor"):
        probe.add(g)
    with pytest.raises(ValueError, match="public_counts"):
        TransferProbe(dict(spec, old=(tiny(5, 1, True), VOCAB, {})), set())
    g = rollout()
    for step in g["Steps"]:
        step["SearchVisits"] = [0] * len(step["Actions"])
    probe.add(g)
    with pytest.raises(ValueError, match="No visited"):
        probe.report()


def test_unseen_uses_both_seats_and_excludes_validation_and_holdout():
    def plan(paths, decks):
        for name, cls, main in (("a", "MAGE", "aaaa"), ("b", "MAGE", "aaab"), ("c", "MAGE", "cccc"),
                                ("d", "ROGUE", "aaaa"), ("e", "MAGE", "eeee")):
            decks[name] = Deck(2, cls, Counter(main), Counter(), Counter())
        return {1: ("a", "d"), 2: ("b", "c"), 10: ("d", "e")}

    with patch("decision_probe_transfer.read_plans", side_effect=plan):
        assert unseen_decks([], {2}) == {"c", "e"}
        with pytest.raises(ValueError, match="training partition"):
            unseen_decks([], {1, 2})

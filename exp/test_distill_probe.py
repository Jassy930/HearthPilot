from copy import deepcopy

import pytest
import torch

from distill_probe import DistillProbe, groups, scores
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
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

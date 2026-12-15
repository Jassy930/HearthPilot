from collections import Counter
from copy import deepcopy
import math

import pytest
import torch

from decision_probe_bindings import compare, inspect_game, perturb, visible_pair
from deck_pool import Deck
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import DECKS, inputs_for
from train_autostone import encode_state, mask_eot_dead_features_row


def token(name, zone, slot, a=0, b=0):
    attrs = [0.] * 44
    if zone == 3:
        attrs[9] = slot / 10
    else:
        attrs[1] = 1.
        attrs[8:10] = [math.log1p(a), math.log1p(b)]
    return dict(CardId=name, Zone=zone, Slot=slot, Attrs=attrs)


def sample():
    g = game()
    g["Turn0Samples"] = []
    step = g["Steps"][0]
    step["State"]["Tokens"] = [token("a", 3, 0), token("b", 3, 1), token("c", 3, 2),
                               token("BE_EVENT_103e", 6, 0, 14, 20), token("BE_EVENT_103e", 7, 0, 10, 11),
                               token("other_unknown", 7, 1, 6, 5)]
    step["Actions"][0]["TargetTokenIdx"] = 6
    step["OppHandIds"] = ["a", "b"]
    g["EventsSeat1"][0]["SourceCardId"] = "BE_EVENT_103"
    return g


def test_bindings_require_visible_sorted_slots_and_absent_opponent():
    for pair in ((0, 0), (0, 3), (1, 3)):
        assert visible_pair(list(map(math.log1p, pair)), [1, 3])
    for pair in ((3, 1), (1, 1), (0, 2), (1, 9), (0, 1.5), (0, 1e-8)):
        assert not visible_pair(list(map(math.log1p, pair)), [1, 3])
    assert visible_pair([math.log(2), 0], [1], two=False)
    assert not visible_pair([0., math.log(2)], [1], two=False)
    g = sample()
    step = g["Steps"][0]
    decks = {name: Deck(2, "MAGE", Counter(a=1, b=1), Counter(), Counter()) for name in ("mine", "other")}
    counts = Counter()
    inspect_game(dict(g, Steps=[step, step]), decks, counts)
    assert counts["opponent_tokens"] == counts["invalid_slots"] == 2
    assert counts["first_pairs"] == 1 and counts["in_hand"] == counts["in_range"] == 2
    before = deepcopy(step)
    visible = perturb(perturb(step, "drop"), "example_slots")
    assert step == before
    assert visible["Actions"][0]["TargetTokenIdx"] == 5
    last = visible["State"]["Tokens"][-1]
    assert last == dict(step["State"]["Tokens"][-1], Slot=0)
    counts.clear()
    inspect_game(dict(g, Steps=[visible], EotSamples=[dict(visible, Actions=[])]), decks, counts)
    assert counts["own_tokens"] == 2 and counts["invalid_slots"] == counts["opponent_tokens"] == 0
    counts.clear()
    inspect_game(dict(g, Steps=[dict(perturb(step, "zero"), OppHandIds=None)]), decks, counts)
    assert counts["opponent_tokens"] == 1
    counts.clear()
    inspect_game(dict(g, Steps=[dict(step, OppHandIds=None)], Turn0Samples=[dict(State=step["State"])]),
                 decks, counts)
    assert counts["unlabeled_pairs"] == counts["opponent_Turn0Samples"] == counts["opponent_games"] == 1
    assert counts["in_hand"] == counts["in_range"] == 0


def test_public_minion_and_own_binding_survive_eot_mask():
    step = sample()["Steps"][0]
    step["State"]["Tokens"].append(token("BE_EVENT_103", 5, 0))
    visible = perturb(perturb(step, "drop"), "example_slots")
    assert visible["State"]["Tokens"][-1]["CardId"] == "BE_EVENT_103"
    row = mask_eot_dead_features_row(encode_state(visible, VOCAB), version=3)
    assert row["tok_ids"][3] == 0 and row["tok_zone"][3] == 6
    assert row["tok_attrs"][3][8:10] == [math.log1p(1), math.log1p(2)]


@pytest.mark.parametrize("card", ["TLC_435e", "TLC_442e", "TLC_900e"])
def test_map_effect_never_uses_the_unselected_entity(card):
    step = sample()["Steps"][0]
    for effect in step["State"]["Tokens"][3:5]:
        effect["CardId"] = card
    visible = perturb(perturb(step, "drop"), "example_slots")
    tokens = visible["State"]["Tokens"]
    assert [t["Zone"] for t in tokens if t["CardId"] == card] == [6]
    assert tokens[3]["Attrs"][8:10] == [math.log(2), 0.]
    assert perturb(step, "swap") == step


@pytest.mark.parametrize("history", ["counts", "public_counts", "recent"])
@torch.no_grad()
def test_binding_diagnostic_is_independent_of_labels_and_exposes_slot_limit(history):
    model = tiny(5, 42, True, action_head="flat", public_history=history).eval()
    g = sample()
    step = g["Steps"][0]
    result = compare(g, [step], "opponent", model, VOCAB, DECKS)
    assert result["drop"]["policy_tv"][0] > 0
    step.update(OppHandIds=[], OppDeckCounts=[], SearchVisits=[0, 0])
    assert compare(g, [step], "opponent", model, VOCAB, DECKS) == result
    # 交换绑定手牌与非绑定手牌并同步指针。EOT v3 已抹除手牌位置，当前网络没有逐卡绑定关系。
    changed = perturb(perturb(step, "drop"), "example_slots")
    g["Steps"] = [changed]
    batch = inputs_for(g, model.config)[0]
    moved = deepcopy(g)
    tokens = moved["Steps"][0]["State"]["Tokens"]
    tokens[0], tokens[2] = token("c", 3, 0), token("a", 3, 2)
    moved["Steps"][0]["Actions"][0]["SourceTokenIdx"] = 3
    other = inputs_for(moved, model.config)[0]
    assert batch["tok_slot"][0, :3].eq(0).all() and other["tok_attrs"][0, :3, 9].eq(0).all()
    assert batch["tok_attrs"][0, 3, 8:10].tolist() == pytest.approx([math.log(2), math.log(3)])
    torch.testing.assert_close(model(batch), model(other), rtol=0, atol=1e-6)

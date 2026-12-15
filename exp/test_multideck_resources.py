from collections import Counter
from copy import deepcopy
import csv
from io import StringIO
import json
from types import SimpleNamespace

import torch

from deck_holdout import independent_pool
from deck_pool import decode_deck
from multideck import deck_tokens
from test_deck_pool import ROOT
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import inputs_for
import train_autostone as auto


def test_real_deck_tokens_roundtrip_including_companions_and_sideboards():
    def decode(stream):
        return {r["id"]: decode_deck(r["code"]) for r in csv.DictReader(stream, delimiter="\t")}

    with (ROOT / "native/hsguru-37.2.2-20261214.tsv").open() as f:
        pool = decode(f)
    codes = json.loads((ROOT / "exp/standard-decks-v3722.json").read_text()).values()
    held = decode(StringIO(independent_pool(pool, codes)))
    decks = [*pool.values(), *held.values()]
    names = sorted({k for d in decks for k in d.main} | {k for d in decks for _, k in d.sideboards})
    vocab = {name: i for i, name in enumerate(names, 1)}
    for deck in decks:
        main, companions, sides = Counter(), Counter(), Counter()
        for i, count, owner, role in deck_tokens(deck, vocab):
            assert role in (1, 2, 3) and (owner == 0) == (role == 1) and i > 0
            card = names[i - 1]
            if role != 3:
                main[card] += count
            if owner:
                entries = companions if role == 2 else sides
                entries[names[owner - 1], card] += count
        assert (main, companions, sides) == (deck.main, deck.companions, deck.sideboards)
    assert max(d.companions.total() for d in decks) > 6


@torch.no_grad()
def test_padded_starting_decks_and_cached_rows_are_isolated():
    model = tiny(5, 42, True, action_head="flat", public_history="recent").eval()
    batch = inputs_for(game(), model.config)[0]
    cards = torch.tensor([[[1, 1, 0, 1], [0, 0, 0, 0]], [[1, 1, 0, 1], [2, 1, 1, 2]]])
    batch.update(start_cards=cards, start_rows=torch.tensor([1, 0]))
    memory, mask = model.encode_starting_decks(cards)
    assert mask.tolist() == [[True, True, False], [True, True, True]]
    expected = model(batch)
    cards[0, 1] = torch.tensor([0, 9, 4, 3])
    changed, same_mask = model.encode_starting_decks(cards)
    assert torch.equal(same_mask, mask) and torch.equal(changed[mask], memory[mask])
    torch.testing.assert_close(model(batch), expected, rtol=0, atol=0)
    batch.pop("start_cards")
    batch.update(start_memory=changed.flip(0), start_mask=mask.flip(0), start_rows=torch.tensor([0, 1]))
    torch.testing.assert_close(model(batch), expected, rtol=0, atol=0)
    batch["start_rows"][0] = 1
    moved = model(batch)
    assert moved["value_logit"][0] != expected["value_logit"][0]
    assert moved["value_logit"][1] == expected["value_logit"][1]


@torch.no_grad()
def test_both_seats_share_a_batch_but_not_hidden_cards_or_future_actions():
    model = tiny(5, 42, True, action_head="flat", public_history="recent").eval()
    g = game()
    g["Steps"].append(dict(deepcopy(g["Steps"][0]), Seat=2))
    g["EventsSeat2"] = [dict(e, IsOwn=1 - e["IsOwn"]) for e in g["EventsSeat1"]]
    mine = ((1, 1, 0, 1), (2, 2, 0, 1))

    def observe(other):
        args = SimpleNamespace(decks={"mine": mine, "other": other}, in_turn_vf_weight=.25, turn0_weight=1.5)
        inputs, _ = auto.trajectory_batch([g], VOCAB, "cpu", args, config=model.config)
        batch = inputs[0]
        assert not auto.PRIVATE_FIELDS.keys() & batch.keys()
        assert batch["start_cards"].size(0) == (1 if other == mine else 2)
        assert batch["event_counts"][0].nonzero().flatten().tolist() == [1]
        return model.forward_game_trajectory(*inputs)

    original = observe(mine)
    g["Steps"][0].update(OppHandIds=["a"], OppDeckCounts=[], ChosenIdx=0)
    g["Steps"][1]["State"]["Tokens"][0]["CardId"] = "c"
    g["EventsSeat2"][0]["EventType"] = 3
    g["EventsSeat1"][0].update(SourceCardId="s", TargetSide=4, TurnStep=9, Delta6=[1.] * 6)
    g["EventsSeat1"][2]["EventType"] = 2
    for other in (mine[:1], mine + ((3, 1, 1, 2),)):
        changed = observe(other)
        assert changed["value_logit"][1] != original["value_logit"][1]
        for key, value in changed.items():
            # 比较己方决策和开局。异宽填充可能改变浮点归约次序。
            torch.testing.assert_close(value[[0, 2]], original[key][[0, 2]])


@torch.no_grad()
def test_mean_resources_preserve_proportions_and_ignore_padding():
    model = tiny(5, 42, True, action_head="flat", public_history="public_counts").eval()
    batch = inputs_for(game(), model.config)[0]

    def observe(ids, counts):
        return model(dict(batch, deck=torch.tensor([ids] * 2, dtype=torch.long),
                          deck_counts=torch.tensor([counts] * 2, dtype=torch.float32)))

    baseline = model(batch)
    # 固定英雄属性等其他列，只改变 OwnDeck，归一化均值不携带绝对总数。
    torch.testing.assert_close(baseline, observe([1, 2], [2, 4]), rtol=0, atol=0)
    torch.testing.assert_close(baseline, observe([2, 0, 1], [2, 7, 1]))
    torch.testing.assert_close(observe([], []), observe([1, 2], [0, 0]))
    for ids, counts in (([2], [2]), ([1, 2], [2, 1]), ([1, 2, 3], [1, 2, 1]), ([3, 2], [1, 2])):
        changed = observe(ids, counts)
        assert changed["value_logit"][0] != baseline["value_logit"][0]
        assert not torch.equal(changed["policy_logits"][0].softmax(0), baseline["policy_logits"][0].softmax(0))

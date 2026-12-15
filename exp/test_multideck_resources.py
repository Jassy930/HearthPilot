from collections import Counter
import csv
from io import StringIO
import json

import torch

from deck_holdout import independent_pool
from deck_pool import decode_deck
from multideck import deck_tokens
from test_deck_pool import ROOT
from test_distill_resume import tiny
from test_train_distill import game
from test_v4 import inputs_for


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

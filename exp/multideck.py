"""离线多牌组策略的本人起始牌表与可见事件摘要。"""

import json

import torch
from torch.nn import functional as F

from deck_pool import decode_deck


def deck_tokens(deck, vocab):
    # 同伴已计入主牌。用带父卡的条目替代普通条目，避免把同一张牌编码两次。
    main = deck.main.copy()
    tokens = []
    for role, entries in ((2, deck.companions), (3, deck.sideboards)):
        for (owner, card), count in entries.items():
            if role == 2:
                main[card] -= count
            tokens.append((vocab[card], count, vocab[owner], role))
    tokens.extend((vocab[card], count, 0, 1) for card, count in main.items() if count)
    if not tokens or any(count < 1 for _, count, _, _ in tokens):
        raise ValueError("Invalid starting deck counts")
    return tuple(sorted(tokens))


def load_decks(directories, vocab):
    decks = {}
    for path in directories:
        plan = json.loads((path / "plan.json").read_text(encoding="utf-8"))
        for entry in plan["Decks"]:
            name = entry["Label"]
            tokens = deck_tokens(decode_deck(entry["Code"]), vocab)
            if decks.setdefault(name, tokens) != tokens:
                raise ValueError(f"Conflicting deck lists for {name}")
    return decks


def add_context(inputs, states, *, defer_log=False):
    batch, history, rows, cursors = inputs
    # 批内相同的本人牌表共享集合编码，索引只用于取行。
    unique = {}
    indices = [unique.setdefault(state["start_cards"], len(unique)) for state in states]
    padded = torch.nn.utils.rnn.pad_sequence([torch.tensor(cards) for cards in unique], batch_first=True)
    batch["start_cards"] = padded.to(rows.device)
    batch["start_rows"] = torch.tensor(indices, device=rows.device)

    kind, own = history["ev_meta"][..., :2].unbind(-1)
    # 忽略选择、交易及准备的私有操作，不读取事件卡牌、目标或未来结果。
    visible = (kind > 0) & (kind != 5) & (kind != 8) & (kind != 10)
    events = F.one_hot(kind + 16 * own, 32) * visible.unsqueeze(-1)
    prefixes = F.pad(events.cumsum(1), (0, 0, 1, 0))
    counts = prefixes[rows, cursors].float()
    batch["event_counts"] = counts if defer_log else counts.log1p()

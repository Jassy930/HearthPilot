"""离线多牌组策略的本人起始牌表与可见事件摘要。"""

from itertools import accumulate
import json

import torch
from torch.nn import functional as F

from deck_pool import decode_deck
from decision_probe_causality import check_cursors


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


def public_kind(kind):
    # 12 包含尚未证实公开的开局触发，且日志顺序可能不同于实际生效顺序。
    return ((kind >= 1) & (kind <= 4)) | (kind == 6) | (kind == 7) | (kind == 9) | (kind == 13)


def require_public_rewind(game, public_history):
    # recent 只按追加顺序取公开前缀。允许保留被撤销回合中已见的爆牌，但不能只凭一侧日志推断重来。
    try:
        if public_history == "recent" and check_cursors(game):
            return {id(row) for key in ("Steps", "EotSamples") for row in game[key]}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Unverified future EventCursor in seed {game['Seed']}") from exc
    raise ValueError(f"Invalid or future EventCursor in seed {game['Seed']}")


def check_public_turns(game, *, public_history=None, samples=None):
    # 原始游标必须同时满足回合边界。不能只检查最后一行，导入的事件序列可能乱序。
    last = {seat: list(accumulate((e["Turn"] if public_kind(e["EventType"]) else 0
                                   for e in game[f"EventsSeat{seat}"]), max, initial=0)) for seat in (1, 2)}
    verified = None
    for key in ("Steps", "EotSamples", "Turn0Samples"):
        for sample in (game if samples is None else samples).get(key, ()) or ():
            turns = last[sample["Seat"]]
            cursor = sample.get("EventCursor", 0)
            if type(cursor) is not int or not 0 <= cursor < len(turns):
                raise ValueError(f"Invalid EventCursor in seed {game['Seed']}, seat {sample['Seat']}")
            if turns[cursor] > sample["State"]["Turn"]:
                if verified is None:
                    verified = require_public_rewind(game, public_history)
                if id(sample) not in verified:
                    raise ValueError(f"Unverified future EventCursor in seed {game['Seed']}")


def public_prefix(meta, visible, rows, cursors):
    """原始游标映射到公开序号，私有事件不能占用窗口或挤掉更早的公开动作。"""
    ranks = F.pad(visible.long().cumsum(1), (1, 0))
    positions = torch.arange(1, meta.size(1) + 1, device=meta.device)
    lookup = torch.zeros_like(ranks).scatter_add_(1, ranks[:, 1:], positions * visible)
    public_cursors = ranks[rows, cursors]
    lengths = public_cursors.clamp_max(256)
    offset = torch.arange(256, device=rows.device)
    indices = (public_cursors - lengths)[:, None] + offset + 1
    indices.masked_fill_(offset >= lengths[:, None], 0)
    indices = lookup[rows[:, None], indices]
    events = F.pad(meta, (0, 0, 1, 0))[rows[:, None], indices]
    events[..., 2:4] = 0
    return events, lengths


def public_summary(meta, lengths, mode):
    """训练和导出均只读事件类型、行动方和回合，不读源卡、目标、步号或变化量。"""
    kind, own, turn = meta[..., 0], meta[..., 1], meta[..., 4]
    visible = public_kind(kind) & (torch.arange(meta.size(1), device=meta.device) < lengths[:, None])
    code = (kind + 16 * own).masked_fill(~visible, 0)
    if mode == "recent":
        # 有效事件从右对齐，槽 0 吸收窗口外的前缀及非公开项。
        rank = visible.long().cumsum(1)
        index = (rank - visible.sum(1, keepdim=True) + 32).clamp_min(0).masked_fill(~visible, 0)
        return code.new_zeros((meta.size(0), 33)).scatter_add_(1, index, code)[:, 1:]
    if mode == "turns":
        turns = turn.masked_fill(~visible, 0)
        age = F.pad(turns, (0, 1)).amax(1, keepdim=True) - turns
        index = 32 * age.clamp_max(7) + code
        counts = code.new_zeros((meta.size(0), 8 * 32)).scatter_add_(1, index, (visible & (age < 8)).long())
        return counts.float().log1p()
    if mode == "decay":
        # 每次结束回合先将上一时刻的记忆减半，再加入本次事件。只统计窗口内的贡献。
        end = code.remainder(16).eq(6)
        age = end.sum(1, keepdim=True) - end.long().cumsum(1)
        weights = (-age.double()).exp2().masked_fill(~visible, 0)
        return weights.new_zeros((meta.size(0), 32)).scatter_add_(1, code, weights).float().log1p()
    raise ValueError(f"Unknown public history mode {mode}")


def add_history(batch, meta, rows, cursors, *, public_history="counts", defer_log=False):
    kind, own = meta[..., :2].unbind(-1)
    # 忽略选择、交易及准备的私有操作，不读取事件卡牌、目标或未来结果。
    if public_history == "counts":
        visible = (kind > 0) & (kind != 5) & (kind != 8) & (kind != 10)
    else:
        visible = public_kind(kind)
        batch["ev_meta"], batch["ev_lengths"] = public_prefix(meta, visible, rows, cursors)
    events = F.one_hot(kind + 16 * own, 32) * visible.unsqueeze(-1)
    prefixes = F.pad(events.cumsum(1), (0, 0, 1, 0))
    counts = prefixes[rows, cursors].float()
    batch["event_counts"] = counts if defer_log else counts.log1p()


def add_context(inputs, states, *, defer_log=False, public_history="counts"):
    batch, history, rows, cursors = inputs
    # 批内相同的本人牌表共享集合编码，索引只用于取行。
    unique = {}
    indices = [unique.setdefault(state["start_cards"], len(unique)) for state in states]
    padded = torch.nn.utils.rnn.pad_sequence([torch.tensor(cards) for cards in unique], batch_first=True)
    batch["start_cards"] = padded.to(rows.device)
    batch["start_rows"] = torch.tensor(indices, device=rows.device)
    add_history(batch, history["ev_meta"], rows, cursors, public_history=public_history, defer_log=defer_log)

"""训练专用监督。候选来自固定公开卡池，牌表真值和后续观测仅进入损失。"""

from copy import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from deck_pool import read_plans


DAMAGE_BOUNDS = (1, 5, 10)
SCALARS = {
    "horizon": ("win_1", "win_2", "win_3", "survival_1", "survival_2", "survival_3"),
    "damage": tuple(f"damage_{turn}_ge_{n}" for turn in range(1, 4) for n in DAMAGE_BOUNDS),
    "board-clear": ("empty_from_2",),
}
TASKS = ("opponent-public", "opponent-privileged", *SCALARS, "resources")


def public_cards():
    data = json.loads((Path(__file__).resolve().parents[1] /
                       "fasterstone/facts/violet-hold-2026-09.json").read_text(encoding="utf-8"))
    # COLLECTIBLE 或同伴。候选不取自训练、验证或留出牌表。
    cards = {row["id"]: dict(row["tags"]) for row in data["cards"] + data["overlay"]["cards"]}
    return {card for card, tags in cards.items() if tags.get(321) or tags.get(4445)}


def card_columns(vocab):
    ids = sorted(vocab[card] for card in public_cards() if card in vocab)
    if not ids:
        raise ValueError("No public collectible cards in vocabulary")
    return {card: i for i, card in enumerate(ids)}


def label_args(args, task, vocab):
    batch_args = copy(args)
    batch_args.training_aux = task
    if task in SCALARS or task == "resources":
        return batch_args
    batch_args.columns = card_columns(vocab)
    if task == "opponent-privileged":
        batch_args.pairs = read_plans([folder / "plan.json" for folder in args.offline_dirs], {})
    return batch_args


def horizon_labels(game, rows):
    """从当前单方回合起算，开局自第 1 回合起算。和棋或截断只用已明确经过的窗口。"""
    starts = np.asarray([max(1, row[7]) for row in rows])[:, None]
    if (starts > max(1, game["Turns"])).any():
        raise ValueError("Prediction state is later than the last recorded turn")
    won = np.asarray([game["Winner"] == row[1] for row in rows], dtype=bool)[:, None]
    ended = game["Turns"] < starts + np.arange(1, 4)
    values = np.concatenate((won & ended, won | ~ended), axis=1).astype(np.int8)
    if game["Winner"] == 0:
        values[np.tile(ended, (1, 2))] = -1
    return values


def damage_labels(game, rows):
    """对方接下来三个行动回合各自结算后的本人净掉血甲。没有完整回合边界时保留未知。"""
    first = {}
    for step in game["Steps"]:
        first.setdefault(step["Turn"], step)
    ends = {e["Turn"] - 1: e for e in game.get("EotSamples") or ()}
    losses = {}
    for turn, end in ends.items():
        start, after = first.get(turn), first.get(turn + 1)
        if (start and after and end["Seat"] == start["Seat"] and end["EventCursor"] == after["EventCursor"]
                and start["EventCursor"] < end["EventCursor"]
                and start.get("OppHp") is not None and end.get("OppHp") is not None):
            # 两个快照都以行动方为主视角。OppHp 是防守方公开生命加护甲，已包括回合切换效果。
            losses[turn] = tuple(int(start["OppHp"] - end["OppHp"] >= n) for n in DAMAGE_BOUNDS)

    targets = np.full((len(rows), 3, len(DAMAGE_BOUNDS)), -1, dtype=np.int8)
    for i, row in enumerate(rows):
        seat, cursor = row[1:3]
        # EOT 已进入下一回合。按实际行动方计次，不能按奇偶推断额外回合或跳过空缺。
        turn = 1 if row[9] == 2 else row[7] + (row[9] == 0)
        k = 0
        while turn in first and k < 3:
            step = first[turn]
            if step["Seat"] != seat:
                if step["EventCursor"] >= cursor and turn in losses:
                    targets[i, k] = losses[turn]
                k += 1
            turn += 1
    return targets.reshape(len(rows), len(SCALARS["damage"]))


def board_clear_labels(game, rows):
    """仅在我方结束时已有至少两个战场占位，预测紧接的对手回合结算后是否空场。"""
    first = {}
    for step in game["Steps"]:
        first.setdefault(step["Turn"], step)
    targets = np.full((len(rows), 1), -1, dtype=np.int8)
    for i, row in enumerate(rows):
        if row[9] != 1:
            continue
        seat, begin, turn = row[1], row[2], row[7]
        start = game["EotSamples"][row[10]]
        # 本座 Zone 4 含地标。只按公开占位计，回手、转移和消灭都会影响结果。
        if sum(t["Zone"] == 4 for t in start["State"]["Tokens"]) < 2:
            continue
        reply, after = first.get(turn), first.get(turn + 1)
        if (not reply or not after or reply["Seat"] == seat or after["Seat"] != seat
                or reply["EventCursor"] != begin):
            continue
        end = after["EventCursor"]
        history = game[f"EventsSeat{seat}"]
        if not 0 <= begin < end <= len(history):
            continue
        # 结算爆牌占用游标，不改变结束动作。缺失结束或额外回合均不外推。
        while end > begin and history[end - 1]["EventType"] == 13:
            end -= 1
        if end == begin:
            continue
        last = history[end - 1]
        if last["EventType"] == 6 and not last["IsOwn"] and last["Turn"] == turn:
            targets[i, 0] = int(not any(t["Zone"] == 4 for t in after["State"]["Tokens"]))
    return targets


def playable_cards(state):
    """采样候选中有可打来源的起始牌，含来源上明确挂载的模块和组装部件。"""
    available, attached = set(), set()
    for action, ids in zip(state["act_info"], state["act_ids"]):
        if action[0] != 0:
            continue
        src = action[1] - 1
        if not 0 <= src < len(state["tok_ids"]) or state["tok_zone"][src] != 3:
            return None
        card = state["tok_ids"][src]
        if not card or (ids[0] and ids[0] != card):
            return None
        available.add(card)
        attached.update((card, child) for child, role in zip(state["tok_comp_ids"][src], state["tok_comp_roles"][src])
                        if role in (1, 2) and child)
    return [int(card in available or (role == 3 and (owner, card) in attached))
            for card, _, owner, role in state["start_cards"]]


def resource_labels(rows):
    """本人下一次新回合首个常规决策。选择界面没有结束回合动作，不能当作无牌可打。"""
    width = max((len(row[0]["start_cards"]) for row in rows), default=0)
    targets = np.full((len(rows), width), -1, dtype=np.int8)
    first = {1: {}, 2: {}}
    for row in rows:
        state, seat, cursor = row[:3]
        turn, kind = row[7], row[9]
        if kind == 0 and turn not in first[seat] and any(a[0] == 5 for a in state["act_info"]):
            first[seat][turn] = cursor, playable_cards(state)
    for i, row in enumerate(rows):
        seat, cursor, turn, kind = row[1], row[2], row[7], row[9]
        # EOT 已切换回合，可遇到同座位的额外回合。开局样本没有事件游标。
        start = 1 if kind == 2 else turn + (kind == 0)
        for future, (end, cards) in first[seat].items():
            if future < start:
                continue
            if cards is not None and (kind == 2 or end > cursor):
                targets[i, :len(cards)] = cards
            break
    return targets


def labels(game, rows, args):
    """-1 表示未知或排除，0/1 表示指定事件未发生/已发生。"""
    if args.training_aux == "horizon":
        return horizon_labels(game, rows)
    if args.training_aux == "damage":
        return damage_labels(game, rows)
    if args.training_aux == "board-clear":
        return board_clear_labels(game, rows)
    if args.training_aux == "resources":
        return resource_labels(rows)
    columns = args.columns
    targets = np.full((len(rows), len(columns)), -1, dtype=np.int8)
    private = args.training_aux == "opponent-privileged"
    if private and args.pairs.get(game["Seed"]) != (game["Primary"], game["Opponent"]):
        raise ValueError(f"Opponent supervision needs the recorded pair for seed {game['Seed']}")
    for seat in (1, 2):
        queries = [(i, row[2]) for i, row in enumerate(rows) if row[1] == seat]
        if not queries:
            continue
        last = max(cursor for _, cursor in queries)
        first_seen = {}
        for i, cursor in queries:
            for card in rows[i][0]["played"]:
                if card in columns:
                    first_seen[card] = min(cursor, first_seen.get(card, cursor))
        if private:
            opponent = args.pairs[game["Seed"]][int(seat == game["Seat"])]
            truth = {card for card, _, _, role in args.decks[opponent] if role in (1, 2)}
            if truth - columns.keys():
                raise ValueError("Opponent main deck contains a card outside the public candidate pool")
        else:
            truth = first_seen.keys()
        positives = [columns[c] for c in truth]
        for i, cursor in queries:
            # 公开标签仅指之后有观测的同座位记录。缺少后续样本时整行跳过。
            if not private and cursor == last:
                continue
            targets[i] = 0
            targets[i, positives] = 1
            targets[i, [columns[c] for c, start in first_seen.items() if start <= cursor]] = -1
    return targets


def make_head(config):
    if config.aux_task in SCALARS:
        width = {"horizon": 7, "damage": 3 * (len(DAMAGE_BOUNDS) + 1)}.get(
            config.aux_task, len(SCALARS[config.aux_task]))
        return nn.Sequential(nn.LayerNorm(2 * config.d_model), nn.Linear(2 * config.d_model, width))
    resources = config.aux_task == "resources"
    width = config.d_model if resources else config.emb_dim
    head = nn.Sequential(nn.LayerNorm(2 * config.d_model), nn.Linear(2 * config.d_model, width + 1))
    # 每局只有少数正例，最后一维是所有候选共享的可学习截距。
    nn.init.constant_(head[-1].bias[-1:], -2.5 if resources else -5.)
    return head


def horizon_logits(scores):
    # 七个互斥结果为窗口 1/2/3 胜、1/2/3 负、三回合内未决。累加保证胜率单调且不超过存活率。
    event = torch.arange(7, device=scores.device)
    stop = torch.arange(1, 4, device=scores.device)[:, None]
    won = event < stop
    lost = (event >= 3) & (event < 3 + stop)
    positive = torch.cat((won, ~lost))
    values = scores.float()[:, None, :]
    return (values.masked_fill(~positive, -torch.inf).logsumexp(-1)
            - values.masked_fill(positive, -torch.inf).logsumexp(-1))


def logits(model, output, args):
    query = model.aux_head(output["state_rep"])
    if model.config.aux_task == "board-clear":
        return query.float()
    if model.config.aux_task == "horizon":
        return horizon_logits(query)
    if model.config.aux_task == "damage":
        # 每个回合在 0、1–4、5–9、10+ 四档上建模，累加得到三个单调的超阈概率。
        bins = query.float().reshape(-1, 3, len(DAMAGE_BOUNDS) + 1)
        above = bins.flip(-1).logcumsumexp(-1).flip(-1)
        return (above[..., 1:] - bins.logcumsumexp(-1)[..., :-1]).flatten(1)
    if model.config.aux_task == "resources":
        keys = output["start_rep"].detach()
        scores = torch.bmm(keys, query[:, :-1, None]).squeeze(-1)
        return (scores / keys.size(-1) ** .5 + query[:, -1:]).float()
    with torch.no_grad():
        ids = torch.tensor(list(args.columns), device=query.device)
        keys = model.embed_card(ids)
    return (F.linear(query[:, :-1], keys) / keys.size(1) ** .5 + query[:, -1:]).float()


def loss(prediction, labels, task):
    valid = labels >= 0
    bce = F.binary_cross_entropy_with_logits(prediction, labels.clamp_min(0).float(), reduction="none")
    if task in SCALARS or task == "resources":
        return (bce * valid).sum() / valid.sum().clamp_min(1)
    # 按一副约 30 张的牌表缩放整行，不改变正负样本相对权重。
    count = valid.any(dim=1).sum()
    return (bce * valid).sum() / (30 * count.clamp_min(1))

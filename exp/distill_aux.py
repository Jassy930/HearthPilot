"""训练专用监督。候选来自固定公开卡池，牌表真值和后续观测仅进入损失。"""

from copy import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from deck_pool import read_plans


SCALARS = {"horizon": ("win_1", "win_2", "win_3", "survival_1", "survival_2", "survival_3")}
TASKS = ("opponent-public", "opponent-privileged", *SCALARS)


def card_columns(vocab):
    data = json.loads((Path(__file__).resolve().parents[1] /
                       "fasterstone/facts/violet-hold-2026-09.json").read_text(encoding="utf-8"))
    # COLLECTIBLE 或同伴。候选不取自训练、验证或留出牌表。
    cards = {row["id"]: dict(row["tags"]) for row in data["cards"] + data["overlay"]["cards"]}
    ids = sorted(vocab[card] for card, tags in cards.items() if card in vocab and (tags.get(321) or tags.get(4445)))
    if not ids:
        raise ValueError("No public collectible cards in vocabulary")
    return {card: i for i, card in enumerate(ids)}


def label_args(args, task, vocab):
    batch_args = copy(args)
    batch_args.training_aux = task
    if task in SCALARS:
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


def labels(game, rows, args):
    """-1 表示未知或排除，0/1 表示指定事件未发生/已发生。"""
    if args.training_aux == "horizon":
        return horizon_labels(game, rows)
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
    if config.aux_task == "horizon":
        return nn.Sequential(nn.LayerNorm(2 * config.d_model), nn.Linear(2 * config.d_model, 7))
    head = nn.Sequential(nn.LayerNorm(2 * config.d_model), nn.Linear(2 * config.d_model, config.emb_dim + 1))
    # 每局只有少数正例，最后一维是所有候选共享的可学习截距。
    nn.init.constant_(head[-1].bias[-1:], -5.)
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


def logits(model, state_rep, args):
    query = model.aux_head(state_rep)
    if model.config.aux_task == "horizon":
        return horizon_logits(query)
    with torch.no_grad():
        ids = torch.tensor(list(args.columns), device=state_rep.device)
        keys = model.embed_card(ids)
    return (F.linear(query[:, :-1], keys) / keys.size(1) ** .5 + query[:, -1:]).float()


def loss(prediction, labels, task):
    valid = labels >= 0
    bce = F.binary_cross_entropy_with_logits(prediction, labels.clamp_min(0).float(), reduction="none")
    if task in SCALARS:
        return (bce * valid).sum() / valid.sum().clamp_min(1)
    # 按一副约 30 张的牌表缩放整行，不改变正负样本相对权重。
    count = valid.any(dim=1).sum()
    return (bce * valid).sum() / (30 * count.clamp_min(1))

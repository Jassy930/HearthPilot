"""用公开手牌预测本回合当前动作之后还会打出哪些卡名。只在已校验的双座位轨迹上离线运行。"""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from decision_probe import read_selected
from decision_probe_causality import check_cursors
from decision_probe_own_deck import amounts
from deck_pool import read_holdout, read_plan, similar_groups
from eval_opponent import paired_gain


HIDDEN = ("UNKNOWN_SECRET", "JAIL_EVENT_100t")
MODELS = (("hand",), ("hand", "start"), ("hand", "start", "stock"),
          ("hand", "pair"), ("hand", "start", "stock", "pair"))


class Candidate(NamedTuple):
    card: str
    offered: frozenset
    hand: tuple
    start: tuple
    stock: tuple
    pair: tuple


def candidates(step, main):
    """只用当前视角。重复卡号按可打副本优先，再取最低费用，不按手牌位置或实体标识打破平局。"""
    state = step["State"]
    tokens = state["Tokens"]
    hero, = (t["Attrs"] for t in tokens if t["Zone"] == 1)
    mana, size = round(10 * hero[11]), round(30 * hero[13])
    known = amounts(state["OwnDeck"])
    playable = set()
    for action in step["Actions"]:
        if action["ActionType"] != 0:
            continue
        i = action["SourceTokenIdx"] - 1
        if (not 0 <= i < len(tokens) or tokens[i]["Zone"] != 3
                or action.get("SourceCardId") != tokens[i]["CardId"]):
            raise ValueError("Invalid hand source")
        playable.add(i)
    copies = defaultdict(list)
    for i, token in enumerate(tokens):
        if token["Zone"] != 3:
            continue
        card, attrs = token["CardId"], token["Attrs"]
        if card and card not in HIDDEN:
            copies[card].append((i not in playable, round(10 * attrs[0]), tuple(attrs[13:18])))
    coin = any(not blocked for blocked, *_ in copies.pop("GAME_005", ()))
    cards = {card: min(options) for card, options in copies.items()}
    offered = frozenset(k for k, (blocked, *_) in cards.items() if not blocked)
    costs = Counter(min(10, cards[k][1]) for k in offered)
    histogram = tuple(costs[i] / 3 for i in range(11))
    for card, (blocked, cost, kind) in cards.items():
        gap = mana - cost
        hand = (1, not blocked, mana / 10, cost / 10, gap < 0, coin, len(copies[card]) > 1,
                hero[14], len(offered) / 5, hero[10] and gap == round(hero[9] * 10), *kind,
                size / 30, size <= 6, *(gap == i for i in range(11)), *histogram)
        start = (main[card] == 0, main[card] >= 2)
        stock = (known[card] > 0, known[card] >= 2, known.total() < size,
                 known[card] + len(copies[card]) > main[card])
        left = [gap - cards[other][1] for other in offered if other != card]
        pair = (0 in left, left.count(0) / 3, any(r >= 0 for r in left), sum(r >= 0 for r in left) / 4,
                coin and -1 in left, 1 in left, 2 in left, hero[10] and round(hero[9] * 10) in left)
        yield Candidate(card, offered, hand, start, stock, pair)


def examples(game, decks, coverage):
    """每回合只取首个常规决策。没有明确结束或后续打出卡名不全时不标负例。"""
    for (seat, _), steps in groupby(game["Steps"], lambda s: (s["Seat"], s["Turn"])):
        coverage["turns"] += 1
        first = next((s for s in steps if any(a["ActionType"] == 5 for a in s["Actions"])), None)
        if not first or len(first["Actions"]) < 2:
            coverage["no_choice"] += 1
            continue
        actions = []
        for step in (first, *steps):
            i = step["ChosenIdx"]
            if type(i) is not int or not 0 <= i < len(step["Actions"]):
                raise ValueError("Invalid chosen action")
            actions.append(step["Actions"][i])
        if actions[-1]["ActionType"] != 5:
            coverage["no_end"] += 1
            continue
        later = {a.get("SourceCardId") for a in actions[1:] if a["ActionType"] == 0}
        if any(not c or c in HIDDEN for c in later):
            coverage["unknown_play"] += 1
            continue
        name = game["Primary" if seat == game["Seat"] else "Opponent"]
        hand = list(candidates(first, decks[name].main))
        coverage["observed" if hand else "empty"] += 1
        coverage["has_follow_up"] += int(any(c.card in later for c in hand))
        for c in hand:
            yield name, c, c.card in later


def design(rows, fields):
    return torch.tensor([sum((getattr(c, f) for f in fields), ()) for _, c, _ in rows], dtype=torch.float32)


def fit(rows, fields):
    x = design(rows, fields)
    y = torch.tensor([label for _, _, label in rows], dtype=torch.float32)
    w = torch.zeros(x.size(1), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=48, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ w, y) + .0005 * w[1:].square().sum()
        loss.backward()
        return loss

    opt.step(step)
    return w.detach()


def metrics(rows, models):
    if not rows:
        return dict(rows=0)
    seeds, cluster = np.unique([s for s, _, _ in rows], return_inverse=True)
    y = np.array([label for _, _, label in rows], dtype=float)
    out = dict(rows=len(rows), positives=int(y.sum()), seeds=len(seeds))
    errors = {}
    for fields, w in models.items():
        z = (design(rows, fields) @ w).double().numpy()
        p = 1 / (1 + np.exp(-z))
        bins = np.minimum((p * 10).astype(int), 9)
        loss = np.logaddexp(0, z) - y * z
        name = "+".join(fields)
        errors[name] = loss
        out[name] = dict(nll=loss.mean(), brier=np.square(p - y).mean(),
                         ece10=np.abs(np.bincount(bins, weights=p - y)).sum() / len(rows))
    for fields in MODELS[1:]:
        before, after = "+".join(fields[:-1]), "+".join(fields)
        out[f"nll_delta_{after}"] = paired_gain(errors[after] - errors[before], cluster)
    return out


def evaluate(directories, held):
    decks, pairs, plans = {}, {}, {}
    for root in directories:
        plan = read_plan(root / "plan.json", decks)
        if pairs.keys() & plan.keys():
            raise ValueError("Overlapping seed ranges")
        pairs.update(plan)
        plans[root] = plan
    train = {s for s in pairs if s % 10 and s not in held}
    if held - pairs.keys() or not train or not pairs.keys() - train - held:
        raise ValueError("Expected disjoint training and validation plus optional holdout seeds")
    groups = similar_groups(decks)
    seen = {groups[name] for s in train for name in pairs[s]}
    coverage = Counter()
    splits = defaultdict(list)
    for root, plan in plans.items():
        for g in read_selected(root, plan, set(plan)):
            check_cursors(g)
            seed = g["Seed"]
            for name, c, label in examples(g, decks, coverage):
                part = "train" if seed in train else "validation"
                if seed in held:
                    part = "held_seen" if groups[name] in seen else "held_new"
                splits[part].append((seed, c, label))
    rows = splits.pop("train", [])
    if not rows or not splits["validation"]:
        raise ValueError("No labeled candidates for training or validation")
    offered = defaultdict(set)
    for _, c, _ in rows:
        if c.card in c.offered:
            offered[c.card].update(c.offered)
    # 两个卡号在训练中都曾可打，但未同时可打。仅用于分层，不进入回归。
    splits["held_new_pair"] = [
        row for row in splits["held_new"] if (c := row[1]).card in c.offered and c.card in offered
        and any(k in offered and k not in offered[c.card] for k in c.offered)]
    models = {fields: fit(rows, fields) for fields in MODELS}
    return dict(coverage=coverage, train=dict(rows=len(rows), positives=sum(y for _, _, y in rows),
                                              seeds=len(train), groups=len(seen)),
                **{part: metrics(rows, models) for part, rows in splits.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--holdout-seeds", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.offline_dirs, read_holdout(args.holdout_seeds)), allow_nan=False))

"""仅用公开前缀学习对手在接下来两次结束回合前首次展示的可收集卡和同伴。"""

import argparse
from collections import defaultdict
from functools import partial
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from deck_pool import read_holdout
from eval_opponent import deck_exposure, paired_gain, read_data, training_seeds
from opponent_posterior import public_views


class Window(NamedTuple):
    hero: str
    turns: int
    shown: frozenset
    future: frozenset | None


def windows(game, cards):
    by_seat = {1: {}, 2: {}}
    for seat, view in public_views(game, frozen_plays=True):
        by_seat[seat][view.turns] = view
    for seat, views in by_seat.items():
        for t in (1, 3):
            if t not in views:
                continue
            shown = frozenset(dict(views[t].played))
            # 无目标时刻的同座决策不能视为对方没有出新牌。
            future = None
            if t + 2 in views:
                future = (frozenset(dict(views[t + 2].played)) - shown) & cards
            yield seat, Window(views[t].hero, t, shown, future)


class Rates:
    """同职业、同阶段的卡名频率及已展示单卡条件频率。训练不接收排表标签。"""

    def __init__(self, rows):
        self.cards = sorted(set().union(*(row.future for row in rows)))
        index = {c: i for i, c in enumerate(self.cards)}
        positive = np.zeros((len(rows), len(index)), dtype=bool)
        available = np.ones_like(positive)
        by_card = defaultdict(list)
        for i, row in enumerate(rows):
            for c in row.shown:
                by_card[c].append(i)
                if c in index:
                    available[i, index[c]] = False
            for c in row.future:
                positive[i, index[c]] = True
        # 已展示的卡不再有首次展示机会，不能计入该卡的分母。
        self.prior = positive.sum(0) / available.sum(0)
        self.conditional = {c: (positive[ix].sum(0) + 20 * self.prior) / (available[ix].sum(0) + 20)
                            for c, ix in by_card.items()}

    def predict(self, shown, cards):
        def update(names):
            evidence = [self.conditional[c] for c in sorted(names) if c in self.conditional]
            return np.mean(evidence, axis=0) if evidence else self.prior

        # 硬币等不可收藏牌也能反映先后手与出牌节奏。三组排除相同的已公开目标。
        allowed = np.array([c not in shown for c in self.cards], dtype=bool)
        return dict(prior=self.prior * allowed, noncollectible=update(shown - cards) * allowed,
                    public=update(shown) * allowed)


def fit(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.future is not None:
            groups[row.hero, row.turns].append(row)
    return {key: Rates(part) for key, part in groups.items()}


def score(model, row, cards):
    probs = model.predict(row.shown, cards)
    truth = np.array([c in row.future for c in model.cards], dtype=bool)
    outside = len(row.future) - int(truth.sum())

    def metrics(p):
        best = float(p.max(initial=0))
        hit = best > 0 and truth[p.argmax()]
        return np.square(p - truth).sum() + outside, best, hit

    return len(row.future), outside, {name: metrics(p) for name, p in probs.items()}


def summarize(rows):
    complete = [(s, value) for s, value in rows if value is not None]
    report = dict(rows=len(rows), complete=len(complete), censored=len(rows) - len(complete))
    if not complete:
        return report
    seeds, cluster = np.unique([s for s, _ in complete], return_inverse=True)
    targets, outside, scores = zip(*(value for _, value in complete))
    report.update(seeds=len(seeds), new_names=np.mean(targets), outside_pool=np.mean(outside))
    losses = {}
    for name in scores[0]:
        loss, confidence, hit = np.array([s[name] for s in scores]).T
        bins = np.minimum((confidence * 10).astype(int), 9)
        ece = np.abs(np.bincount(bins, weights=confidence - hit)).sum() / len(loss)
        report[name] = dict(brier_sum=loss.mean(), top1=hit.mean(), confidence=confidence.mean(), ece10=ece)
        losses[name] = loss
    for name in ("prior", "noncollectible"):
        report[f"gain_over_{name}"] = paired_gain(losses[name] - losses["public"], cluster)
    return report


def evaluate(decks, pairs, samples, held, cards):
    seeds = training_seeds(pairs, held)
    training = [row for seed, _, row in samples if seed in seeds]
    rates = fit(training)
    empty = Rates([])
    levels = deck_exposure(decks, pairs, seeds)[0]
    parts = defaultdict(list)
    for seed, label, row in samples:
        if seed in seeds:
            continue
        model = rates.get((row.hero, row.turns), empty)
        result = None if row.future is None else score(model, row, cards)
        split = levels[label] if seed in held else "validation"
        parts[split, row.turns].append((seed, result))
    metrics = defaultdict(dict)
    for (split, turns), rows in parts.items():
        metrics[split][turns] = summarize(rows)
    return dict(train_games=2 * len(seeds), train_windows=len(training),
                train_censored=sum(r.future is None for r in training), metrics=metrics)


if __name__ == "__main__":
    from distill_aux import public_cards

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--holdout-seeds", type=Path, required=True)
    args = parser.parse_args()
    cards = public_cards()
    data = read_data(args.offline_dirs, partial(windows, cards=cards))
    print(json.dumps(evaluate(*data, read_holdout(args.holdout_seeds), cards), allow_nan=False, indent=2))

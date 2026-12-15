"""用本人视角的公开前缀估计对手起始构筑。候选仅由训练局的排表生成。"""

from collections import Counter, defaultdict
from itertools import product
import math
from typing import NamedTuple

import numpy as np

from deck_pool import similar_groups


# AutoTurn0State 的 Dense128[127] 是对手 BaseClass / 14，局中职业可能改变。
HEROES = dict(enumerate("DEATHKNIGHT DRUID HUNTER MAGE PALADIN PRIEST ROGUE SHAMAN WARLOCK WARRIOR".split(), 1))
HEROES[14] = "DEMONHUNTER"
ACTIONS = (1, 2, 3, 4, 7, 9)  # 出牌、随从攻击、英雄攻击、英雄技能、古神、地标
VISIBLE = (*ACTIONS, 6)
TURNS = (1, 3, 5)
OTHER_PRIOR = .1


class PublicView(NamedTuple):
    hero: str
    turns: int
    played: tuple
    actions: tuple


def public_views(game, *, frozen_plays=False):
    """每座位在开局以及对手结束指定回合后的首次决策各取一次，不读对面视角。"""
    heroes = {}
    for opening in game["Turn0Samples"]:
        seat = opening["Seat"]
        value = opening["State"]["Dense128"][127] * 14
        if seat not in (1, 2) or seat in heroes or round(value) not in HEROES or abs(round(value) - value) > .001:
            raise ValueError("Invalid public opening class or seat")
        heroes[seat] = HEROES[round(value)]
        yield seat, PublicView(heroes[seat], 0, (), (0,) * len(ACTIONS))
    if len(heroes) != 2:
        raise ValueError("Missing opening")
    counts = {1: Counter(), 2: Counter()}
    names = {1: Counter(), 2: Counter()}
    cursors = {1: 0, 2: 0}
    for step in game["Steps"]:
        seat, end = step["Seat"], step["EventCursor"]
        if seat not in cursors or type(end) is not int:
            raise ValueError("Invalid decision seat or cursor")
        history = game[f"EventsSeat{seat}"]
        if not cursors[seat] <= end <= len(history):
            raise ValueError("Invalid event cursor")
        events = counts[seat]
        before = events[6]
        for event in history[cursors[seat]:end]:
            if not event["IsOwn"] and event["EventType"] in VISIBLE:
                events[event["EventType"]] += 1
                if frozen_plays and event["EventType"] == 1:
                    name = event["SourceCardId"]
                    if name and name not in ("UNKNOWN_SECRET", "JAIL_EVENT_100t"):
                        names[seat][name] += 1
        cursors[seat] = end
        if events[6] != before and events[6] in TURNS:
            # 本座只累计对手出牌时可见的牌名，同一张牌回手重打会再次计数。
            played = tuple(sorted((c["Id"], c["Count"]) for c in step["State"]["OppPlayed"]))
            if any(not card or type(n) is not int or n < 1 for card, n in played):
                raise ValueError("Invalid publicly played cards")
            if frozen_plays and played != tuple(sorted(names[seat].items())):
                raise ValueError("Opponent plays differ from the visible event prefix")
            yield seat, PublicView(heroes[seat], events[6], played, tuple(min(events[a], 5) for a in ACTIONS))


class Candidates:
    def __init__(self, rows):
        decks = {deck.key(): deck for view, deck in rows if not view.turns}
        self.decks = sorted(decks.values(), key=lambda d: (sorted(d.main.items()), sorted(d.sideboards.items())))
        self.index = {d.key(): i for i, d in enumerate(self.decks)}
        n = len(self.decks)
        # 排表中每个位置交换两次座次，只计一次先验。每套加一个伪计数。
        freq = np.ones(n)
        hist = {t: np.zeros((n, len(ACTIONS), 6)) for t in TURNS}
        self.observed = {t: [set(d.main) for d in self.decks] for t in TURNS}
        for view, deck in rows:
            i = self.index[deck.key()]
            if view.turns:
                hist[view.turns][i, range(len(ACTIONS)), view.actions] += 1
                self.observed[view.turns][i].update(card for card, _ in view.played)
            else:
                freq[i] += .5
        self.prior = np.log(freq / freq.sum())
        self.actions = {}
        for t, counts in hist.items():
            pooled = counts.sum(axis=0) + 1
            pooled /= pooled.sum(axis=1, keepdims=True)
            smooth = counts + 20 * pooled
            self.actions[t] = np.log(smooth / smooth.sum(axis=2, keepdims=True))

    def evidence(self, view):
        play = np.zeros(len(self.decks))
        missing = np.zeros(len(self.decks), dtype=int)
        for i, deck in enumerate(self.decks):
            # 沿用 DeckInference 的表外噪声，按实际构筑张数归一，重复出牌逐次扣减。
            scale = .9 * 30 / deck.main.total()
            for card, n in view.played:
                copies = deck.main[card]
                missing[i] += max(0, n - copies)
                for k in range(n):
                    play[i] += math.log(.1 + scale * max(0, copies - k))
        action = (self.actions[view.turns][:, range(len(ACTIONS)), view.actions].sum(axis=1)
                  if view.turns else np.zeros_like(play))
        return play, action, np.minimum(2, missing)

    def unexplained(self, view):
        # 硬币、衍生牌与回手重打会增加出牌次数。只数同一阶段训练局也未展示过的不同牌名。
        names = {card for card, _ in view.played}
        return np.array([min(2, len(names - seen)) for seen in self.observed[view.turns]])


def fit(rows):
    by_class = defaultdict(list)
    for view, target in rows:
        if target.hero_class != view.hero:
            raise ValueError("Public class does not match training target")
        by_class[view.hero].append((view, target))
    return {hero: Candidates(group) for hero, group in by_class.items()}


def monotone_rates(hist):
    """已知与模拟未知一一配对。合并小样本中未知概率倒挂的相邻箱。"""
    known, novel = hist
    mass = OTHER_PRIOR * novel
    total = mass + (1 - OTHER_PRIOR) * known
    rates = mass / total
    # 移除真组只会增加缺牌数，因此首箱不高于先验、末箱不低于先验，至多一对倒挂。
    for i in (0, 1):
        if rates[i] > rates[i + 1]:
            pair = slice(i, i + 2)
            rates[pair] = mass[pair].sum() / total[pair].sum()
    return rates.tolist()


def calibrate(pools, rows):
    """在训练内部预留的种子上校准。移除真牌表所属的整个近似组模拟未知构筑。"""
    grid = np.array(list(product((0., .25, .5, .75, 1., 1.25, 1.5), repeat=2)))
    losses = np.zeros(len(grid))
    counts = {t: np.ones((2, 3)) for t in TURNS}
    observed = {t: np.ones((2, 3)) for t in TURNS}
    groups = {hero: similar_groups(dict(enumerate(pool.decks))) for hero, pool in pools.items()}
    examples = 0
    for view, target in rows:
        pool = pools.get(view.hero)
        if not view.turns or pool is None or target.key() not in pool.index:
            continue
        truth = pool.index[target.key()]
        play, action, miss = pool.evidence(view)
        logits = pool.prior + grid @ np.stack((play, action))
        losses += np.logaddexp.reduce(logits, axis=1) - logits[:, truth]
        examples += 1
        group = groups[view.hero]
        rest = [i for i in group if group[i] != group[truth]]
        if view.played and rest:
            for bins, errors in ((counts, miss), (observed, pool.unexplained(view))):
                bins[view.turns][0, errors.min()] += 1
                bins[view.turns][1, errors[rest].min()] += 1
    if not examples:
        raise ValueError("No known calibration decisions")
    weights = {}
    for name, mask in (("plays", grid[:, 1] == 0), ("actions", grid[:, 0] == 0), ("joint", True)):
        weights[name] = grid[np.argmin(np.where(mask, losses, np.inf))].tolist()
    other = {}
    for t, hist in counts.items():
        known, novel = hist / hist.sum(axis=1, keepdims=True)
        other[t] = (OTHER_PRIOR * novel / ((1 - OTHER_PRIOR) * known + OTHER_PRIOR * novel)).tolist()
    return dict(examples=examples, weights=weights, other=other,
                observed_other={t: monotone_rates(hist) for t, hist in observed.items()},
                observed_counts={t: (hist - 1).astype(int).tolist() for t, hist in observed.items()},
                miss_counts={t: (hist - 1).astype(int).tolist() for t, hist in counts.items()})


def predict(pools, calibration, view):
    """仅接收公开特征。返回构筑列表和各对照的分布，最后一项总是未知构筑。"""
    weights = dict(prior=(0., 0.), raw=(1., 1.), **calibration["weights"])
    weights["observed"] = weights["joint"]
    pool = pools.get(view.hero)
    if pool is None:
        return [], {name: np.ones(1) for name in weights}
    play, action, miss = pool.evidence(view)
    result = {}
    for name, (a, b) in weights.items():
        other = OTHER_PRIOR
        if name in ("plays", "joint") and view.played:
            other = calibration["other"][view.turns][miss.min()]
        if name == "observed" and view.played:
            other = calibration["observed_other"][view.turns][pool.unexplained(view).min()]
        logits = pool.prior + a * play + b * action
        p = np.exp(logits - logits.max())
        result[name] = np.append((1 - other) * p / p.sum(), other)
    return pool.decks, result

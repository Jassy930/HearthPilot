"""从成对轨迹离线评估对手构筑，决策输入与排表监督分开生成。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from check_matchups import offline_rollout_shards, read_shard
from deck_pool import read_holdout, read_plan, similar_groups
from opponent_posterior import OTHER_PRIOR, calibrate, fit, predict, public_views


def read_data(directories, extract=public_views):
    decks, pairs, samples = {}, {}, []
    for directory in directories:
        plan = read_plan(directory / "plan.json", decks)
        if pairs.keys() & plan.keys():
            raise ValueError("Overlapping plans")
        pairs.update(plan)
        seen = set()
        for path in offline_rollout_shards(directory):
            if not path.name.startswith("rollout-"):
                continue
            for line in read_shard(path):
                game = json.loads(line)
                seed, seat = game["Seed"], game["Seat"]
                if (any(type(i) is not int for i in (seed, seat, game["GroupId"], game["Winner"]))
                        or seed not in plan or seat not in (1, 2) or (seed, seat) in seen or game["GroupId"] != 0
                        or game.get("Error") or game["Winner"] not in (0, 1, 2) or not game["Steps"]
                        or (game["Primary"], game["Opponent"]) != plan[seed]):
                    raise ValueError(f"Invalid or duplicate rollout {seed}/{seat}")
                seen.add((seed, seat))
                for observer, view in extract(game):
                    # Seat 指排表第一套的持有者。目标与特征只在此处按座位关联。
                    label = plan[seed][int(observer == seat)]
                    if view.hero != decks[label].hero_class:
                        raise ValueError(f"Opponent class mismatch at {seed}/{seat}/{observer}")
                    samples.append((seed, label, view))
        if len(seen) != 2 * len(plan):
            raise ValueError(f"Incomplete rollouts for {directory}")
    return decks, pairs, samples


def training_seeds(pairs, held):
    if held - pairs.keys():
        raise ValueError("Missing held-out seeds")
    seeds = {s for s in pairs if s % 10 and s not in held}
    if not seeds or not (pairs.keys() - seeds - held):
        raise ValueError("Need training and validation seeds")
    return seeds


def train(decks, pairs, samples, held):
    seeds = training_seeds(pairs, held)
    inner = {s for s in seeds if s % 10 == 1}

    def supervised(subset):
        return ((view, decks[label]) for seed, label, view in samples if seed in subset)

    calibration = calibrate(fit(supervised(seeds - inner)), supervised(inner))
    pools = fit(supervised(seeds))
    return pools, calibration, seeds


def card_error(candidates, distributions, view, target):
    """仅对尚未公开的主牌计算是否在表中的 Brier 分数之和，未知构筑回退到职业先验。"""
    visible = dict(view.played).keys()
    truth = target.main.keys() - visible
    cards = sorted(set().union(*(d.main.keys() for d in candidates)) - visible)
    if not cards:
        return dict.fromkeys(distributions, len(truth))
    matrix = np.array([[c in d.main for c in cards] for d in candidates], dtype=float)
    expected = np.array([c in truth for c in cards])
    prior = distributions["prior"][:-1] / (1 - OTHER_PRIOR)
    # 训练池外的卡预测为零，真值存在时同样计错。
    return {name: np.square((p[:-1] + p[-1] * prior) @ matrix - expected).sum() + len(truth.difference(cards))
            for name, p in distributions.items()}


def card_limits(candidates, view, target):
    """只作事后分层。实际主牌身份不参与预测，已打出同名牌也未必来自起始构筑。"""
    visible = dict(view.played).keys()
    shown = target.main.keys() & visible
    lists = [set(d.main) for d in candidates]
    compatible = any(shown <= cards for cards in lists)
    # 当前未知项同样回退到已知牌表的混合。所有候选一致时无法改变这些卡的边际概率。
    absent = target.main.keys() - visible - set().union(*lists)
    fixed = set.intersection(*lists) - visible - target.main.keys() if lists else set()
    return compatible, len(absent), len(fixed)


def paired_gain(gains, cluster):
    mean = float(gains.mean())
    # 同种子的换座局和两个方向相关。保留按样本加权的均值，按种子计算聚类标准误。
    sums = np.bincount(cluster, weights=gains - mean)
    n = len(sums)
    if n < 2:
        return dict(mean=mean, ci95=None)
    half = 1.96 * np.sqrt(n / (n - 1) * (sums @ sums)) / len(gains)
    return dict(mean=mean, ci95=[mean - half, mean + half])


def summarize(rows):
    seeds, cluster = np.unique([s for s, _, _ in rows], return_inverse=True)
    values = {name: np.array([scores[name] for _, scores, _ in rows]).T for name in rows[0][1]}
    result = dict(rows=len(rows), seeds=len(seeds))
    for name, (loss, hit, confidence, other, cards) in values.items():
        bins = np.minimum((confidence * 10).astype(int), 9)
        ece = np.abs(np.bincount(bins, weights=confidence - hit)).sum() / len(rows)
        result[name] = dict(nll=loss.mean(), top1=hit.mean(), ece=ece, p_other=other.mean(),
                            flag_other=(other >= .5).mean(), card_error=cards.mean())
    for base in ("prior", "plays"):
        result[f"gain_over_{base}"] = {
            key: paired_gain(values[base][i] - values["joint"][i], cluster) for i, key in ((0, "nll"), (4, "cards"))}
    result["observed_gain_over_joint"] = {
        key: paired_gain(values["joint"][i] - values["observed"][i], cluster) for i, key in ((0, "nll"), (4, "cards"))}
    compatible, absent, fixed = np.array([limits for _, _, limits in rows]).T
    limits = result["card_limits"] = dict(outside_pool=absent.mean(), forced_present=fixed.mean(),
                                          brier_floor=(absent + fixed).mean())
    for name, mask in (("compatible", compatible == 1), ("incompatible", compatible == 0)):
        part = limits[name] = dict(rows=int(mask.sum()))
        if part["rows"]:
            _, index = np.unique(cluster[mask], return_inverse=True)
            delta = values["joint"][0, mask] - values["observed"][0, mask]
            part["observed_nll_gain"] = paired_gain(delta, index)
    return result


def deck_exposure(decks, pairs, seeds):
    labels = [label for s in seeds for label in pairs[s]]
    freq = Counter(decks[name].key() for name in labels)
    groups = similar_groups(decks)
    known_groups = {groups[name] for name in labels}
    archetypes = {name: name.rsplit(" #", 1)[0] for name in decks}
    known_archetypes = {archetypes[name] for name in labels}
    levels = {}
    for label, deck in decks.items():
        if deck.key() in freq:
            levels[label] = "held_seen"
        elif groups[label] in known_groups:
            levels[label] = "held_variant"
        else:
            levels[label] = "held_new_group" if archetypes[label] in known_archetypes else "held_new_archetype"
    return levels, freq, len(known_groups), len(known_archetypes)


def evaluate(decks, pairs, samples, held):
    pools, calibration, seeds = train(decks, pairs, samples, held)
    levels, freq, groups, archetypes = deck_exposure(decks, pairs, seeds)
    by_split = defaultdict(list)
    for seed, label, view in samples:
        if seed in seeds:
            continue
        candidates, distributions = predict(pools, calibration, view)
        target = decks[label]
        key = target.key()
        idx = pools[view.hero].index.get(key, len(candidates)) if candidates else 0
        errors = card_error(candidates, distributions, view, target)
        scores = {name: (-np.log(p[idx]), p.argmax() == idx, p.max(), p[-1], errors[name])
                  for name, p in distributions.items()}
        row = seed, scores, card_limits(candidates, view, target)
        if seed in held:
            split = levels[label]
            by_split["held", view.turns].append(row)
        else:
            split = "validation"
            if 0 < freq[key] < 30:
                by_split["rare", view.turns].append(row)
        by_split[split, view.turns].append(row)

    metrics = defaultdict(dict)
    for (split, turns), rows in by_split.items():
        metrics[split][turns] = summarize(rows)
    return dict(train_games=2 * len(seeds), validation_games=2 * (len(pairs) - len(held) - len(seeds)),
                held_games=2 * len(held), train_decks=len(freq), train_groups=groups,
                train_archetypes=archetypes, rare_decks=sum(n < 30 for n in freq.values()),
                calibration_seeds=sum(s % 10 == 1 for s in seeds), other_prior=OTHER_PRIOR,
                calibration=calibration, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--holdout-seeds", type=Path, required=True)
    args = parser.parse_args()
    held = read_holdout(args.holdout_seeds)
    print(json.dumps(evaluate(*read_data(args.offline_dirs), held), allow_nan=False, indent=2))

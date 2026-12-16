"""同一固定搜索排表的多次训练复验。每个对战种子的四局和全部训练重复只计一个簇。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import stdev

from deck_pool import read_holdout, read_plan, read_plans
from duel_generalization import read_run
from duel_report import (check_paired_inputs, checked_population, exposure, exposure_levels, full_population,
                         paired_rates, population, training_pairs)


def shared_groups(plan, decks, train, expanded, validation, mean):
    def compare(seeds):
        cur = {s: mean["candidate"][s] for s in seeds}
        ref = {s: mean["base"][s] for s in seeds}
        return dict(candidate_winrate=sum(cur.values()) / (4 * len(cur)), **paired_rates(cur, ref))

    result = {}
    for level, keys in exposure_levels(decks).items():
        before, after = exposure(train, keys)[0], exposure(expanded, keys)[0]
        groups = defaultdict(list)
        for s, pair in plan.items():
            groups[before(*pair) + "->" + after(*pair)].append(s)
        result[level] = {name: compare(seeds) for name, seeds in sorted(groups.items())}
        if level == "exact":
            # 普通验证可能参与选模，排除大小两个前缀验证集中的反向配对和牌表别名。
            seen = {frozenset((keys[a], keys[b])) for a, b in validation}
            strict = [s for s in groups["new_pair->new_pair"] if frozenset(keys[d] for d in plan[s]) not in seen]
            result["new_pair_no_validation"] = compare(strict) if strict else dict(seeds=0)
    return result


def run(training, pair, opponent, conditions, holdout_seeds=None, additional_training=None, expanded_holdout_seeds=None):
    runs = [(int(seed), Path(base), Path(candidate)) for seed, base, candidate in pair]
    if len(runs) < (1 if additional_training else 2) or len({s for s, _, _ in runs}) != len(runs):
        raise ValueError("Expected multiple distinct training seeds")
    folders = [d.resolve() for _, a, b in runs for d in (a, b)]
    if len(set(folders)) != len(folders):
        raise ValueError("Reused evaluation directory")
    first, decks = folders[0], {}
    plan = read_plan(first / "plan.json", decks)
    held = read_holdout(holdout_seeds)
    train = training_pairs(training, decks, plan, held, directory=first)
    if held:
        checked_population(first, training, held, decks)
    expanded = train
    if additional_training:
        paths = [*training, *additional_training]
        all_held = read_holdout(expanded_holdout_seeds)
        if bool(held) != bool(all_held) or (held and held != all_held.intersection(read_plans(training, decks))):
            raise ValueError("Different holdout on the common prefix")
        expanded = training_pairs(paths, decks, plan, all_held, directory=first)
        if len(expanded) == len(train):
            raise ValueError("No additional training pairs")
        if held:
            checked_population(first, paths, all_held, decks)
        elif full_population(paths) != (population(first) or full_population([first / "plan.json"])):
            raise ValueError("Different training and duel population")
        validation = [p for s, p in read_plans(paths, decks).items() if not s % 10 and s not in all_held]
    elif expanded_holdout_seeds:
        raise ValueError("--expanded-holdout-seeds needs --additional-training")
    for folder in folders[1:]:
        check_paired_inputs(first / "plan.json", folder)

    initiative, results = {}, {}
    totals = dict(base=Counter(), candidate=Counter())
    games = 4 * len(plan)
    for seed, base, candidate in runs:
        scores, row = {}, {}
        for side, folder in (("base", base), ("candidate", candidate)):
            wins, draws = read_run(folder, plan, train if side == "base" else expanded, decks, initiative)
            scores[side] = {s: wins[s, 0] + wins[s, 1] for s in plan}
            totals[side].update(scores[side])
            w, d = sum(wins.values()), sum(draws.values())
            row[side] = dict(wins=w, draws=d, losses=games - w - d, winrate=w / games,
                             first_deck_winrate=sum(wins[s, 0] for s in plan) / (games / 2),
                             second_deck_winrate=sum(wins[s, 1] for s in plan) / (games / 2))
        results[str(seed)] = dict(**row, **paired_rates(scores["candidate"], scores["base"]))

    # paired_rates 的单位为四局中的胜场数，在同一对战种子内先对训练重复取平均。
    mean = {side: {s: counts[s] / len(runs) for s in plan} for side, counts in totals.items()}
    result = dict(declared_opponent=opponent, declared_conditions=conditions, search="fixed",
                  games_per_model=games, by_declared_training_seed=results,
                  training_sd=stdev(row["delta"] for row in results.values()) if len(runs) > 1 else None,
                  candidate_winrate=sum(mean["candidate"].values()) / games,
                  **paired_rates(mean["candidate"], mean["base"]))
    if additional_training:
        result.update(training_seeds=dict(base=len(train), candidate=len(expanded)),
                      shared_groups=shared_groups(plan, decks, train, expanded, validation, mean))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True, help="完整训练排表 plan.json")
    parser.add_argument("--holdout-seeds", type=Path, help="如训练排除了构筑留出，传同一份种子表")
    parser.add_argument("--additional-training", type=Path, nargs="+", help="扩量对照仅传候选追加的排表，允许一组训练种子")
    parser.add_argument("--expanded-holdout-seeds", type=Path, help="扩量后完整留出种子表")
    parser.add_argument("--opponent", required=True, help="共同对手，须核对运行记录")
    parser.add_argument("--conditions", required=True, help="共同引擎、搜索与服务条件，须核对运行记录")
    parser.add_argument("--pair", nargs=3, action="append", required=True, metavar=("SEED", "BASE", "CANDIDATE"),
                        help="声明训练种子并给出两批完整四局目录，每组传一次")
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False, allow_nan=False, indent=2))

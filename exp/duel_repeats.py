"""同一固定搜索排表的多次训练复验。每个对战种子的四局和全部训练重复只计一个簇。"""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import stdev

from deck_pool import read_holdout, read_plan
from duel_generalization import read_run
from duel_report import check_paired_inputs, checked_population, paired_rates, training_pairs


def run(training, pair, opponent, conditions, holdout_seeds=None):
    runs = [(int(seed), Path(base), Path(candidate)) for seed, base, candidate in pair]
    if len(runs) < 2 or len({s for s, _, _ in runs}) != len(runs):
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
    for folder in folders[1:]:
        check_paired_inputs(first / "plan.json", folder)

    initiative, results = {}, {}
    totals = dict(base=Counter(), candidate=Counter())
    games = 4 * len(plan)
    for seed, base, candidate in runs:
        scores, row = {}, {}
        for side, folder in (("base", base), ("candidate", candidate)):
            wins, draws = read_run(folder, plan, train, decks, initiative)
            scores[side] = {s: wins[s, 0] + wins[s, 1] for s in plan}
            totals[side].update(scores[side])
            w, d = sum(wins.values()), sum(draws.values())
            row[side] = dict(wins=w, draws=d, losses=games - w - d, winrate=w / games,
                             first_deck_winrate=sum(wins[s, 0] for s in plan) / (games / 2),
                             second_deck_winrate=sum(wins[s, 1] for s in plan) / (games / 2))
        results[str(seed)] = dict(**row, **paired_rates(scores["candidate"], scores["base"]))

    # paired_rates 的单位为四局中的胜场数，在同一对战种子内先对训练重复取平均。
    mean = {side: {s: counts[s] / len(runs) for s in plan} for side, counts in totals.items()}
    return dict(declared_opponent=opponent, declared_conditions=conditions, search="fixed",
                games_per_model=games, by_declared_training_seed=results,
                training_sd=stdev(row["delta"] for row in results.values()),
                candidate_winrate=sum(mean["candidate"].values()) / games,
                **paired_rates(mean["candidate"], mean["base"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True, help="完整训练排表 plan.json")
    parser.add_argument("--holdout-seeds", type=Path, help="如训练排除了构筑留出，传同一份种子表")
    parser.add_argument("--opponent", required=True, help="共同对手，须核对运行记录")
    parser.add_argument("--conditions", required=True, help="共同引擎、搜索与服务条件，须核对运行记录")
    parser.add_argument("--pair", nargs=3, action="append", required=True, metavar=("SEED", "BASE", "CANDIDATE"),
                        help="声明训练种子并给出两批完整四局目录，每组传一次")
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False, allow_nan=False, indent=2))

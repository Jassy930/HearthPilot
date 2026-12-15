"""只读排表预查泛化样本量。锁定候选后，按未见配对和双方构筑比较两批四局实战。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from deck_holdout import public_population
from deck_pool import read_holdout, read_plan, read_plans, similar_groups
from duel_report import analyze, check_paired_inputs, records
from eval_opponent import deck_exposure, paired_gain, training_seeds
from holdout_audit import validation_pairs


def segments(pairs, train, plan, decks, keys):
    kinds = validation_pairs(pairs | plan, train, plan, keys, similar_groups(decks))
    levels = deck_exposure(decks, pairs, train)[0]

    def level(name):
        result = levels[name].removeprefix("held_")
        if result in ("new_group", "new_archetype") and name.rsplit(" #", 1)[0] == "unclassified":
            return "unclassified"
        return result

    groups, new = defaultdict(list), []
    for seed, (a, b) in plan.items():
        pair = frozenset((keys[a], keys[b]))
        for swap, (own, other) in enumerate(((a, b), (b, a))):
            kind = kinds[seed]
            row = (seed, swap, pair)
            if kind == "unseen_deck":
                kind = f"own_{level(own)}/opp_{level(other)}"
            elif kind != "seen_pair":
                new.append(row)
            groups[kind].append(row)
    return groups, new


def read_run(directory, plan, train, decks, initiative):
    if read_plan(directory / "plan.json", decks.copy()) != plan:
        raise ValueError("Different evaluation pairs")
    wins, draws = Counter(), Counter()

    def collect(role, swap):
        for row in records(directory.glob(f"{role}-*.jsonl")):
            if row.get("ScheduledTurnMs") or "MulliganTrial" in row:
                raise ValueError("Expected full fixed-search duels")
            seed, seat, first = row["Seed"], row["Seat"], row.get("FirstSeat")
            if type(first) is not int or first not in (1, 2):
                raise ValueError("Missing or invalid initiative")
            if initiative.setdefault((seed, seat), first) != first:
                raise ValueError("Different initiative across paired games")
            candidate = 3 - seat if swap else seat
            wins[seed, swap] += row["Winner"] == candidate
            draws[seed, swap] += row["Winner"] == 0
            yield row

    # 由正式四局报告核对两个方向的配对、胜负、完整座位和计时。
    analyze(plan, train, decks, collect("primary", 0), collect("opponent", 1))
    return wins, draws


def summarize(rows, runs):
    seeds, cluster = np.unique([s for s, _, _ in rows], return_inverse=True)
    pairs = defaultdict(list)
    for i, (_, _, pair) in enumerate(rows):
        pairs[pair].append(i)
    result = dict(seeds=len(seeds), pairs=len(pairs), directions=len(rows))
    if not runs or not rows:
        return result
    result["games"] = 2 * len(rows)
    scores = []
    for name, (wins, draws) in zip(("baseline", "candidate"), runs, strict=True):
        values = np.array([wins[s, swap] for s, swap, _ in rows])
        scores.append(values / 2)
        result[name] = dict(wins=int(values.sum()), draws=sum(draws[s, swap] for s, swap, _ in rows),
                            winrate=float(scores[-1].mean()))
    diff = scores[1] - scores[0]
    result["delta"] = paired_gain(diff, cluster)
    # 多次抽到的同一无序具体配对只计一次，检查结论是否受热门配对支配。
    macro = np.array([diff[ix].mean() for ix in pairs.values()])
    result["delta_per_pair"] = paired_gain(macro, np.arange(len(macro)))
    for estimate in (result["delta"], result["delta_per_pair"]):
        if estimate["ci95"] is not None:
            estimate["ci95"] = np.clip(estimate["ci95"], -1., 1.).tolist()
    return result


def run(training, holdout_seeds, *, plan=None, locked_runs=None):
    decks = {}
    pairs = read_plans(training, decks)
    held = read_holdout(holdout_seeds)
    train = training_seeds(pairs, held)
    validation = {s: pair for s, pair in pairs.items() if s not in train and s not in held}
    if locked_runs and plan is None:
        plan = locked_runs[0] / "plan.json"
    if plan is None:
        selected = validation
    else:
        selected = read_plan(plan, decks)
        if selected.keys() & pairs.keys():
            raise ValueError("Evaluation overlaps training, validation or reserved seeds")
    keys = {name: deck.key() for name, deck in decks.items()}
    groups, new = segments(pairs, train, selected, decks, keys)
    runs = []
    if locked_runs:
        base, candidate = locked_runs
        actual = check_paired_inputs(base / "plan.json", candidate)
        # 预注册文件可独立存放，公开候选以实际对战目录为准。
        if plan != base / "plan.json" and json.loads(plan.read_text(encoding="utf-8")) != actual:
            raise ValueError("Different preregistered evaluation plan")
        expected = public_population(training, held)
        if len({keys[name] for name in expected}) != len(expected):
            raise ValueError("Duplicate training lists would reweight the public prior")
        for folder in [*(p.parent for p in training), *locked_runs]:
            path = folder / "population.json"
            if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != expected:
                raise ValueError(f"Missing or mismatched training population in {folder}")
        initiative = {}
        previous = {s: pairs[s] for s in train}
        runs = [read_run(d, selected, previous, decks, initiative) for d in locked_runs]
    result = dict(source="validation" if plan is None else "independent", scored=bool(runs),
                  training_seeds=len(train), seeds=len(selected), new_pair=summarize(new, runs),
                  segments={k: summarize(v, runs) for k, v in sorted(groups.items())})
    if plan is not None:
        # 普通验证可能参与选模。排除验证中的反向配对与牌表别名，原主项不变。
        exposed = {frozenset((keys[a], keys[b])) for a, b in validation.values()}
        result["new_pair_no_validation"] = summarize([row for row in new if row[2] not in exposed], runs)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True, help="完整训练排表 plan.json")
    parser.add_argument("--holdout-seeds", type=Path, required=True, help="与三层构筑留出一致的 held.json")
    parser.add_argument("--plan", type=Path, help="独立实战预排表，默认仅统计普通验证覆盖")
    parser.add_argument("--locked-runs", type=Path, nargs=2, metavar=("BASE", "CANDIDATE"),
                        help="锁定后才传两批同对手固定搜索的四局评测目录，按候选减参照计分")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, indent=2))

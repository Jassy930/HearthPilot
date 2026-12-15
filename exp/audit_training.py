"""对 native/sample.sh 的完整训练分片一次解码，复核搜索、标签与决策前可见信息。"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from check_matchups import check, offline_rollout_shards, read_shard
from decision_probe_privacy import inspect_game, peak_prior, population
from deck_pool import read_plan


def _report():
    return dict(coverage=Counter(), violations=Counter(), review=Counter(), first={}, max_prior_error=0.)


def _check_shard(task, *, decks, candidates):
    path, plan = task
    counts, report = Counter(), _report()
    inspect = partial(inspect_game, decks=decks, prior=peak_prior(candidates), report=report, frozen_plays=True)
    unvisited, unusual = [], []
    summary = check(plan, read_shard(path), 1, audit=counts, inspect=inspect, unvisited=unvisited,
                    unusual_visits=unusual)
    return summary, counts, report, unvisited, unusual


def audit(directory, expected, workers=1):
    decks = {}
    plan = directory / "plan.json"
    pairs = read_plan(plan, decks)
    raw = json.loads(plan.read_text(encoding="utf-8"))
    source, candidates = population(directory, decks, expected)
    paths = {p.name.removesuffix(".zst").removesuffix(".jsonl"): p for p in offline_rollout_shards(directory)}
    n = len(paths)
    if not 0 < n <= len(pairs) or set(paths) != {f"rollout-{i}" for i in range(n)}:
        raise ValueError("Expected consecutive rollout shards starting at 0")
    tasks = []
    for i in range(n):
        # 与 sample.sh 的整数切分一致，每片单独要求所有种子两座齐全。
        start, end = i * len(pairs) // n, (i + 1) * len(pairs) // n
        part = dict(raw, First=raw["First"] + start, Pairs=raw["Pairs"][start:end])
        tasks.append((paths[f"rollout-{i}"], part))
    run = partial(_check_shard, decks=decks, candidates=candidates)
    if workers == 1:
        results = list(map(run, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(n, workers)) as pool:
            results = list(pool.map(run, tasks))

    summary, counts, report = Counter(), Counter(), _report()
    unvisited, unusual = [], []
    for stats, part, checks, missing, atypical in results:
        unvisited.extend(missing)
        unusual.extend(atypical)
        summary.update(stats)
        counts.update(part)
        for key in ("coverage", "violations", "review"):
            report[key].update(checks[key])
        for key, example in checks["first"].items():
            report["first"].setdefault(key, example)
        report["max_prior_error"] = max(report["max_prior_error"], checks["max_prior_error"])
    primary, opponent = map(set, zip(*pairs.values()))
    used = primary | opponent
    summary = dict(summary, primary=len(primary), opponent=len(opponent), decks=len(used),
                   archetypes=len({label.rsplit(" #", 1)[0] for label in used}))
    if summary != json.loads((directory / "checked.json").read_text(encoding="utf-8")):
        raise ValueError("Training summary differs from native validation")
    if all(p.suffix == ".zst" for p in paths.values()):
        counts["zstd"] = sum(p.stat().st_size for p in paths.values())
    report["pools"] = [dict(source=source, size=len(candidates))]
    result = dict(summary=summary, other=counts, privacy=report)
    if unvisited:
        result["unvisited"] = unvisited
    if unusual:
        result["unusual_visits"] = unusual
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--population", type=Path, required=True, help="独立指定的公开牌池")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected positive --workers")
    result = audit(args.directory, args.population, args.workers)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    if result["privacy"]["violations"]:
        raise SystemExit("Public input check failed")

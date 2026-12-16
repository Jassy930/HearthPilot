"""对 native/sample.sh 的完整训练分片一次解码，复核搜索、标签与决策前可见信息。"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from audit_search_logs import audit as audit_logs
from check_matchups import check, offline_rollout_shards, read_shard
from decision_probe_own_deck import audit as review_deck
from decision_probe_privacy import inspect_game, peak_prior, population
from deck_pool import read_plan


def _report():
    return dict(coverage=Counter(), violations=Counter(), review=Counter(), first={}, max_prior_error=0.)


def _check_default_search(game, rows, counts):
    """只适用 sample.sh 的单世界 max 训练。额外补招等诊断模式可为未访问动作记分。"""
    rejected = {row["recorded"] for row in rows}
    for index, step in enumerate(game["Steps"]):
        if len(step["Actions"]) == 1:
            continue
        chosen = step["ChosenIdx"]
        visits, q = step["SearchVisits"], step["SearchQ"]
        total = sum(visits)
        # AutoQAggregation.AggScore 对未访问动作返回根估值，Finish 再统一截断。
        root = max(-12, min(12, step["RootValueLogit"]))
        if total and not visits[chosen]:
            problem = "unvisited choice"
        elif any(not -12 <= score <= 12 for score in q):
            problem = "Q outside [-12, 12]"
        elif any(not n and score != root for n, score in zip(visits, q)):
            problem = "unvisited Q differs from clipped root"
        # Win 提前结束时一定选中获胜路径。零访问回退仍由 unvisited 单独记录。
        elif total > 64 or (total not in (0, 16, 64) and index not in rejected and q[chosen] != 12):
            problem = "unexplained visit count"
        else:
            counts["default_search_steps"] += 1
            continue
        raise ValueError(f"Default search {problem} at seed {game['Seed']}, primary {game['Seat']}, "
                         f"step {index}, actor {step['Seat']}, turn {step['Turn']}, choice {chosen}, visits {total}")


def _check_shard(task, *, decks, candidates, deck_review, rejected, default_search):
    path, plan = task
    counts, report = Counter(), _report()
    prior = peak_prior(candidates)
    aya = ["JAIL_504" in decks[d["Label"]].main for d in plan["Decks"]]

    def inspect(game):
        # check 已核对两座开局互补且后续标记一致。只有座 1 单独携带艾雅时才改由座 2 先手。
        a, b = plan["Pairs"][game["Seed"] - plan["First"]]
        if game["Seat"] == 2:
            a, b = b, a
        first = 2 if aya[a] and not aya[b] else 1
        if any(s["State"]["Dense128"][33] != int(s["Seat"] == first) for s in game["Turn0Samples"]):
            raise ValueError(f"Wrong opening initiative for seed {game['Seed']}, "
                             f"primary {game['Seat']}, expected seat {first}")
        inspect_game(game, decks, prior, report, frozen_plays=True)
        rows = rejected.get((game["Seed"], game["Seat"]), ())
        if default_search:
            _check_default_search(game, rows, counts)
        if not rows:
            return
        # recorded 是双座步骤下标，decision 按行动座从换牌后计数，包含强制动作。
        decisions = [0, 0, 0]
        cursor = 0
        for row in rows:
            index = row["recorded"]
            if not 0 <= index < len(game["Steps"]):
                raise ValueError(f"Missing rejected search step: {row}")
            while cursor <= index:
                decisions[game["Steps"][cursor]["Seat"]] += 1
                cursor += 1
            step = game["Steps"][index]
            if (len(step["Actions"]) < 2 or not -1 <= row["root"] < len(step["Actions"])
                    or decisions[step["Seat"]] != row["decision"]
                    or (step["Seat"], step["Turn"], step["EventCursor"], sum(step["SearchVisits"]))
                    != (row["actor"], row["turn"], row["cursor"], row["visits"])):
                raise ValueError(f"Rejected search differs from recorded step: {row}")

    unvisited, unusual = [], []
    summary = check(plan, read_shard(path), 1, audit=counts, inspect=inspect, unvisited=unvisited,
                    unusual_visits=unusual)
    if deck_review is not None:
        if not report["coverage"]["paired_eot"]:
            raise ValueError(f"No same-cursor deck labels in {path.name}")
        # 两次检查共用 paired_decks。仅在分片有差异时重读原文，保留逐卡明细和原始复放行。
        keys = ("deck_alias", "deck_excess")
        if any(report["review"][key] for key in keys):
            stem = path.name.split(".", 1)[0]
            with (deck_review / f"{stem}.csv").open("x", newline="", encoding="utf-8") as details, \
                    (deck_review / f"{stem}.jsonl").open("x", encoding="utf-8") as replay:
                observed = review_deck([path], details, replay)["counts"]
            if (observed["paired_eot"] != report["coverage"]["paired_eot"]
                    or any(observed[key] != report["review"][key] for key in keys)):
                raise ValueError(f"Deck review differs from full audit in {path.name}")
    return summary, counts, report, unvisited, unusual


def audit(directory, expected, workers=1, *, deck_review=None, roots=False, default_search=False):
    roots = roots or default_search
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
    rejected = {}
    if roots:
        details = audit_logs(directory, roots=True)["roots"]
        if details["unreported_games"]:
            raise ValueError("Missing per-root rejection logs")
        for row in details["observed"]:
            key = row["seed"], row["primary"]
            game = rejected.setdefault(key, [])
            if game and row["recorded"] <= game[-1]["recorded"]:
                raise ValueError(f"Out-of-order rejected search step: {row}")
            game.append(row)
    if deck_review is not None:
        deck_review.mkdir()
    run = partial(_check_shard, decks=decks, candidates=candidates, deck_review=deck_review, rejected=rejected,
                  default_search=default_search)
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
    if roots:
        result["roots"] = details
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
    parser.add_argument("--roots", action="store_true", help="按实际步骤核对每个拒绝根的行动者、决策序号、回合、事件位置及访问数")
    parser.add_argument("--default-search", action="store_true", help="仅用于 sample.sh 默认 max K16/K64 训练，核对实选、访问和 Q，含 --roots")
    parser.add_argument("--deck-review", type=Path, help="新建目录，仅为同游标余牌差异分片写逐卡 CSV 和原局 JSONL")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected positive --workers")
    result = audit(args.directory, args.population, args.workers, deck_review=args.deck_review, roots=args.roots,
                   default_search=args.default_search)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    if result["privacy"]["violations"]:
        raise SystemExit("Public input check failed")

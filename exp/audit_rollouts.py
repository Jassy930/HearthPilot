"""汇总连续的双座采集片，只适用于按 seed % 10 切分、无额外留出的 K16/K64 实验。"""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_search_logs import audit
from deck_pool import read_plan


def summarize(directories, first, games):
    totals = Counter(flagged_steps_without_logged_rejection=0)
    splits = {name: Counter(games=0, rejected_games=0, actions=0, worlds=0,
                            unusual_steps=0, unvisited_steps=0) for name in ("train", "validation")}
    decks = {}
    cursor = first
    roots = None

    def split(seed):
        return splits["train" if seed % 10 else "validation"]

    for folder in directories:
        plan = read_plan(folder / "plan.json", decks)
        if min(plan) != cursor:
            raise ValueError(f"Expected next seed {cursor} in {folder}")
        cursor += len(plan)
        report = json.loads((folder / "audit.json").read_text())
        summary, other = report["summary"], report["other"]
        privacy = report["privacy"]
        coverage = privacy["coverage"]
        if roots is None:
            roots = "roots" in report
            if roots:
                totals["flagged_steps_without_rejected_root"] = 0
                for counts in splits.values():
                    counts.update(rejected_roots=0, fallbacks=0, rejected_roots_with_visits=0)
        if roots != ("roots" in report):
            raise ValueError("Mixed per-root and legacy training audits")
        logs = audit(folder, roots=roots)
        n = 2 * len(plan)
        if (summary != json.loads((folder / "checked.json").read_text())
                or logs["games"] != n or summary["games"] != n or coverage["games"] != n):
            raise ValueError(f"Inconsistent rollout totals in {folder}")
        if (privacy["violations"] or coverage["Turn0Samples"] != 2 * n
                or summary["steps"] != coverage["Steps"]
                or coverage["frozen_rows"] != coverage["Steps"] + coverage["Turn0Samples"] + coverage["EotSamples"]):
            raise ValueError(f"Invalid public input audit in {folder}")
        if "zstd" in other and other["zstd"] != sum(p.stat().st_size for p in folder.glob("rollout-*.jsonl.zst")):
            raise ValueError(f"Compressed size differs from the input audit in {folder}")
        unusual = report.get("unusual_visits", [])
        empty = report.get("unvisited", [])
        if (len(empty) != summary.get("zero_visit_steps", 0)
                or sum(other.get(k, 0) for k in ("at16", "at64", "other_q12")) + len(unusual) != summary["search_steps"]):
            raise ValueError(f"Inconsistent search visits in {folder}")
        totals.update(games=n, steps=summary["steps"], search_steps=summary["search_steps"],
                      visits=summary["search_visits"], frozen_rows=coverage["frozen_rows"])
        totals.update({k: other.get(k, 0) for k in ("at16", "at64", "other_q12", "draws", "raw_utf8", "zstd")})

        for seed in plan:
            split(seed)["games"] += 2
        rejected = set()
        for row in logs["observed"]:
            rejected.add((row["seed"], row["primary"]))
            split(row["seed"]).update(rejected_games=1, actions=row["actions"], worlds=row["worlds"])
        recorded = set()
        if roots:
            if logs["roots"] != report["roots"] or logs["roots"]["unreported_games"]:
                raise ValueError(f"Inconsistent root audit in {folder}")
            for row in logs["roots"]["observed"]:
                recorded.add((row["seed"], row["primary"], row["recorded"]))
                split(row["seed"]).update(rejected_roots=1, fallbacks=row["fallback"],
                                          rejected_roots_with_visits=int(row["visits"] > 0))
        # 旧日志只能关联到整局。逐根日志可区分同一局的不同决策。
        seen = set()
        for key, rows in (("unusual_steps", unusual), ("unvisited_steps", empty)):
            for row in rows:
                game = row["seed"], row["primary"]
                decision = (*game, row["index"])
                if (game[0] not in plan or game[1] not in (1, 2) or row["group"] != 0 or decision in seen):
                    raise ValueError(f"Invalid decision {decision} in {folder}")
                seen.add(decision)
                split(game[0])[key] += 1
                if game not in rejected:
                    totals["flagged_steps_without_logged_rejection"] += 1
                if roots and decision not in recorded:
                    totals["flagged_steps_without_rejected_root"] += 1
    if not games or totals["games"] != games:
        raise ValueError(f"Expected {games} games, found {totals['games']}")
    return dict(first=first, decks=len(decks), totals=totals, **splits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("directories", type=Path, nargs="+", help="依种子顺序给出已完成 audit.json 的采集目录")
    args = parser.parse_args()
    print(json.dumps(summarize(args.directories, args.first, args.games), indent=2))

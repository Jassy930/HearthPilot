"""把完整四局配对的 report.json 转为对照表或有向胜场矩阵。"""

import argparse
import csv
import json
from pathlib import Path
import sys


def summary(name, report, budget=False):
    clock = report.get("turn_budget", {})
    result = report["turn_budget"] if budget else report
    total = result["total"]
    if report["errors"] or total["games"] != 4 * total["seeds"] or total["games"] != report["total"]["games"]:
        raise ValueError(f"{name}: incomplete paired evaluation")
    mode = clock.get("mode", "none")
    row = dict(run=name, search="scheduled" if mode == "scheduled" else "fixed",
               scoring=mode if budget else "full", turn_ms=clock.get("ms"),
               mulligan_only="mulligan_only" in report, training_seeds=report["training_seeds"])
    row.update({k: total[k] for k in ("seeds", "games", "wins", "losses", "draws", "winrate")})
    row["ci95_low"], row["ci95_high"] = total["ci95"] or (None, None)
    row["error_rate"] = report["error_rate"]
    for role in ("candidate", "baseline"):
        timing = (clock or report["timing"])[role]
        for key in ("decisions", "avg_decision_ms", "turns", "p50_ms", "p95_ms", "p99_ms", "search_stops", "first_timeouts"):
            row[f"{role}_{key}"] = timing.get(key)
    paired = report.get("paired", {}).get("turn_budget" if budget else "total", {})
    row.update(reference=report.get("paired_vs"), delta=paired.get("delta"))
    row["delta_low"], row["delta_high"] = paired.get("ci95") or (None, None)
    return row


def matrix(reports, kind, budget=False):
    tables = {}
    for name, report in reports.items():
        row = summary(name, report, budget)
        data = (report["turn_budget"] if budget else report)[kind + "_matrix"]
        for key in ("games", "wins", "draws", "losses"):
            if sum(cell[key] for cells in data.values() for cell in cells.values()) != row[key]:
                raise ValueError(f"{name}: inconsistent {kind} {key}")
        tables[name] = data
    columns = sorted({opponent for data in tables.values() for cells in data.values() for opponent in cells})
    for name, data in tables.items():
        for candidate, cells in sorted(data.items()):
            row = dict(model=name, candidate=candidate)
            for column in columns:
                cell = cells.get(column)
                row[column] = f"{cell['wins']}/{cell['games']}" if cell else ""
            yield row


def groups(name, report, budget=False):
    run = summary(name, report, budget)
    data = report["turn_budget"] if budget else report
    for kind in ("exact", "similar", "archetype", "initiative", "order_rule", "candidate_class", "candidate_archetype",
                 "exact_unseen_side", "similar_unseen_side", "archetype_unseen_side"):
        if kind not in report:
            continue
        cells = data.get(kind, {})
        base = kind.removesuffix("_unseen_side")
        total = run if base == kind else data[base]["unseen_deck"]
        if any(sum(c[k] for c in cells.values()) != total[k] for k in ("games", "wins", "draws", "losses")):
            raise ValueError(f"{name}: incomplete {kind} breakdown")
        for label, cell in cells.items():
            row = dict(run=name, search=run["search"], scoring=run["scoring"], group=kind, label=label)
            row.update({k: v for k, v in cell.items() if k != "ci95"})
            row["ci95_low"], row["ci95_high"] = cell["ci95"] or (None, None)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="含 report.json 的对战目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--matrix", choices=("class", "archetype"))
    mode.add_argument("--groups", action="store_true", help="按训练曝光、先手及候选持牌的职业和流派分组")
    parser.add_argument("--budget", action="store_true", help="按首次超时判负，保留真实调度与事后计时的区别")
    args = parser.parse_args()
    reports = {p.name: json.loads((p / "report.json").read_text()) for p in args.runs}
    if len(reports) != len(args.runs):
        parser.error("Duplicate run name")
    if args.groups:
        rows = [row for name, report in reports.items() for row in groups(name, report, args.budget)]
    elif args.matrix:
        rows = list(matrix(reports, args.matrix, args.budget))
    else:
        rows = [summary(name, report, args.budget) for name, report in reports.items()]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

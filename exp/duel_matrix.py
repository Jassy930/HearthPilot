"""从完整双模型对战导出有向职业或流派 CSV，按同一批种子比较两位候选。"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import sys

from deck_holdout import public_population
from deck_pool import read_holdout, read_plan
from duel_report import Cell, analyze, paired_rates, records, timed_result, training_pairs
from duel_table import summary


def read_run(folder, plan, train, decks, labels, initiative, turn_ms, budget, matrix):
    cells = defaultdict(Cell)
    details = defaultdict(lambda: defaultdict(Counter))
    hands = {}

    parts = [sorted(folder.glob(f"{prefix}-*.jsonl")) for prefix in ("primary", "opponent")]
    if len({p.resolve() for paths in parts for p in paths}) != sum(map(len, parts)):
        raise ValueError("Repeated duel file")

    def collect(swap):
        for game in records(parts[swap]):
            yield game  # 先由四局报告核对排表、座位、计时和胜负。
            seed, seat, first = game["Seed"], game["Seat"], game.get("FirstSeat")
            if first is None or initiative.setdefault((seed, seat), first) != first:
                raise ValueError("Missing or different initiative across runs")
            a, b = plan[seed]
            key = (labels[b], labels[a]) if swap else (labels[a], labels[b])
            holder = 3 - seat if swap else seat
            clock = game.get("ScheduledTurnMs") or turn_ms
            # 不判超时的完整搜索也按两方的 DecisionTimes 统计，避免把首副牌的耗时套到另一方。
            late = timed_result(game, holder, clock or math.inf, defaultdict(list), details[key])
            if late:
                details[key]["candidate" if late == holder else "baseline"]["timeouts"] += 1
            winner = 3 - late if budget and late else game["Winner"]
            cells[key].add(seed, winner, holder)
            if first == holder:
                start = details[key]["initiative"]
                start["games"] += 1
                start["wins"] += winner == holder
                start["draws"] += winner == 0

    report = analyze(plan, train, decks, collect(0), collect(1), turn_ms, openings=hands)
    native = folder / "duel.json"
    if native.is_file():
        # 原生摘要始终按终局计分。first_wins 按座位 1 计，不能用作实际先手胜场。
        counts = json.loads(native.read_text(encoding="utf-8"))
        if counts["paired_seeds"] != len(plan) or counts.get("mulligan_only", False) != ("mulligan_only" in report):
            raise ValueError("Different native duel conditions")
        for key, result in (("combined", report["total"]), ("primary", report["round"]["candidate"]),
                            ("opponent", report["round"]["baseline"])):
            if any(counts[key][k] != result[k] for k in ("games", "wins", "losses", "draws")):
                raise ValueError(f"Different native duel result for {key}")
    if budget and "turn_budget" not in report:
        raise ValueError("Need scheduled or posthoc turn budget")
    run = summary(folder.name, report, budget)
    mode = {k: run[k] for k in ("search", "scoring", "turn_ms", "mulligan_only")}
    mode.update(clock=report.get("turn_budget", {}).get("mode", "none"),
                primary_shards=len(parts[0]), opponent_shards=len(parts[1]))
    offers = {key: cards for key, (cards, _) in hands.items()}
    table = (report["turn_budget"] if budget else report)[matrix + "_matrix"]
    if any(cell.report() != table[a][b] for (a, b), cell in cells.items()):
        raise ValueError("Directional results disagree with the four-game report")
    return mode, offers, cells, details


def per_seed(cell, mirror):
    # paired_rates 的单位是每种子四局胜场。非镜像格只有两局，按相同胜率换算，仍只计一个种子。
    if cell.games != len(cell.seeds) * (4 if mirror else 2):
        raise ValueError("Incomplete directional cell")
    return cell.seeds if mirror else {s: 2 * wins for s, wins in cell.seeds.items()}


def rows(run, *, training, opponent, conditions, matrix, compare_run=None, holdout_seeds=None,
         turn_budget_ms=None, budget=False):
    name, folder = run
    decks = {}
    plan = read_plan(folder / "plan.json", decks)
    eval_decks = len(decks)
    held = read_holdout(holdout_seeds)
    train = training_pairs(training, decks, plan, held)
    labels = {k: d.hero_class if matrix == "class" else k.rsplit(" #", 1)[0] for k, d in decks.items()}
    if matrix == "archetype" and "unclassified" in labels.values():
        raise ValueError("Cannot attribute unclassified decks to archetypes")

    def population(directory):
        path = directory / "population.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    pool = population(folder)
    if held:
        expected = public_population(training, held)
        if len({decks[label].key() for label in expected}) != len(expected):
            raise ValueError("Duplicate training lists would reweight the public prior")
        if pool != expected or any(population(p.parent) != expected for p in training):
            raise ValueError("Missing or mismatched training population")
    initiative = {}
    args = plan, train, decks, labels, initiative, turn_budget_ms, budget, matrix
    if compare_run:
        ref, other = compare_run
        if name == ref or folder.resolve() == other.resolve():
            raise ValueError("Expected distinct runs and labels")
        if (json.loads((other / "plan.json").read_text()) != json.loads((folder / "plan.json").read_text())
                or population(other) != pool):
            raise ValueError("Different evaluation plan or public population")
    mode, offers, cells, details = read_run(folder, *args)
    if compare_run:
        controls, offered, reference, _ = read_run(other, *args)
        if controls != mode or offered != offers:
            raise ValueError("Different time controls, shard counts or mulligan offers")

    context = dict(run=name, declared_opponent=opponent, declared_conditions=conditions, **mode,
                   first_seed=min(plan), eval_seeds=len(plan), training_seeds=len(train), eval_decks=eval_decks,
                   public_decks=len(pool) if pool is not None else eval_decks, matrix=matrix)
    for (own, opposing), cell in sorted(cells.items()):
        scores = per_seed(cell, own == opposing)
        result = cell.report()
        low, high = result.pop("ci95") or (None, None)
        row = dict(**context, candidate_deck=own, opponent_deck=opposing, **result, ci95_low=low, ci95_high=high)
        timing = details[own, opposing]
        for k in ("games", "wins", "draws"):
            row[f"on_play_{k}"] = timing["initiative"][k]
        for role, side in (("candidate", "holder"), ("baseline", "other")):
            cost = timing[role]
            n = cost["count"]
            row[f"{side}_decisions"] = n
            row[f"{side}_avg_decision_ms"] = cost["ms"] / n if n else None
            row[f"{side}_first_timeouts"] = cost["timeouts"] if mode["turn_ms"] else None
            row[f"{side}_search_stops"] = cost["stopped"] if mode["search"] == "scheduled" else None
        if compare_run:
            base = reference[own, opposing]
            delta = paired_rates(scores, per_seed(base, own == opposing))
            lo, hi = delta["ci95"] or (None, None)
            baseline = base.report()
            ref_lo, ref_hi = baseline["ci95"] or (None, None)
            row.update(reference=ref, reference_wins=baseline["wins"], reference_losses=baseline["losses"],
                       reference_draws=baseline["draws"], reference_winrate=delta["reference_winrate"],
                       reference_ci95_low=ref_lo, reference_ci95_high=ref_hi,
                       delta=delta["delta"], delta_low=lo, delta_high=hi)
        yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=2, metavar=("NAME", "DIR"), required=True)
    parser.add_argument("--compare-run", nargs=2, metavar=("NAME", "DIR"), help="同对手同条件的参照候选")
    parser.add_argument("--opponent", required=True, help="共同对手的公开名称，须从启动记录确认")
    parser.add_argument("--conditions", required=True, help="公开的引擎、搜索和并发等条件或对应实验记录编号")
    parser.add_argument("--training", type=Path, nargs="+", required=True, help="完整训练排表")
    parser.add_argument("--holdout-seeds", type=Path, help="仅在候选锁定后核对三层留出的公开先验")
    parser.add_argument("--matrix", choices=("class", "archetype"), required=True)
    parser.add_argument("--turn-budget-ms", type=float, help="给固定搜索事后套用时限，或复核已调度的时限")
    parser.add_argument("--budget", action="store_true", help="首个超时方判负，默认保留实际终局胜负")
    args = parser.parse_args(argv)
    for run in (args.run, args.compare_run):
        if run:
            run[1] = Path(run[1])
    table = list(rows(**vars(args)))
    writer = csv.DictWriter(sys.stdout, fieldnames=table[0], lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()

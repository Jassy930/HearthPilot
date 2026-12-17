"""按候选持牌分解两次四局对战的结束回合伤害标记。只用已记录的决策，不重放对局。"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from deck_pool import read_plan
from duel_pass import first_difference, run as check_pass, shard_rows
from eval_opponent import paired_gain


def decisions(row):
    return [(t["Seat"], t["Turn"], t["LegalCount"], t["LegalIndex"])
            for t in row["DecisionTimes"] if "LegalIndex" in t]


def holder_result(row, holder):
    outcome = "D" if row["Winner"] == 0 else "W" if row["Winner"] == holder else "L"
    return dict(result=outcome, ends=row[f"TurnsSeat{holder}"], flagged_ends=row[f"MissedFreeDamageSeat{holder}"])


def matches(reference, candidate, plan):
    for swap, prefix in enumerate(("primary", "opponent")):
        # 文件内的完成顺序受并发影响。只保留一轮参照的选择序列，不保留整份计时记录。
        left = {}
        for row in shard_rows(reference, prefix, plan):
            seat = row["Seat"]
            left[row["Seed"], seat] = holder_result(row, 3 - seat if swap else seat), decisions(row)
        for row in shard_rows(candidate, prefix, plan):
            seed, seat = row["Seed"], row["Seat"]
            holder = 3 - seat if swap else seat
            before, choices = left.pop((seed, seat))
            diff = first_difference(choices, decisions(row), holder)
            kind = diff["kind"] if diff else "unrecorded"
            if kind == "choice":
                kind = diff["actor"] + ("_mulligan" if diff["turn"] == 0 else "_action")
            yield dict(seed=seed, round=prefix, primary_seat=seat, holder_seat=holder,
                       first_seat=row["FirstSeat"], holder_deck=plan[seed][swap], other_deck=plan[seed][1 - swap],
                       reference=before, candidate=holder_result(row, holder), difference=kind, first_difference=diff)
        if left:
            raise ValueError("Incomplete paired decisions")


def summarize(rows):
    seeds, cluster = np.unique([r["seed"] for r in rows], return_inverse=True)
    result = dict(games=len(rows), seeds=len(seeds))
    rates, residuals, hits = [], [], []

    def paired(values):
        estimate = paired_gain(values, cluster)
        interval = estimate["ci95"]
        return dict(delta=estimate["mean"], ci95=None if interval is None else np.clip(interval, -1., 1.).tolist())

    for role in ("reference", "candidate"):
        sides = [r[role] for r in rows]
        flags = np.array([r["flagged_ends"] for r in sides])
        ends = np.array([r["ends"] for r in sides])
        hits.append((flags > 0).astype(int))
        rate = float(flags.sum() / ends.sum()) if ends.sum() else None
        result[role] = dict(ends=int(ends.sum()), seeds_with_end=len(np.unique(cluster[ends > 0])),
                            flagged_ends=int(flags.sum()), flag_rate_per_end=rate,
                            flagged_games=int(hits[-1].sum()), games_without_end=int((ends == 0).sum()),
                            flagged_ends_by_result={k: sum(r["flagged_ends"] for r in sides if r["result"] == k)
                                                    for k in "WLD"})
        if rate is not None:
            # 两边结束次数不同。先分别线性化总标记数 / 总结束数，再作配对差并按种子聚类。
            rates.append(rate)
            residuals.append((flags - rate * ends) / ends.mean())
    result["extra_flagged_ends"] = result["candidate"]["flagged_ends"] - result["reference"]["flagged_ends"]
    result["flagged_game_delta"] = paired(hits[1] - hits[0])
    result["flag_rate_per_end_delta"] = None
    if len(rates) == 2:
        delta = rates[1] - rates[0]
        change = paired(delta + residuals[1] - residuals[0])
        if min(result[role]["seeds_with_end"] for role in ("reference", "candidate")) < 2:
            change["ci95"] = None
        result["flag_rate_per_end_delta"] = dict(change, delta=delta)
    return result


def run(reference, candidate, training, cases=False):
    # 复用完整四局校验，包括对手、先手、换座、计时、动作下标和原生计数。
    checked = check_pass(reference, candidate, training)
    decks = {}
    plan = read_plan(reference / "plan.json", decks)
    rows = sorted(matches(reference, candidate, plan),
                  key=lambda r: (r["seed"], r["round"] == "opponent", r["primary_seat"]))
    total = summarize(rows)
    for side in ("reference", "candidate"):
        if any(total[side][k] != checked[side]["holder"][k] for k in
               ("ends", "flagged_ends", "flagged_games", "games_without_end")):
            raise ValueError("Holder counts differ from the full duel audit")
    total["flagged_game_delta"] = checked["flagged_game_delta"]
    report = dict(total=total, note="差值为候选减参照。标记只表示结束前存在符合条件的一步伤害，不能视为漏斩或胜率损失。"
                  "首次分歧比较记录的合法下标，不能据此定位标记回合。按胜负和分歧分组仅作事后描述。")
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        label = row["holder_deck"]
        groups["by_class"][decks[label].hero_class].append(row)
        groups["by_archetype"][label.rsplit(" #", 1)[0]].append(row)
        groups["by_deck"][label].append(row)
        groups["by_result"][row["reference"]["result"] + "->" + row["candidate"]["result"]].append(row)
        groups["by_first_difference"][row["difference"]].append(row)
    for key, cells in groups.items():
        if key == "by_archetype" and "unclassified" in cells:
            continue
        table = [dict(label=label, **summarize(items)) for label, items in cells.items()]
        report[key] = sorted(table, key=lambda r: (-r["extra_flagged_ends"], r["label"]))
    if cases:
        report["cases"] = [r for r in rows if r["candidate"]["flagged_ends"] or r["reference"]["flagged_ends"]]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--training", nargs="+", type=Path, required=True, help="训练排表，按原四局协议核对")
    parser.add_argument("--cases", action="store_true", help="列出任一候选被标记的全部局号与首次分歧")
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False, allow_nan=False, indent=2))

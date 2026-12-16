"""核对两批完整固定搜索实战，比较结束回合前可追加一步伤害的标记。"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

from deck_pool import read_plan
from duel_generalization import read_run
from duel_report import check_paired_inputs, paired_rates, records, training_pairs


def check_servers(folder):
    with (folder / "duel-run.tsv").open(newline="") as f:
        launch = dict(csv.reader(f, dialect="excel-tab", strict=True))
    for role, log in (("candidate", "server.log"), ("baseline", "baseline.log")):
        with (folder / log).open() as f:
            ready = [line.strip() for line in f if line.startswith("READY ")]
        if ready != ["READY " + launch[role + "_port"]]:
            raise ValueError(f"Different {role} service port in {folder.name}")


def shard_rows(folder, prefix, plan):
    first = min(plan)
    n = len(list(folder.glob(f"{prefix}-*.jsonl")))
    for i in range(n):
        start = first + i * len(plan) // n
        end = first + (i + 1) * len(plan) // n
        for row in records([folder / f"{prefix}-{i}.jsonl"]):
            if not start <= row["Seed"] < end:
                raise ValueError(f"Wrong shard for {prefix} {row['Seed']}/{row['Seat']}")
            yield row


def inspect(folder, plan, train, decks, initiative):
    native = json.loads((folder / "duel.json").read_text())
    # 复用正式校验。再流式读一遍对战摘要，不保留逐步时钟。
    total = {}
    wins, _ = read_run(folder, plan, train, decks, initiative, total=total)
    sides = dict(holder=Counter(), other=Counter())
    games, flagged = {}, Counter()
    seat_wins = Counter()
    for swap, prefix in enumerate(("primary", "opponent")):
        for row in shard_rows(folder, prefix, plan):
            seed, seat, winner = row["Seed"], row["Seat"], row["Winner"]
            # ImportedDeck.CreateGame 固定由物理座 1 先手。单艾雅的例外已由 read_run 校验。
            a, b = plan[seed]
            if row["FirstSeat"] != 1 and ("JAIL_504" in decks[a].main) == ("JAIL_504" in decks[b].main):
                raise ValueError(f"Wrong native starting seat for {prefix} {seed}/{seat}")
            holder = 3 - seat if swap else seat
            seat_wins[swap, holder] += winner == holder
            for role, actor in (("holder", holder), ("other", 3 - holder)):
                steps = row["Steps"] if actor == seat else row.get("OpponentSteps")
                ends, missed = row.get(f"TurnsSeat{actor}"), row.get(f"MissedFreeDamageSeat{actor}")
                if any(type(x) is not int for x in (steps, ends, missed)) or not 0 <= missed <= ends <= steps:
                    raise ValueError(f"Invalid end-turn counters for {prefix} {seed}/{actor}")
                sides[role].update(ends=ends, flagged_ends=missed, flagged_games=int(missed > 0),
                                   games_without_end=int(ends == 0), decisions=steps)
            for sample in row["DecisionTimes"]:
                side = sides["holder" if sample["Seat"] == holder else "other"]
                side["decision_ms" if sample["Turn"] else "mulligan_ms"] += sample["Ms"]
            hit = row[f"MissedFreeDamageSeat{holder}"] > 0
            flagged[seed] += hit
            outcome = "D" if winner == 0 else "W" if winner == holder else "L"
            games[seed, swap, seat] = (hit if row[f"TurnsSeat{holder}"] else None, outcome)

    # 原生 first_wins 指候选在座位 1 获胜，与实际先手 FirstSeat 无关。
    for name, swaps in (("primary", (0,)), ("opponent", (1,)), ("combined", (0, 1))):
        hist = Counter(sum(wins[s, r] for r in swaps) for s in plan)
        counts = native[name]
        if (counts.get("seed_win_histogram") != [hist[k] for k in range(2 * len(swaps) + 1)]
                or counts.get("first_wins") != sum(seat_wins[r, 1] for r in swaps)
                or counts.get("second_wins") != sum(seat_wins[r, 2] for r in swaps)):
            raise ValueError(f"Different native seat wins or seed histogram for {name}")
    # 原生按胜场直方图求和，四局报告按原始种子逐个累加，允许浮点求和顺序的差异。
    ci = native["combined"].get("seed_wr_ci95")
    if total["ci95"] is None:
        valid = ci == [None, None]
    else:
        valid = isinstance(ci, list) and len(ci) == 2 and all(
            type(x) in (int, float) and 0 <= x <= 1 and math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
            for x, y in zip(ci, total["ci95"], strict=True))
    if not valid:
        raise ValueError("Different native combined seed_wr_ci95")
    for side in sides.values():
        side["avg_mulligan_ms"] = side.pop("mulligan_ms") / len(games)
        ms = side.pop("decision_ms", 0)
        side["avg_decision_ms"] = ms / side["decisions"] if side["decisions"] else None
        side["flag_rate_per_end"] = side["flagged_ends"] / side["ends"] if side["ends"] else None
    return {k: total[k] for k in ("wins", "draws", "losses")} | sides, games, flagged


def first_difference(left, right, holder):
    # 同一下标只能证明记录的选择相同。局面和具体动作另由原引擎复放核对。
    if not left or not right:
        return None
    for i, (a, b) in enumerate(zip(left, right)):
        if a[:3] != b[:3]:
            return dict(kind="context", step=i)
        if a[3] != b[3]:
            seat, turn, count, index = a
            return dict(kind="choice", step=i, turn=turn, actor="holder" if seat == holder else "other",
                        legal_count=count, reference=index, candidate=b[3])
    return dict(kind="identical" if len(left) == len(right) else "length", step=min(len(left), len(right)))


def flip_samples(reference, candidate, plan, before, after, initiative):
    # 同一模型持牌方向、同一首副牌座位才可配对。平局不归入胜负逆转。
    cases = {}
    for key in sorted(before):
        seed, swap, seat = key
        if {before[key][1], after[key][1]} != {"W", "L"}:
            continue
        holder = 3 - seat if swap else seat
        first = initiative[seed, seat]
        cases[key] = dict(seed=seed, round="opponent" if swap else "primary", primary_seat=seat,
                          holder_seat=holder, first_seat=first, plays_first=holder == first,
                          holder_deck=plan[seed][swap], other_deck=plan[seed][1 - swap])
    if not cases:
        return []

    choices = {}
    for side, folder, results in (("reference", reference, before), ("candidate", candidate, after)):
        failures = None
        if any(folder.glob("primary-*.log")) or any(folder.glob("opponent-*.log")):
            from audit_search_logs import audit

            failures = {(r["round"], r["seed"], r["primary"]): r for r in audit(folder)["observed"]}
        # 只为逆转局再取计数，不把全量决策时钟留在内存。
        for swap, prefix in enumerate(("primary", "opponent")):
            for row in shard_rows(folder, prefix, plan):
                key = row["Seed"], swap, row["Seat"]
                if key not in cases:
                    continue
                case = cases[key]
                actions = [(t["Seat"], t["Turn"], t["LegalCount"], t["LegalIndex"])
                           for t in row["DecisionTimes"] if "LegalIndex" in t]
                if side == "reference":
                    choices[key] = actions
                else:
                    case["first_difference"] = first_difference(choices.pop(key), actions, case["holder_seat"])
                rejection = None
                if failures is not None:
                    rejection = failures.get((prefix, row["Seed"], row["Seat"]), dict(worlds=0, actions=0))
                game = dict(result=results[key][1], turns=row["Turns"], gumbel_rejection=rejection)
                if "GumbelFallbacks" in row:
                    game["gumbel_fallbacks"] = row["GumbelFallbacks"]
                for role, actor in (("holder", case["holder_seat"]), ("other", 3 - case["holder_seat"])):
                    primary = actor == row["Seat"]
                    counts = dict(decisions=row["Steps" if primary else "OpponentSteps"],
                                  ends=row[f"TurnsSeat{actor}"], flagged_ends=row[f"MissedFreeDamageSeat{actor}"])
                    # AutoDuelGame 只写首副牌的搜索计数。加大搜索预算不表示找到了斩杀。
                    if primary:
                        for field in ("LethalHits", "LethalBoostHits", "PlanReuseHits", "PlanReuseMisses"):
                            if field in row:
                                if type(row[field]) is not int or not 0 <= row[field] <= counts["decisions"]:
                                    raise ValueError(f"Invalid {field} in {prefix} {key}")
                                counts[field] = row[field]
                    game[role] = counts
                case[side] = game
    return list(cases.values())


def run(reference, candidate, training, flips=False):
    if reference.resolve() == candidate.resolve():
        raise ValueError("Expected distinct duel directories")
    for folder in (reference, candidate):
        if not all((folder / name).is_file() for name in ("duel-run.tsv", "duel.json", "server.log", "baseline.log")):
            raise ValueError("Expected completed native duels with launch records")
    path = reference / "plan.json"
    check_paired_inputs(path, candidate)
    check_servers(reference)
    check_servers(candidate)
    decks, initiative = {}, {}
    plan = read_plan(path, decks)
    train = training_pairs(training, decks, plan, directory=reference)
    ref, before, old = inspect(reference, plan, train, decks, initiative)
    cur, after, new = inspect(candidate, plan, train, decks, initiative)
    transitions = defaultdict(Counter)
    groups = {(False, False): "neither", (False, True): "candidate_only",
              (True, False): "reference_only", (True, True): "both"}
    for key, (was, outcome) in before.items():
        now, result = after[key]
        group = groups.get((was, now), "missing_end")
        transitions[group][f"{outcome}->{result}"] += 1
    delta = paired_rates(new, old)
    report = dict(seeds=len(plan), games=len(before), reference=ref, candidate=cur,
                  flagged_game_delta=dict(delta=delta["delta"], ci95=delta["ci95"]), outcomes_by_holder_flag=transitions)
    if flips:
        report["flips"] = flip_samples(reference, candidate, plan, before, after, initiative)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--training", type=Path, nargs="+", required=True, help="采集排表，用于核对种子不重叠")
    parser.add_argument("--flips", action="store_true", help="列出胜负逆转、首个动作下标分歧与计数，缺失字段未知")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, indent=2))

"""从 sample.sh --duel 的两个实战轮次导出成本 CSV，不结算胜负。"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "exp"))
from deck_pool import read_plan
from duel_report import records, timed_result


ROLES = ("candidate", "baseline")


def percentiles(samples):
    values = sorted(samples)
    return {f"p{p}_ms": values[math.ceil(len(values) * p / 100) - 1] if values else None
            for p in (50, 95, 99)}


def resources(path, games, engine_seconds):
    if not path.exists():
        return dict(wall_s=None, games_h=None, user_s=None, system_s=None, max_process_rss_kib=None)
    # GNU time -v 的用时本身含冒号，最大 RSS 不是多进程同时驻留之和。
    lines = path.read_text().splitlines()

    def field(name):
        value, = [line.strip().removeprefix(name).strip() for line in lines if line.strip().startswith(name)]
        return value

    clock = field("Elapsed (wall clock) time (h:mm:ss or m:ss):").split(":")
    wall = sum(float(x) * 60**i for i, x in enumerate(reversed(clock)))
    user, system = (float(field(k + " time (seconds):")) for k in ("User", "System"))
    rss = int(field("Maximum resident set size (kbytes):"))
    if (field("Exit status:") != "0" or len(clock) not in (2, 3) or min(user, system) < 0 or rss <= 0
            or not all(map(math.isfinite, (wall, user, system))) or wall <= 0 or wall + .01 < engine_seconds):
        raise ValueError(f"整命令的时间或内存记录无效 {path}")
    return dict(wall_s=wall, games_h=3600 * games / wall, user_s=user, system_s=system,
                max_process_rss_kib=rss)


def check_report(folder, row):
    from duel_report import check_native_result

    path = folder / "report.json"
    row["report_checked"] = path.is_file()
    if not row["report_checked"]:
        return
    report = json.loads(path.read_text())
    check_native_result(folder, report)
    clock = report.get("turn_budget")
    for role in ROLES:
        side = (clock or report["timing"])[role]
        avg = row[f"{role}_avg_decision_ms"]
        if (report["errors"] or side["decisions"] != row[f"{role}_decisions"]
                or (avg is None) != (side["avg_decision_ms"] is None)
                or (avg is not None and not math.isclose(avg, side["avg_decision_ms"]))):
            raise ValueError(f"{role} 决策计时与已有报告不符 {path}")
        if clock and (side["turns"] != row[f"{role}_turns"] or side["search_stops"] != row[f"{role}_search_stops"]
                      or any(side[k] != row[f"{role}_turn_{k}"] for k in ("p50_ms", "p95_ms", "p99_ms"))):
            raise ValueError(f"{role} 计时与已有报告不符 {path}")


def summarize(folder):
    from audit_search_logs import audit
    from duel_report import duel_conditions

    plan = read_plan(folder / "plan.json", {})
    launch = duel_conditions(folder)
    native = json.loads((folder / "duel.json").read_text())
    games = 4 * len(plan)
    if (not launch or launch["mulligan_only"] != "0" or native.get("mulligan_only")
            or native["paired_seeds"] != len(plan) or native["combined"]["games"] != games
            or any(native[k]["games"] != games // 2 for k in ("primary", "opponent"))):
        raise ValueError(f"需要两轮完整的双模型实战和角色清单 {folder}")
    shards, workers = int(launch["shards"]), int(launch["workers"])
    budget = int(launch.get("duel_turn_ms", 0))
    if not 1 <= shards <= len(plan) or workers < 1 or budget < 0:
        raise ValueError("无效的并发或时限")
    logs = audit(folder)
    first_seed = min(plan)
    row = dict(run=folder.name, first_seed=first_seed, seeds=len(plan), games=games,
               shards=shards, workers=workers, search="scheduled" if budget else "fixed",
               scheduled_turn_ms=budget, rejected_games=logs["affected_games"],
               rejected_worlds=logs["worlds"], rejected_actions=logs["actions"])
    for k in ("search_mode", "rollout_k", "lethal_k", "lethal_ms", "mull_draws", "plan_reuse"):
        row[k] = launch[k]

    decisions, turns, play = defaultdict(list), defaultdict(list), defaultdict(list)
    fields = ("ms", "round", "seed", "primary_seat", "actor_seat", "turn", "index")
    slowest = {role: dict.fromkeys(fields) for role in ROLES}
    counts = defaultdict(Counter)
    parts, initiative = set(), {}
    for swap, prefix in enumerate(("primary", "opponent")):
        seen, elapsed = set(), []
        if len(list(folder.glob(f"{prefix}-*.jsonl"))) != shards:
            raise ValueError(f"{prefix} 分片数与角色清单不符")
        for i in range(shards):
            start = first_seed + i * len(plan) // shards
            end = first_seed + (i + 1) * len(plan) // shards
            part = folder / f"{prefix}-{i}.jsonl"
            source = part.resolve()
            if source in parts:
                raise ValueError(f"重复分片 {part}")
            parts.add(source)
            lines = part.with_suffix(".log").read_text().splitlines()
            summary, = (json.loads(s) for s in lines if s.startswith('{"games":'))
            seconds = summary["seconds"]
            if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"无效分片用时 {part}")
            elapsed.append(seconds)
            for game in records([part]):
                seed, seat, first = game["Seed"], game["Seat"], game["FirstSeat"]
                key = seed, seat
                if (any(type(x) is not int for x in (seed, seat, first, game["Turns"], game["Steps"],
                                                     game["Winner"], game.get("ScheduledTurnMs", 0)))
                        or not start <= seed < end or seat not in (1, 2) or first not in (1, 2)
                        or key in seen or initiative.setdefault(key, first) != first
                        or plan[seed] != (game["Primary"], game["Opponent"]) or game["Turns"] < 1
                        or game["Winner"] not in (0, 1, 2) or game.get("Error") is not None
                        or "MulliganTrial" in game or game.get("ScheduledTurnMs", 0) != budget
                        or "OpponentSteps" not in game):
                    raise ValueError(f"实战摘要与排表、座位或调度不符 {part} {key}")
                seen.add(key)
                candidate = 3 - seat if swap else seat
                by_turn = defaultdict(list)
                timed_result(game, candidate, budget or math.inf, by_turn, counts)
                for index, sample in enumerate(game["DecisionTimes"]):
                    if sample["Turn"]:
                        role = "candidate" if sample["Seat"] == candidate else "baseline"
                        ms = sample["Ms"]
                        decisions[role].append(ms)
                        best = slowest[role]
                        # 轮次和局内下标已按序读取，分片内各局可能并发乱序写入。
                        if (best["ms"] is None or ms > best["ms"] or
                                (ms == best["ms"] and prefix == best["round"]
                                 and key < (best["seed"], best["primary_seat"]))):
                            best.update(ms=ms, round=prefix, seed=seed, primary_seat=seat,
                                        actor_seat=sample["Seat"], turn=sample["Turn"], index=index)
                for role in ROLES:
                    # timed_result 按时序累加并已核对每座恰有一次换牌。
                    turns[role].extend(by_turn[role])
                    play[role].extend(by_turn[role][1:])
        if len(seen) != games // 2:
            raise ValueError(f"{prefix} 缺局")
        row[f"{prefix}_max_seconds"] = max(elapsed)

    for role in ROLES:
        n = len(decisions[role])
        row[f"{role}_avg_decision_ms"] = counts[role]["ms"] / n if n else None
        row[f"{role}_search_stops"] = counts[role]["stopped"]
        for name, samples in (("decision", decisions), ("turn", turns), ("play_turn", play)):
            row[f"{role}_{name}s"] = len(samples[role])
            row.update({f"{role}_{name}_{k}": v for k, v in percentiles(samples[role]).items()})

    check_report(folder, row)
    seconds = row["primary_max_seconds"] + row["opponent_max_seconds"]
    steps = sum(map(len, decisions.values()))
    # 每轮并行分片并非同时启动，最慢片之和只能近似两轮引擎耗时。
    row.update(estimated_engine_s=seconds, estimated_engine_games_h=3600 * games / seconds)
    row.update(resources(folder.with_name(folder.name + ".time"), games, seconds))
    row["decisions_per_second"] = steps / row["wall_s"] if row["wall_s"] else None
    for role, best in slowest.items():
        row.update({f"{role}_decision_max_{k}": v for k, v in best.items()})
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="已完成的双模型对战目录，每个目录一行")
    runs = parser.parse_args(argv).runs
    if len({p.name for p in runs}) != len(runs) or len({p.resolve() for p in runs}) != len(runs):
        parser.error("对战目录及名称不能重复")
    rows = [summarize(p) for p in runs]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()

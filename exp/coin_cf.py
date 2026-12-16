"""P4 第 2 回合用币后结束的 16 个根，核对前缀并给原生 autostone-cf-eval 制作配对。

seeds 从 coin_probe --audit 的公开策略目标取种子。cases 读取每个种子单路自弈的
rollout-SEED.jsonl 和 ev-SEED.jsonl。report 比较同快照的继续/继续、继续/结束。
只生成离线核对资料，不启动引擎。原始选择保留，两个分支均从用币后的下一步开始。
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean as average, stdev

from check_matchups import _check_bindings, offline_rollout_shards, read_shard
from decision_probe_causality import check_cursors
from deck_pool import read_plan


TYPES = ("PLAY_CARD", "MINION_ATTACK", "HERO_ATTACK", "HERO_POWER", "CHOOSE", "END_TURN",
         "ACTIVATE_OLD_GOD", "TRADE_CARD", "ACTIVATE_LOCATION", "PREPARE_CARD")


def selected(audit):
    out = {}
    for row in audit["rows"]:
        actions, end = row["actions"], row["chosen"]
        if len(actions) == 1 or actions[end]["ActionType"] != 5:
            continue
        key = row["seed"], row["primary_seat"]
        if (key in out or row["q_top"] != [end] or min(row["visits"]) <= 0
                or len(row["target_top"]) != 1 or actions[row["target_top"][0]]["ActionType"] == 5
                or len(row["prior_top"]) != 1 or actions[row["prior_top"][0]]["ActionType"] == 5):
            raise ValueError(f"Unexpected coin audit at {key}")
        for scores, top in (("q_logits", "q_top"), ("completed_q_target", "target_top")):
            values = row[scores]
            if len(values) != len(actions) or [i for i, v in enumerate(values) if v == max(values)] != row[top]:
                raise ValueError(f"Inconsistent {scores} at {key}")
        out[key] = row
    return out


def action_fields(action):
    kind = action["ActionType"]
    if not 0 <= kind < len(TYPES):
        raise ValueError(f"Unmapped action type {kind}")
    return TYPES[kind], action["SourceCardId"], action["TargetCardId"]


def prefix(game, cursor):
    check_cursors(game)
    opening = sorted(game["Turn0Samples"], key=lambda s: s["Seat"])
    eot = [s for s in game["EotSamples"] if s["EventCursor"] <= cursor]
    steps = []
    for step in game["Steps"]:
        if step["EventCursor"] > cursor:
            break
        if step.get("OppHandIds") is not None or step.get("OppDeckCounts") is not None:
            raise ValueError("Privileged rollout")
        steps.append(tuple(step[k] for k in ("Seat", "Turn", "EventCursor", "State", "Actions", "ChosenIdx")))
    if len(steps) < 2 or steps[-1][2] != cursor:
        raise ValueError("Missing post-coin decision")
    actor = steps[-1][0]
    event = game[f"EventsSeat{actor}"][steps[-2][2]]
    if ([s["Seat"] for s in opening] != [1, 2]
            or any(s["State"]["Dense128"][33] != int(s["Seat"] != actor) for s in opening)
            or steps[-2][:2] != (actor, 2)
            or steps[-1][1] != 2 or event["EventType"] != 1 or event["SourceCardId"] != "GAME_005"
            or not event["IsOwn"] or event["Delta6"][0] >= 0):
        raise ValueError("Wrong initiative or coin event")
    for state in [*(s["State"] for s in opening + eot), *(s[3] for s in steps)]:
        dense = state["Dense128"]
        if len(dense) != 128 or any(dense[84:89]) or dense[98]:
            raise ValueError("Unmasked private features")
        _check_bindings(state["Tokens"])
    # 两座分别按当时的公开历史比对。游标之后的动作和本局胜负不参与选根。
    return opening, eot, steps, game["EventsSeat1"][:cursor], game["EventsSeat2"][:cursor]


def rerun(work, seed):
    games = list(map(json.loads, read_shard(work / f"rollout-{seed}.jsonl")))
    if len(games) != 2 or {g["Seat"] for g in games} != {1, 2}:
        raise ValueError("Missing paired rerun")
    # EV 日志没有主座字段。每个种子独立单路执行，按写盘顺序关联同号镜像牌组。
    logs = [r for r in map(json.loads, read_shard(work / f"ev-{seed}.jsonl")) if r["Turn"] == 2]
    roots = [(g, s) for g in games for s in g["Steps"] if s["Turn"] == 2 and len(s["Actions"]) > 1]
    if len(roots) != len(logs):
        raise ValueError("Missing or extra turn-2 EV record")
    by_root, ordinal = {}, Counter()
    for (g, step), ev in zip(roots, logs, strict=True):
        actor = step["Seat"]
        decks = g["Primary"], g["Opponent"]
        if actor != g["Seat"]:
            decks = decks[::-1]
        if ((ev["Seed"], ev["Seat"], ev["Primary"], ev["Opponent"]) != (seed, actor, *decks)
                or ev["GumbelScale"] or ev["EvPriorLambda"] or ev["LegalCount"] != len(step["Actions"])
                or ev["EvTopIdx"] != step["ChosenIdx"] or ev["ChosenIdx"] != step["ChosenIdx"]):
            raise ValueError("Wrong EV decision")
        for name in ("PolicyTop", "EvTop", "Chosen"):
            expected = action_fields(step["Actions"][ev[name + "Idx"]])
            if expected != tuple(ev[name + part] for part in ("Type", "Src", "Tgt")):
                raise ValueError("Wrong EV action")
        key = g["Seat"], actor
        by_root[g["Seat"], step["EventCursor"]] = g, ordinal[key], ev
        ordinal[key] += 1
    return by_root


def make_cases(game, row, replay):
    seed, seat, cursor = row["seed"], row["primary_seat"], row["cursor"]
    other, ordinal, ev = replay
    for g in (game, other):
        if (g["Seed"], g["Seat"], g["GroupId"], g["Primary"], g["Opponent"]) != (
                seed, seat, 0, game["Primary"], game["Opponent"]) or g.get("Error"):
            raise ValueError("Different seat or decks")
    if prefix(game, cursor) != prefix(other, cursor):
        raise ValueError("Opening, state, history, action order or choice changed")
    step = next(s for s in game["Steps"] if s["EventCursor"] == cursor)
    if (step["Seat"] != row["seat"] or step["Actions"] != row["actions"] or step["ChosenIdx"] != row["chosen"]
            or step["SearchVisits"] != row["visits"] or step["SearchQ"] != row["q_logits"]):
        raise ValueError("Different original decision")
    # CF 的 Seat 是行动者。原排表的 Seat 是第一副牌的持有者。
    base = dict(Seed=seed, Seat=ev["Seat"], Primary=ev["Primary"], Opponent=ev["Opponent"], Turn=2,
                TurnRerankOrdinal=ordinal, ExpectedLegalCount=ev["LegalCount"],
                ExpectedPolicyTopIdx=ev["PolicyTopIdx"], ExpectedEvTopIdx=ev["EvTopIdx"],
                ExpectedChosenIdx=ev["ChosenIdx"])
    a, b = row["target_top"][0], row["chosen"]
    pair = []
    for name, second in (("same", a), ("compare", b)):
        case = dict(base, CaseId=f"{seed}-{seat}-{cursor}-{name}")
        for side, i in (("A", a), ("B", second)):
            values = (i, *action_fields(step["Actions"][i]))
            case.update(zip(("Action" + side + k for k in ("Idx", "Type", "Src", "Tgt")), values, strict=True))
        pair.append(case)
    return pair


def build(source, work, targets, plan):
    pending = targets.copy()
    cases, missing = [], {}
    for path in offline_rollout_shards(source):
        if not path.name.startswith("rollout-"):
            continue
        for game in map(json.loads, read_shard(path)):
            key = seed, seat = game["Seed"], game["Seat"]
            if key not in targets:
                continue
            if key not in pending or (game["Primary"], game["Opponent"]) != plan[seed]:
                raise ValueError(f"Duplicate or wrong game at {key}")
            row = pending.pop(key)
            try:
                replay = rerun(work, seed).get((seat, row["cursor"]))
                if replay is None:
                    raise ValueError("Target not reached")
                cases.extend(make_cases(game, row, replay))
            except (ValueError, FileNotFoundError) as error:
                missing[f"{seed}-{seat}"] = str(error)
    if pending:
        raise ValueError(f"Missing original games: {list(pending)}")
    with (work / "cases.jsonl").open("x") as output:
        for case in cases:
            print(json.dumps(case, ensure_ascii=False), file=output)
    return dict(registered=len(targets), matched=len(cases) // 2, unmatched=missing)


def summarize(rows):
    # 和局留在分母，不用 CF 内置的半胜。复用同一局面的全部重放都按原种子聚类。
    if not rows:
        return dict(pairs=0)
    diff = [int(a == seat) - int(b == seat) for _, seat, a, b in rows]
    mean = sum(diff) / len(diff)
    sums = defaultdict(float)
    for (seed, *_), delta in zip(rows, diff, strict=True):
        sums[seed] += delta - mean
    n = len(sums)
    half = 1.96 * math.sqrt(n / (n - 1) * sum(s * s for s in sums.values())) / len(rows) if n > 1 else None
    counts = Counter(seed for seed, *_ in rows)
    by_seed = [mean + total / counts[seed] for seed, total in sums.items()]
    equal = average(by_seed)
    spread = 1.96 * stdev(by_seed) / math.sqrt(n) if n > 1 else None
    return dict(pairs=len(rows), seeds=n, continue_wins=sum(a == seat for _, seat, a, _ in rows),
                end_wins=sum(b == seat for _, seat, _, b in rows),
                continue_draws=sum(a == 0 for _, _, a, _ in rows), end_draws=sum(b == 0 for _, _, _, b in rows),
                gained=diff.count(1), lost=diff.count(-1), win_rate_delta=mean,
                ci95=None if half is None else [mean - half, mean + half],
                equal_seed_delta=equal, equal_seed_ci95=None if n == 1 else [equal - spread, equal + spread])


def report(cases, results, replicates):
    expected = {c["CaseId"]: c for c in cases}
    if not expected or len(expected) != len(cases):
        raise ValueError("Missing or duplicate cases")
    received, errors = {}, {}
    for result in results:
        name = result["CaseId"]
        if name not in expected:
            raise ValueError(f"Unknown result {name}")
        case = expected[name]
        if any(result[k] != v for k, v in case.items() if not k.startswith("Expected")):
            raise ValueError(f"Wrong forced action or case identity at {name}")
        if result.get("Error"):
            errors[name] = result["Error"]
            continue
        i = result["Replicate"]
        if (not 0 <= i < replicates or (name, i) in received
                or any(result["Winner" + s] not in (0, 1, 2) for s in "AB")):
            raise ValueError(f"Invalid or duplicate replicate at {name}/{i}")
        if result["ExactReplayMatch"] is not True:
            errors[name] = "Rerank indices changed"
        received[name, i] = [tuple(result[k + s] for k in ("Winner", "Turns", "Steps")) for s in "AB"]

    original, reseeded = [], []
    distinct, unique_original, unique_reseeded = {}, [], []
    for case in cases:
        name = case["CaseId"]
        if name.endswith("-same"):
            continue
        control = name.removesuffix("-compare") + "-same"
        same = dict(case, CaseId=control)
        for field in ("Idx", "Type", "Src", "Tgt"):
            same["ActionB" + field] = case["ActionA" + field]
        if (expected.get(control) != same or case["ActionAType"] == "END_TURN"
                or case["ActionBType"] != "END_TURN" or case["ActionBIdx"] != case["ExpectedChosenIdx"]):
            raise ValueError(f"Invalid same-action control or original choice at {name}")
        # 镜像同牌表换座后可能再次提交相同的续局。原始位置照计，另报每个相同请求只取一次的结果。
        key = tuple(sorted((k, v) for k, v in case.items() if k != "CaseId"))
        first = distinct.setdefault(key, name)
        for i in range(replicates):
            if (control, i) not in received or (name, i) not in received:
                errors.setdefault(name, f"Missing pair at replicate {i}")
                continue
            x, y = received[control, i]
            a, b = received[name, i]
            if not x == y == a:
                errors[name] = f"Same-action outcomes differ at replicate {i}"
            row = case["Seed"], case["Seat"], a[0], b[0]
            (original if i == 0 else reseeded).append(row)
            if first == name:
                (unique_original if i == 0 else unique_reseeded).append(row)
            elif received.get((first, i)) != [a, b]:
                errors[name] = f"Duplicate request outcomes differ at replicate {i}"
    if errors:
        return dict(valid=False, errors=errors)
    if len(original) * 2 != len(cases):
        raise ValueError("Incomplete same-action controls")
    return dict(valid=True, original=summarize(original), reseeded=summarize(reseeded),
                unique_original=summarize(unique_original), unique_reseeded=summarize(unique_reseeded),
                pooled=summarize(original + reseeded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    for name in ("seeds", "cases"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--source", type=Path, required=True)
        cmd.add_argument("--audit", type=Path, required=True)
        if name == "cases":
            cmd.add_argument("--work", type=Path, required=True)
    cmd = sub.add_parser("report")
    cmd.add_argument("--work", type=Path, required=True)
    cmd.add_argument("--results", type=Path, required=True)
    cmd.add_argument("--replicates", type=int, choices=range(1, 17), default=16)
    args = parser.parse_args()
    if args.op == "report":
        cases = list(map(json.loads, read_shard(args.work / "cases.jsonl")))
        summary = report(cases, map(json.loads, read_shard(args.results)), args.replicates)
        print(json.dumps(dict(registered=16, matched=len(cases) // 2, complete=len(cases) == 32, **summary), indent=2))
        return int(not summary["valid"] or len(cases) != 32)

    decks = {}
    source = args.source
    plan = read_plan(source / "plan.json", decks)
    saved = json.loads((source / "plan.json").read_text())
    population = {d["Label"]: d["Code"] for d in saved["Decks"]}
    if (len(population) != 100 or json.loads((source / "population.json").read_text()) != population
            or set(plan) != set(range(9397000, 9397128))):
        raise ValueError("Expected the original 9397000 Top100 plan and population")
    data = json.loads(args.audit.read_text())
    audit = data.get("audit", data)
    targets = selected(audit)
    if (len(targets) != 16 or not audit["policy"]["bf16"]
            or any("JAIL_504" in decks[label].main for seed, _ in targets for label in plan[seed])):
        raise ValueError("Expected all 16 ordinary P4 roots from the BF16 audit")
    if args.op == "seeds":
        print(*sorted({s for s, _ in targets}), sep="\n")
        return 0
    result = build(source, args.work, targets, plan)
    print(json.dumps(result, indent=2))
    return int(bool(result["unmatched"]))


if __name__ == "__main__":
    raise SystemExit(main())

"""第十三批 8192 局或第十四批 5 万局的同帧检查与双服务实战。仅由主控在独占窗口运行。"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from bench_recent_duel import deck_preparation, fields, model_info, require


HERE = Path(__file__).resolve().parent
MODELS = ("mixed-flat", "lexquery")
FIRST = 9410000
DEFAULT_SOURCE = (43, 8192)


def pressure_pairs(games, plan, cards):
    """每副牌取同一局同一座的真实多动作决策和估值，按服务实际牌表键去重。"""
    chosen, seen = {}, set()
    for game in games:
        seed, seat = game["Seed"], game["Seat"]
        require(seed % 10 and seat in (1, 2) and (seed, seat) not in seen and not game.get("Error")
                and game["GroupId"] == 0 and plan.get(seed) == (game["Primary"], game["Opponent"]),
                "选入验证种子、重复局或排表不符")
        seen.add((seed, seat))
        for actor in (1, 2):
            label = plan[seed][int(actor != seat)]
            key = cards[label]
            if key in chosen:
                continue
            steps = [s for s in game["Steps"] if s["Seat"] == actor and 1 < len(s["Actions"]) <= 256]
            values = [s for s in game["EotSamples"] if s["Seat"] == actor]
            if not steps or not values:
                continue
            events = game[f"EventsSeat{actor}"]
            pair = {}
            for op, rows in ((2, values), (3, steps)):
                sample = rows[len(rows) // 2]
                cursor = sample["EventCursor"]
                require(type(cursor) is int and 0 <= cursor <= len(events), "训练事件游标不符")
                pair[op] = sample, label, events[:cursor]
            chosen[key] = pair, (seed, seat, actor)
            if len(chosen) == 36:
                # 所有形状都包含第 0 副。宽度至少 16 时，8,060 行 BF16 已超过 64 MiB。
                order = sorted(chosen, key=len, reverse=True)
                require(len(order[0]) >= 16, "牌表宽度不足以触发淘汰")
                return tuple(zip(*(chosen[k] for k in order)))
    raise ValueError("单片训练偏移不足 36 副不同牌表，不复制或混用留出")


def packages(build, runs, label, source=DEFAULT_SOURCE):
    batch, games = source
    policy = runs / f"strict{batch}-{games}-seed42" / f"export-{label}" / "policy.pt"
    baseline = runs / "r12a-18" / "policy.pt"
    previous = fields(runs / f"duel{batch}-{games}-42-search-standard-{label}-{FIRST}")
    if batch == 48:
        expected = dict(first=str(FIRST), seeds="1024", shards="8", workers="6", search_mode="gumbel",
                        rollout_k="16", lethal_k="64", lethal_ms="0", mull_draws="4", plan_reuse="1",
                        mulligan_only="0", AUTOSTONE_BENCH_CLIENT_CACHE="1",
                        HEARTHPILOT_DECK_PREP="1", HEARTHPILOT_DECK_GRAPHS="0")
        require(expected.items() <= previous.items() and "duel_turn_ms" not in previous,
                "第十四批参考实战不是同预算的固定搜索")
    meta, mode = model_info(policy)
    other, base_mode = model_info(baseline)
    flat = label == "mixed-flat"
    require(mode == b"deck_v2" and meta["token_init"] == "both"
            and meta["action_head"] == ("flat" if flat else "query")
            and meta.get("card_init") == (None if flat else "lexical")
            and (flat or meta["card_seed"] == 42) and base_mode == b"none_v2"
            and other["history_mode"] == "none" and not other.get("use_deck_context")
            and all(x["static_weights"] and x["mask_hand_age"] for x in (meta, other)), "包身份不符")
    require(policy.samefile(previous["candidate"]) and baseline.samefile(previous["baseline"])
            and (build / "cpp/Experiment").samefile(previous["engine"])
            and (build / "policy_server").samefile(previous["policy_server"])
            and previous["candidate_preparation"] == deck_preparation(meta, True)
            and previous["baseline_preparation"] == "unsupported", "与参考实战清单不符")
    return policy, baseline


def invoke(command, log, env):
    with log.open("x") as file:
        status = subprocess.run(command, env=env, stdout=file, stderr=subprocess.STDOUT).returncode
    require(status == 0, f"退出码 {status}，详见 {log}")
    return log.read_text().splitlines()


def check(out, inputs, build, target, shard, index, env):
    python = env["PYTHON"]
    original = build / "policy_server"
    baseline = next(iter(inputs.values()))[1]
    lines = invoke([python, "-B", "native/bench_policy_service.py", original, shard, f"r12a={baseline}",
                    "--data-index", index, "--warmup", "6", "--repeat", "24"], out / "r12a.log", env)
    data, = [json.loads(s) for s in lines if s.startswith("{")]
    require(data["training_only"] and data["reference"] == "self" and len(data["cases"]) == 10,
            "R12a 原服务训练输入不符")
    rows = {"r12a": {"original": data["cases"]}}
    pressure = None
    for label, (policy, _) in inputs.items():
        lines = invoke(["bash", HERE / "check_compact_decks.sh", original, target, policy, shard, index],
                       out / f"{label}.log", env)
        require(lines[-1] == "COMPACT_DECK_OK 3 x 1266 frames 21004 rows training+synthetic", "未完成同帧对照")
        source, = [json.loads(s[9:]) for s in lines if s.startswith("TRAINING ")]
        if pressure is None:
            pressure = source["pressure"]
        require(data["games"] == source["fixed"] and pressure == source["pressure"], "训练偏移发生变化")
        cases = {}
        for line in lines:
            if line.startswith("FIXED "):
                _, arm, raw = line.split(" ", 2)
                cases[arm] = json.loads(raw)
            if line.startswith(("CACHE ", "ROTATE ", "COMPACT_DECK_OK ")):
                print(label, line, flush=True)
        require(set(cases) == {"original", "A", "B"} and all(len(v) == 10 for v in cases.values()), "缺计时批次")
        rows[label] = cases
    (out / "service.json").write_text(json.dumps(rows, indent=2))


def duel_cost(label, path):
    from collections import Counter
    summary = json.loads((path / "summary.json").read_text())
    row = dict(model=label, arm=summary["arm"], changed=summary["changed_from_first"], **summary["costs"])
    counts = Counter()
    for phase in summary["service"]["candidate"].values():
        counts.update({k: phase[k] for k in ("rows", "batches", "unprepared")})
        counts.update({k: v for k, v in phase["storage"].items() if k not in ("calls", "retained_bytes")})
    for role in ("candidate", "baseline"):
        row[f"{role}_first_timeouts"] = summary[role]["first_timeouts"]
    return row | dict(counts) | dict(miss_rate=counts["misses"] / counts["batches"],
                                     encoded_per_row=counts["encoded"] / counts["rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "fixed", "timed"))
    for name in ("build", "target", "runs", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--model", choices=MODELS, help="默认两包依次运行")
    parser.add_argument("--batch14-50k", dest="source", action="store_const", const=(48, 50000),
                        default=DEFAULT_SOURCE, help="同时切换到 run48 的五万局导出、实战清单、训练索引和 13 张排表")
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--order", choices=("A", "AB", "ABBA"), default="ABBA", help="可先用 A 确认实战是否清空缓存")
    args = parser.parse_args()
    build, target, runs = (p.resolve(strict=True) for p in (args.build, args.target, args.runs))
    require(not target.samefile(build / "policy_server") and 8 <= args.seeds <= 1024, "服务或种子范围不符")
    labels = [args.model] if args.model else MODELS
    inputs = {label: packages(build, runs, label, args.source) for label in labels}
    batch, games = args.source
    training_seeds = games // 2
    plans = [runs / f"strict{batch}-{9000000 + i}-{min(2048, training_seeds - i)}" / "plan.json"
             for i in range(0, training_seeds, 2048)]
    shard = plans[0].parent / "rollout-0.jsonl.zst"
    index = runs / f"index-strict{batch}-{games}/data.pt"
    out = args.out.resolve()
    env = os.environ | dict(PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                            OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TMPDIR=str(out),
                            HEARTHPILOT_DECK_PREP="1", HEARTHPILOT_DECK_GRAPHS="0")
    # 跨窗口复用同帧检查时，不能换掉模型、对手、服务或排表。
    paths = [target, build / "policy_server", build / "cpp/Experiment", *plans, shard, index]
    receipts = {label: [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in (*paths, *pair)]
                for label, pair in inputs.items()}
    receipt = out / "checked.json"
    if args.phase == "check":
        out.mkdir(exist_ok=True)
        check(out, inputs, build, target, shard, index, env)
        with receipt.open("x") as file:
            json.dump(receipts, file)
        print("COMPACT_CHECK_OK", *labels, out)
        return
    checked = json.loads(receipt.read_text())
    require(all(checked.get(k) == r for k, r in receipts.items()), "运行包或输入已变化，需在新目录重做同帧检查")
    clock = ["--turn-budget-ms", "500"] if args.phase == "timed" else []
    for label, (policy, baseline) in inputs.items():
        dest = out / f"{args.phase}-{label}-{args.seeds}-{args.order}"
        lines = invoke([sys.executable, "-B", HERE / "bench_recent_duel.py", build, target, policy, baseline,
                        dest, "--training", *plans, "--first", str(FIRST), "--seeds", str(args.seeds),
                        "--shards", "8", "--workers", "6", "--compact-decks", "--order", args.order, *clock],
                       dest.with_suffix(".log"), env)
        mode = "scheduled" if clock else "posthoc"
        require(lines[-1] == f"COMPACT_DUEL_OK {mode} {args.order} 8 6 {4*args.seeds} games per arm",
                "实战结束标记、调度或局数不符")
        rows = [duel_cost(label, dest / f"{i}-{arm}") for i, arm in enumerate(args.order, 1)]
        with dest.with_suffix(".csv").open("x") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(label, *[s for s in lines if not s.startswith("{")], dest.with_suffix(".csv"), sep="\n", flush=True)


if __name__ == "__main__":
    main()

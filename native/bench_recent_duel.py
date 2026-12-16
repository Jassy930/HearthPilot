"""独立目录运行配对实战，在预热后和两轮间采集服务计数。默认固定搜索。"""
import argparse
from collections import Counter
import csv
from itertools import islice
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
from zipfile import ZipFile

from bench_recent_compare import counters


PHASES = ("warm", "primary", "opponent")
ROLES = ("candidate", "baseline")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(run):
    with (run / "duel-run.tsv").open(newline="") as f:
        pairs = list(csv.reader(f, dialect="excel-tab", strict=True))
    info = dict(pairs)
    require(len(info) == len(pairs) and info["candidate_port"] != info["baseline_port"], "角色清单或端口错误")
    return info


def control(port, command):
    body = b"\0" + json.dumps({"op": command}, separators=(",", ":")).encode()
    with socket.create_connection(("127.0.0.1", int(port)), timeout=20) as s, s.makefile("rb") as f:
        s.sendall(struct.pack(">I", len(body)) + body)
        size, = struct.unpack(">I", f.read(4))
        answer = f.read(size)
    require(len(answer) == size and answer[:1] == b"\0", "服务控制帧不完整")
    return json.loads(answer[1:])


def model_info(path):
    with ZipFile(path) as z:
        name, = [n for n in z.namelist() if n.endswith("/extra/vocab.json")]
        meta = json.loads(z.read(name))
        mode = z.read(name.removesuffix("vocab.json") + "preprocess").split()[1]
    return meta, mode


def deck_preparation(meta, compact):
    pair = meta["action_head"], meta["public_history"]
    require(pair == ("query", "recent") or (compact and pair == ("flat", "public_counts")),
            "候选动作头或公开历史模式不符")
    return "flat_v1 " + pair[1]


def snapshot(run, phase):
    require(phase in PHASES, "未知轮次")
    info = fields(run)
    data = {}
    for role in ROLES:
        port = info[role + "_port"]
        if phase == "warm":
            meta, mode = model_info(info[role])
            require(meta == control(port, "vocab"), f"{role} 词表或服务元数据不符")
            public = role == "candidate"
            require(meta["static_weights"] and meta["mask_hand_age"] and (
                mode == b"deck_v2" and meta["history_mode"] == "public" and meta["use_deck_context"] if public else
                mode == b"none_v2" and meta["history_mode"] == "none" and not meta.get("use_deck_context")
            ), f"{role} 导出包模式不符")
            if public:
                deck_preparation(meta, "HEARTHPILOT_COMPACT_DECK_CACHE" in info)
        data[role] = control(port, "stats")
    with (run / f"{phase}.stats").open("x") as output:
        json.dump(data, output)


def driver(source, compact=False, early=False):
    # 只在独立副本固定对手的原服务。角色表另记该路径，不能把它算到候选服务名下。
    def once(needle, replacement):
        nonlocal source
        require(source.count(needle) == 1, f"sample.sh 已变化，找不到唯一插入点 {needle}")
        source = source.replace(needle, replacement)

    start = 'start_server "$baseline" "$run/baseline.log"'
    once(start, 'policy_server="$BASELINE_SERVER" ' + start)
    field = '"policy_server=$policy_server"'
    extra = ' "HEARTHPILOT_COMPACT_DECK_CACHE=$HEARTHPILOT_COMPACT_DECK_CACHE"' if compact else ""
    if early:
        extra = ' "HEARTHPILOT_EARLY_POLICY=$HEARTHPILOT_EARLY_POLICY"'
    once(field, field + ' "baseline_policy_server=$BASELINE_SERVER"' + extra)
    for phase in PHASES:
        warm = phase == "warm"
        prefix = '    paired_duel "$run/warm"' if warm else f"        sample {phase} "
        line, = [s for s in source.splitlines(True) if s.startswith(prefix)]
        hook = f'"$PY" "$PROBE" snapshot "$run" {phase}'
        if not warm:
            hook = '    if [[ $run == "$MEASURE" ]]; then ' + hook + '; fi'
        once(line, line + "    " + hook + "\n")
    return source


def client_counts(run, phase, shards):
    # 两轮都只有 R12a 无历史端会在 Dispose 时输出一行。
    cache = Counter()
    seconds = []
    for i in range(shards):
        lines = (run / f"{phase}-{i}.log").read_text().splitlines()
        summary, = [json.loads(s) for s in lines if s.startswith('{"games":')]
        seconds.append(summary["seconds"])
        line, = [s for s in lines if s.startswith("AutoStone bench client cache")]
        match = re.fullmatch(r"AutoStone bench client cache slot=0 batches=(\d+) rows=(\d+) "
                             r"cache_hits=(\d+) batch_hits=(\d+) server_rows=(\d+)", line)
        require(match, line)
        batches, rows, hits, same, sent = map(int, match.groups())
        require(rows >= batches > 0 and rows == hits + same + sent, "分片缓存行数不符")
        cache.update(batches=batches, rows=rows, cache_hits=hits, batch_hits=same, server_rows=sent)
    return cache, max(seconds)


def profile(line, result):
    values = iter(map(int, line.split()))

    def read(keys):
        names = keys.split()
        fields = dict(zip(names, islice(values, len(names)), strict=True))
        require(min(fields.values()) >= 0, "诊断计数为负")
        return fields

    p = read("polls mixed clears collect_ns policy_ns value_ns send_ns deck_host_ns")
    ops = p["ops"] = {i: read("frames rows forward_ns other_ns") for i in ("root", "value", "branch")}
    total = Counter()
    for name in ("policy", "value"):
        bins = p[name] = {}
        lower, rows, ns = 1, 0, 0
        for upper in (8, 32, 64, 128, 256):
            cell = read("blocks rows ns prepared misses miss_ns encoded")
            n, b, m = cell["rows"], cell["blocks"], cell["misses"]
            require(lower*b <= n <= upper*b and cell["prepared"] <= n and m <= b
                    and m <= cell["encoded"] <= min(n, upper*m) and cell["miss_ns"] <= cell["ns"],
                    "批量或牌表编码统计异常")
            bins[f"{lower}-{upper}"] = cell
            lower = upper + 1
            total.update(cell)
            rows += n
            ns += cell["ns"]
        expected = ops["value"]["rows"] if name == "value" else ops["root"]["rows"] + ops["branch"]["rows"]
        require(rows == expected and ns <= p[name + "_ns"], f"{name} 帧和批次不符")
    require(next(values, None) is None and 0 < p["polls"] <= total["blocks"] - p["mixed"]
            and p["mixed"] <= p["polls"] and p["clears"] <= total["misses"] and p["deck_host_ns"] <= total["ns"]
            and all(o["other_ns"] <= o["forward_ns"] and o["frames"] <= o["rows"] for o in ops.values())
            and ops["root"]["frames"] == ops["root"]["rows"] and total["blocks"] == result["batches"]
            and total["rows"] == result["rows"] and total["prepared"] == result["prepared"], "诊断与服务快照不符")
    return p


def storage_delta(before, after, enabled, batches, rows):
    # 最后一列是各时点实际留存量，清空时会回落。其余计数从进程启动累计。
    def read(line):
        keys = "enabled calls misses encoded clears copies copied_bytes saved_bytes retained_bytes"
        x = dict(zip(keys.split(), map(int, line.split()), strict=True))
        require(min(x.values()) >= 0 and x.pop("enabled") == int(enabled)
                and x["retained_bytes"] <= 64 * 1024**2, "起始牌表缓存开关或容量异常")
        return x

    a, b = read(before), read(after)
    d = {k: b[k] - a[k] for k in b if k != "retained_bytes"}
    require(min(d.values()) >= 0 and d["calls"] == batches and d["clears"] + d["copies"] <= d["misses"] <= batches
            and d["misses"] <= d["encoded"] <= min(rows, d["misses"] * 256)
            and (enabled or not d["copies"]) and bool(d["copies"]) == bool(d["copied_bytes"]) == bool(d["saved_bytes"])
            and (d["clears"] or b["retained_bytes"] >= a["retained_bytes"]), "牌表重算与批次数不符")
    return d | {"retained_bytes": b["retained_bytes"]}


def early_delta(before, after, enabled, batches, rows):
    def read(line):
        keys = "enabled mixed roots branches values sent deferred failed"
        x = dict(zip(keys.split(), map(int, line.split()), strict=True))
        require(min(x.values()) >= 0 and x.pop("enabled") == int(enabled) and not x["failed"],
                "提前回包开关不符或连接出错")
        return x

    a, b = read(before), read(after)
    d = {k: b[k] - a[k] for k in b}
    policies = d["roots"] + d["branches"]
    require(min(d.values()) >= 0 and 0 < d["mixed"] <= min(policies, d["values"], batches // 2)
            and policies + d["values"] <= rows and d["sent"] + d["deferred"] == enabled * policies
            and (not enabled or d["sent"]), "未覆盖混合轮或提前回包计数异常")
    return d


def service_counts(run, role, arm, stats, compact=False, early=False):
    log = (run / ("server.log" if role == "candidate" else "baseline.log")).read_text()
    port, = re.findall(r"^READY (\d+)$", log, re.M)
    require(port == fields(run)[role + "_port"], "服务端口不符")
    prepared, recent = counters(log)
    traces = re.findall(r"^Deck profile (.+)$", log, re.M)
    storage = re.findall(r"^Deck storage (.+)$", log, re.M)
    replies = re.findall(r"^Deck early (.+)$", log, re.M)
    prep = role == "candidate" and arm != "C"
    split = role == "candidate" and arm == "B" and not (compact or early)
    require(len(prepared) == 3 * prep and len(recent) == 3 * split and len(traces) == 3 * (prep and arm == "P")
            and len(storage) == 3 * (compact and role == "candidate")
            and len(replies) == 3 * (early and role == "candidate")
            and log.splitlines().count("Recent graph enabled") == int(split), f"{role} 服务快照缺失或选路错误")
    rounds = {}
    for i, phase in enumerate(PHASES[1:], 1):
        before, after = stats[i-1][role], stats[i][role]
        result = {k: after[k] - before[k] for k in ("rows", "batches", "ties", "fallback", "graphs")}
        n, b = result["rows"], result["batches"]
        require(0 < b <= n <= 256*b and min(result.values()) >= 0, f"{role} 统计异常")
        result["rows_per_batch"] = n / b
        if role == "candidate":
            require(result["ties"] == result["graphs"] == 0 and result["fallback"] == n,
                    "deck_v2 原尺寸路径不符")
        if prep:
            ready = prepared[i] - prepared[i-1]
            require(0 <= ready <= n, "预处理计数异常")
            result.update(prepared=ready, unprepared=n-ready)
        if traces:
            result["profile"] = profile(traces[i], result)
        if storage:
            result["storage"] = storage_delta(storage[i-1], storage[i], arm == "B", b, n)
        if replies:
            result["early"] = early_delta(replies[i-1], replies[i], arm == "B", b, n)
        if split:
            calls, captures, replays = (x-y for x, y in zip(recent[i], recent[i-1]))
            require(0 <= captures + replays <= calls <= min(ready, b) and min(captures, replays) >= 0
                    and n <= 32*calls + 256*(b-calls)
                    and (ready < n or n >= calls + 33*(b-calls)), "拆图计数异常")
            result.update(calls=calls, captures=captures, replays=replays)
        rounds[phase] = result
    return rounds


def games(run, records, budget=0):
    result = {}
    for phase in PHASES[1:]:
        for g in records(run.glob(f"{phase}-*.jsonl")):
            key = phase, g["Seed"], g["Seat"], g["FirstSeat"]
            require(key not in result and g.get("ScheduledTurnMs", 0) == budget and not g.get("Error"),
                    "重复、调度不符或错误局")
            for k in ("AvgDecisionMs", "MaxDecisionMs", "AvgTurnMs", "MaxTurnMs"):
                g.pop(k, None)
            for event in g["DecisionTimes"]:
                event.pop("Ms")
            result[key] = g
    return result


def run(args):
    sys.path.insert(0, str(Path("exp").resolve()))
    from audit_search_logs import audit
    from duel_report import duel_conditions, records

    build, out = args.build.resolve(), args.out.resolve()
    original, target = (build / "policy_server").resolve(strict=True), args.target.resolve(strict=True)
    q, r = args.query.resolve(strict=True), args.baseline.resolve(strict=True)
    require(not original.samefile(target) and not q.samefile(r), "需要两套不同服务和两个不同模型")
    require(args.seeds >= args.shards >= 1 and args.workers >= 1, "无效并发或种子数")
    require(all(path.is_file() for path in args.training), "缺少训练排表")
    check = build / "check_matchups_zstd"
    if not check.exists():
        check = build / "check_matchups"
    pool = Path("native/hsguru-37.2.2-20261214.tsv").resolve(strict=True)
    compact, early = args.compact_decks, args.early_policy
    isolated = compact or early
    require(not isolated or set(args.order) <= {"A", "B"}, "独立对照只支持 A/B，禁止叠加其他实验")
    switch = "HEARTHPILOT_EARLY_POLICY" if early else "HEARTHPILOT_COMPACT_DECK_CACHE"
    preparation = deck_preparation(model_info(q)[0], compact)
    budget = args.turn_budget_ms or 0
    mode = "scheduled" if budget else "posthoc"
    limit = ["--turn-budget-ms", str(budget)] if budget else []
    script = driver(Path("native/sample.sh").read_text(), compact, early)
    out.mkdir()
    previous, reference, plan = {}, None, None
    table = []
    for i, arm in enumerate(args.order, 1):
        label = f"{i}-{arm}"
        root = out / label
        sample = root / "sample"
        local = root / "native/build"
        local.mkdir(parents=True)
        server = target if isolated or arm in ("B", "P") else original
        for name, path in (("cpp", build / "cpp"), ("matchups", build / "matchups"),
                           ("check_matchups", check), ("policy_server", server)):
            (local / name).symlink_to(path.resolve(strict=True))
        launch = root / "native/sample.sh"
        launch.write_text(script)
        prep = "0" if arm == "C" else "1"
        env = os.environ | dict(BASELINE_SERVER=str(original), PROBE=str(Path(__file__).resolve()), PY=sys.executable,
                                MEASURE=str(sample), TMPDIR=str(root), PYTHONDONTWRITEBYTECODE="1",
                                HEARTHPILOT_DECK_PREP=prep, HEARTHPILOT_DECK_GRAPHS="0",
                                OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        if isolated:
            env[switch] = str(int(arm == "B"))
            env["LC_ALL"] = "C"
        timing = ["-v"] if isolated else ["-f", "%e %U %S %M"]
        with (root / "sample.log").open("x") as f:
            subprocess.run(["/usr/bin/time", *timing, "-o", root / "sample.time", "bash", launch,
                            *limit, "--duel", q, r, sample, "100", str(args.first), str(args.seeds), str(args.shards),
                            str(args.workers), pool], env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        expected = dict(engine=str((build / "cpp/Experiment").resolve()), policy_server=str(server),
                        baseline_policy_server=str(original), candidate=str(q), baseline=str(r),
                        first=str(args.first), seeds=str(args.seeds), workers=str(args.workers), shards=str(args.shards),
                        search_mode="gumbel", rollout_k="16", lethal_k="64", lethal_ms="0", mull_draws="4",
                        plan_reuse="1", mulligan_only="0", HEARTHPILOT_DECK_PREP=prep, HEARTHPILOT_DECK_GRAPHS="0",
                        AUTOSTONE_BENCH_CLIENT_CACHE="1", candidate_preparation="off" if arm == "C" else preparation,
                        baseline_preparation="off" if arm == "C" else "unsupported")
        if isolated:
            expected[switch] = env[switch]
        require(expected.items() <= fields(sample).items()
                and duel_conditions(sample).get("duel_turn_ms") == (str(budget) if budget else None),
                "实际运行条件不符")
        current = (sample / "plan.json").read_bytes()
        if plan is None:
            plan = current
        require(plan == current and not (sample / "population.json").exists(), "正式排表或公共牌池变化")
        paired = ["--compare-run", previous[arm]] if arm in previous else []
        with (sample / "report.json").open("x") as f:
            subprocess.run([sys.executable, "-B", "exp/duel_report.py", sample / "plan.json",
                            "--training", *args.training, *paired, "--turn-budget-ms", "500",
                            "--primary", *sorted(sample.glob("primary-*.jsonl")),
                            "--opponent", *sorted(sample.glob("opponent-*.jsonl"))], stdout=f, check=True)
        report = json.loads((sample / "report.json").read_text())
        clock = report["turn_budget"]
        require(not report["errors"] and clock["mode"] == mode and report["total"]["games"] == 4*args.seeds
                and (budget or all(not clock[role]["search_stops"] for role in ROLES)), "调度或局数不符")
        observed = games(sample, records, budget)
        if reference is None:
            reference = observed
        require(reference.keys() == observed.keys() and len(observed) == 4*args.seeds, "座位或先手变化")
        changed = sum(reference[k] != g for k, g in observed.items())
        stats = [json.loads((sample / f"{phase}.stats").read_text()) for phase in PHASES]
        service = {role: service_counts(sample, role, arm, stats, compact, early) for role in ROLES}
        engine = 0
        for phase in PHASES[1:]:
            cache, elapsed = client_counts(sample, phase, args.shards)
            require(cache["server_rows"] <= service["baseline"][phase]["rows"], "对手送服行数不符")
            service["baseline"][phase]["client"] = cache
            engine += elapsed
        audit_log, warm = audit(sample), audit(sample / "warm")
        if isolated:
            from duel_costs import summarize
            costs = summarize(sample)
            require(costs["report_checked"] and costs["estimated_engine_s"] == engine and costs["wall_s"],
                    "分片耗时、计时文件或对战报告缺失或不一致")
            wall, user, system, rss = (costs[k] for k in ("wall_s", "user_s", "system_s", "max_process_rss_kib"))
        else:
            wall, user, system, rss = map(float, (root / "sample.time").read_text().split())
        result = dict(arm=label, engine_max_sum=engine, wall=wall, user=user, system=system, peak_kib=rss,
                      changed_from_first=changed, total=report["total"], **{mode: clock["total"]},
                      candidate=clock["candidate"], baseline=clock["baseline"], service=service,
                      audit=audit_log, warm_audit=warm)
        if isolated:
            result["costs"] = costs
            result["early_policy" if early else "compact_decks"] = arm == "B"
        (root / "summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        counts = Counter()
        for phase in PHASES[1:]:
            info = service["candidate"][phase]
            counts.update({k: v for k, v in info.items() if k not in ("profile", "storage", "early")})
            if early:
                counts.update(info["early"])
            if compact:
                counts.update({k: v for k, v in info["storage"].items() if k not in ("calls", "retained_bytes")})
            if "profile" in info:
                p = info["profile"]
                bins = [cell for side in ("policy", "value") for cell in p[side].values()]
                small = sum(p[side][width]["ns"] for side in ("policy", "value") for width in ("1-8", "9-32"))
                print("PROFILE", phase, "collect/policy/value/send/deck_host_s",
                      *(round(p[k + "_ns"]/1e9, 4) for k in ("collect", "policy", "value", "send", "deck_host")),
                      "mixed/polls", p["mixed"], p["polls"], "misses/blocks", sum(c["misses"] for c in bins),
                      info["batches"], "clears", p["clears"], "miss_blocks_s", round(sum(c["miss_ns"] for c in bins)/1e9, 4),
                      "small_blocks_s", round(small/1e9, 4), "branch_rows", p["ops"]["branch"]["rows"],
                      "policy_wait_value_request_s",
                      round((p["ops"]["root"]["other_ns"] + p["ops"]["branch"]["other_ns"])/1e9, 4))
        c = clock["candidate"]
        if early:
            print("EARLY", label, mode, "mixed/root/branch/value/sent/deferred/failed",
                  *(counts[k] for k in ("mixed", "roots", "branches", "values", "sent", "deferred", "failed")),
                  "wall_s", wall, "decision_p95_ms", round(costs["candidate_decision_p95_ms"], 3),
                  "first_timeouts/stops", c["first_timeouts"], c["search_stops"])
        if compact:
            print("STORAGE", label, mode, "misses/batches", counts["misses"], counts["batches"],
                  "encoded/rows", counts["encoded"], counts["rows"], "clears", counts["clears"],
                  "copies", counts["copies"], "copied/saved_bytes", counts["copied_bytes"], counts["saved_bytes"],
                  "decision_p95_ms", round(costs["candidate_decision_p95_ms"], 3),
                  "first_timeouts/stops", c["first_timeouts"], c["search_stops"])
        table.append((label, round(engine, 3), round(c["avg_decision_ms"], 3),
                      round(clock["baseline"]["avg_decision_ms"], 3), round(c["p95_ms"], 2), round(c["p99_ms"], 2),
                      counts["rows"], counts["batches"], round(counts["rows"] / counts["batches"], 2),
                      counts.get("unprepared", "-"), counts.get("calls", "-"), counts.get("replays", "-"),
                      changed, audit_log["affected_games"]))
        previous[arm] = sample
    print("arm engine_s query_ms r12a_ms query_turn_p95_ms query_turn_p99_ms rows batches mean_rows "
          "unprepared split_calls replays changed affected")
    for row in table:
        print(*row)
    marker = f"COMPACT_DUEL_OK {mode}" if compact else "RECENT_DUEL_OK"
    if early:
        marker = f"EARLY_DUEL_OK {mode}"
    print(marker, args.order, args.shards, args.workers, 4*args.seeds, "games per arm")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "snapshot":
        snapshot(Path(sys.argv[2]), sys.argv[3])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("build", "target", "query", "baseline", "out"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--training", nargs="+", type=Path, required=True)
        parser.add_argument("--first", type=int, default=9410000)
        parser.add_argument("--seeds", type=int, default=64)
        parser.add_argument("--shards", type=int, default=8)
        parser.add_argument("--workers", type=int, default=6)
        variant = parser.add_mutually_exclusive_group()
        variant.add_argument("--compact-decks", action="store_true",
                             help="候选两臂均使用 compact_decks.patch 独立目标，A 原存储，B 紧凑保存新增行")
        variant.add_argument("--early-policy", action="store_true",
                             help="候选两臂均使用 early_policy.patch 独立目标，A 正常回包，B 策略先回")
        parser.add_argument("--turn-budget-ms", type=int, choices=(500,), help="显式启用真实 500 毫秒调度")
        parser.add_argument("--order", choices=("A", "B", "C", "P", "AB", "ABBA", "ACCA"), default="ABBA",
                            help="A 原版预处理，B 独立拆图，C 关闭预处理。P 单独使用 deck_profile.patch 的诊断目标")
        run(parser.parse_args())

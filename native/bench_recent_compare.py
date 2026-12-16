"""用同一导出包和训练偏移，正逆序比较原始前向、牌表预处理与近期事件子图。"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ARMS = ("raw1", "prep1", "recent1", "recent2", "prep2", "raw2")
CASES = [(op, n) for op in ("Steps", "EotSamples") for n in (1, 8, 32, 128, 256)]
WARM, REPEAT = 12, 100


def counters(log):
    prepared = [int(n) for n in re.findall(r"^Deck prepared rows=(\d+)$", log, re.M)]
    recent = [tuple(map(int, t)) for t in re.findall(
        r"^Recent graph calls=(\d+) captured=(\d+) replayed=(\d+)$", log, re.M)]
    return prepared, recent


def check(arm, data, log):
    prep, split = not arm.startswith("raw"), arm.startswith("recent")
    meta = data["metadata"]
    if not (data["reference"] == "external" and data["training_only"] and data["games"]
            and all(seed % 10 and seat in (1, 2) for seed, seat in data["games"])
            and data["requested_deck_prep"] is prep and not data["requested_deck_graphs"]
            and data["warmup"] == WARM and data["repeat"] == REPEAT
            and meta["use_deck_context"] and meta["mask_hand_age"] and meta["history_mode"] == "public"
            and meta["public_history"] == "recent" and meta["prepared"] == "flat_v1 recent"
            and meta["action_head"] == "query" and len(data["batch_drift"]) == 10):
        raise ValueError(f"{arm} 训练范围、模型或选项不符")
    cases = data["cases"]
    if [(q["kind"], q["size"]) for q in cases] != CASES:
        raise ValueError(f"{arm} 方法或批量不符")
    prepared, recent = counters(log)
    if (log.splitlines().count("Deck preparation flat_v1 recent") != int(prep)
            or log.splitlines().count("Recent graph enabled") != int(split)
            or len(prepared) != 21 * prep or len(recent) != 21 * split):
        raise ValueError(f"{arm} 预处理、拆图或快照次数不符")

    def snapshot(i, size, frames, seen=0):
        rows = size * frames
        before = prepared[i-1] if prep and i else 0
        ready = prepared[i] - before if prep else 0
        if not 0 <= ready <= rows or ready % size:
            raise ValueError(f"{arm} 快照 {i} 预处理行数异常")
        if split:
            previous = recent[i-1] if i else (0, 0, 0)
            calls, captures, replays = (x-y for x, y in zip(recent[i], previous))
            if (calls != (ready // size if size <= 32 else 0)
                    or captures != int(seen < 5 <= seen + calls)
                    or replays != max(seen + calls - 5, 0) - max(seen - 5, 0)):
                raise ValueError(f"{arm} 快照 {i} 拆图计数不符")
        return ready

    measured = []
    for i, q in enumerate(cases):
        n = q["size"]
        if (q["measured"] != dict(rows=n*REPEAT, batches=REPEAT, ties=0, graphs=0, fallback=n*REPEAT)
                or [part["samples"] for part in q["inputs"]] != [REPEAT//2]*2):
            raise ValueError(f"{arm} 服务计数不符")
        warmed = snapshot(2*i, n, WARM)
        measured.append(snapshot(2*i+1, n, REPEAT, warmed // n))
    # 末次快照另含每种方法 5 个批量遍历 256 行和一次逆序。
    if prep and not 0 <= prepared[-1] - prepared[-2] <= 3072:
        raise ValueError(f"{arm} 跨批复核计数异常")
    if split:
        calls, captures, replays = recent[-1]
        if prepared[-1] == 98272 and recent[-1] != (1264, 6, 1234):
            raise ValueError(f"{arm} 全量预处理但拆图复核不完整")
        if (not 0 < replays <= calls <= 1264 or not 0 < captures <= 6
                or not captures * 5 <= calls - replays <= captures + 24):
            raise ValueError(f"{arm} 未重放或累计计数异常")
    inputs = [(q["bytes"], q["unique_rows"], q["unique_starting"], q["unique_remaining"],
               [(v["wire_widths"], v["actions"]) for v in q["inputs"]]) for q in cases]
    return (data["games"], meta, inputs, data["batch_drift"]), measured


def run(original, recent, policy, shard, index, out):
    bench = Path("native/bench_policy_service.py")
    if "--data-index" not in bench.read_text():
        raise ValueError("请在带 --data-index 的主线源码根目录执行")
    if original.samefile(recent):
        raise ValueError("需要两个独立服务")
    out.mkdir()
    env = os.environ | dict(PYTHON=sys.executable, TMPDIR=str(out), PYTHONDONTWRITEBYTECODE="1",
                            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                            HEARTHPILOT_DECK_GRAPHS="0")
    (out / "inputs.json").write_text(json.dumps(dict(original=str(original), recent=str(recent),
        model=str(policy), shard=str(shard), index=str(index)), ensure_ascii=False, indent=2))
    with (out / "smoke.log").open("x") as log:
        subprocess.run(["bash", "native/check_recent_graph.sh", original, recent, policy],
                       stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    if "RECENT_GRAPH_OK 3 x 91 frames 1519 rows" not in (out / "smoke.log").read_text().splitlines():
        raise ValueError("合成对照缺少完成标志")
    first = coverage = None
    results = []
    for arm in ARMS:
        exe = recent if arm.startswith("recent") else original
        log_path = out / (arm + ".log")
        data_path = out / (arm + ".jsonl")
        with log_path.open("x") as log, data_path.open("x") as stream:
            subprocess.run([sys.executable, "-B", bench, exe, shard, f"query={policy}", "--data-index", index,
                            "--reference", original, "--batch-drift", "--warmup", str(WARM), "--repeat", str(REPEAT)],
                           stdout=stream, stderr=log, check=True,
                           env=env | {"HEARTHPILOT_DECK_PREP": "0" if arm.startswith("raw") else "1"})
        data = json.loads(data_path.read_text())
        receipt, rows = check(arm, data, log_path.read_text())
        if first is None:
            first = receipt
        if receipt != first:
            raise ValueError(f"{arm} 训练样本、宽度、元数据或跨批结果不同")
        if not arm.startswith("raw"):
            if coverage is None:
                coverage = rows
            if coverage != rows:
                raise ValueError(f"{arm} 同批预处理覆盖变化")
        results.append(data["cases"])
        prep, graphs = counters(log_path.read_text())
        print(arm, "prepared_rows", rows, "total", prep[-1:] or [0], "graph", graphs[-1:],
              "peak_MiB", data["sampled_peak_mib"], flush=True)
    print("P50_us", *ARMS)
    for group in zip(*results, strict=True):
        print(group[0]["kind"], group[0]["size"], *(round(x["p50_us"], 1) for x in group))
    print("RECENT_PREP_OK", len(first[0]), "training games", len(results), "arms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("original", "recent", "policy", "shard", "index", "out"):
        parser.add_argument(field, type=Path)
    run(**{k: path.resolve() for k, path in vars(parser.parse_args()).items()})

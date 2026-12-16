#!/usr/bin/env bash
# 三参数跑合成压力。加上训练分片和索引后，前两遍与固定批量均用训练行。
set -euo pipefail
if [[ $# != 3 && $# != 5 ]]; then
    echo "用法：bash native/check_compact_decks.sh 原服务 独立服务 V4-S导出包 [训练分片 索引]" >&2
    exit 2
fi
py=${PYTHON:-python3}
if ! log=$("$py" -B - "$(dirname "$0")" "$@" 2>&1 <<'PY'
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

env = os.environ | {"HEARTHPILOT_DECK_PREP": "1", "HEARTHPILOT_DECK_GRAPHS": "0"}
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, sys.argv[1])
from bench_recent_duel import deck_preparation, model_info
from bench_compact_decks import pressure_pairs
sys.path.insert(0, "native")
from bench_policy_service import control_rpc, model_metadata, query, server

original, target, policy, *real = map(Path, sys.argv[2:])
action = dict(ActionType=5, SourceTokenIdx=0, TargetTokenIdx=0, Position=0, ChooseOne=0,
              HasTarget=False, TargetIsOwnHero=False, TargetIsEnemyHero=False, IsMinionPlayWithBoard=False)
state = dict(Dense128=[0.] * 128, OwnDeck=[dict(Id="x", Count=1)], OppPlayed=[],
             Tokens=[dict(CardId="x", Zone=2, Slot=0, Attrs=[])])
step = dict(State=state, Actions=[action, action])
events = [dict(EventType=k, IsOwn=i % 2, Turn=1) for i, k in enumerate((1, 2, 4, 7))]
decks = {i: tuple((j, 1, 0, 1) for j in (*range(1, 29), a, b))
         for i, (a, b) in enumerate(combinations(range(29, 129), 2))}

def request(op, ids, history):
    return query(op, [(step, i, history) for i in ids], {"x": 1}, decks, public=True)

if real:
    from bench_policy_service import (load_decks, measure, prepare, read_plan, reference, samples, training_games)
    shard, index = real
    info, mode = model_info(policy)
    pools, games = samples(shard, index)
    fixed = prepare(pools, shard, info)
    cards = load_decks([shard.parent], info["vocab"])
    pairs, used = pressure_pairs(training_games(shard, index), read_plan(shard.parent / "plan.json", {}), cards)
    print("TRAINING", json.dumps(dict(pressure=used, fixed=games)), flush=True)

def rotating(op, ids, history):
    if not real:
        return request(op, ids, history)
    return query(op, [pairs[i][op] for i in ids], info["vocab"], cards, public=True)

# 首副固定为最宽的牌表。每批只换最后一副，第二遍反转行序并交换策略和估值。
phases = [[], [], []]
for k in range(2, 33):
    for last in range(k-1, 36):
        ids = [*range(k-1), last]
        op = 2 + last % 2
        phases[0].append(rotating(op, ids, events))
        phases[1].append(rotating(5-op, reversed(ids), events[::-1]))
# 足量的全新牌表迫使两臂都清空。再测热命中、多行新增、重复行和宽度变化。
for base in range(0, 4608, 256):
    phases[2].append(request(2, range(base, base+256), events))
phases[2].append(request(3, reversed(range(4352, 4608)), events))
for ids in ([0, 1, 2, 3], [5, 1, 4, 3, 5], [4, 5, 3, 1]):
    phases[2].append(request(3, ids, events))
decks["wider"] = decks[1] + ((129, 1, 0, 1),)
for ids in ([0, 1], [0, "wider"], [1, 0]):
    phases[2].append(request(2, ids, events))
phases[2].append(request(1, [0], events))

expected = {}
for arm, binary, flag in (("original", original, "0"), ("A", target, "0"), ("B", target, "1")):
    with server(binary, policy, env | {"HEARTHPILOT_COMPACT_DECK_CACHE": flag}) as (_, port, rpc):
        meta = model_metadata(policy, control_rpc(port, "vocab", slot=0))
        # 小模型的 variants() 默认省略 v4_size。
        if not (meta["prepared"] == deck_preparation(meta, True) and meta["use_deck_context"] and
                meta["v4_size"] in (None, "s") and meta["history_mode"] == "public" and meta["mask_hand_age"]):
            raise ValueError("需要 V4-S 近期查询或公开计数扁平导出包")
        rows = batches = 0
        distinct = False
        for i, phase in enumerate(phases):
            durations = []
            for j, q in enumerate(phase):
                start = perf_counter_ns()
                reply = rpc(q)
                durations.append(perf_counter_ns() - start)
                values = q.validate(reply)
                if i == 2:
                    distinct |= len({value for value, _ in values}) > 1
                if reply != expected.setdefault((i, j), reply):
                    raise ValueError(f"逐字节不符 {flag=} {i=} {j=}")
                rows += len(q.actions)
                batches += 1
            stats = control_rpc(port, "stats")
            if stats != dict(rows=rows, batches=batches, graphs=0, ties=0, fallback=rows):
                raise ValueError(f"分块或计数不符 {stats}")
            if real and i < 2:
                times = sorted(durations)
                metrics = {f"p{p}_us": times[(len(times)*p-1)//100] / 1e3 for p in (50, 95, 99)}
                print("ROTATE", arm, i, json.dumps(metrics | dict(rows_per_s=8060e9/sum(times))), flush=True)
        if not distinct:
            raise ValueError("参考状态未体现不同起始牌表的价值差异")
        if real:
            if arm == "original":
                base = reference(fixed, rpc)
            result = measure(fixed, rpc, lambda: control_rpc(port, "stats"), base, 6, 24)
            print("FIXED", arm, json.dumps(result, allow_nan=False), flush=True)
print("frames", batches, "rows", rows)
PY
); then
    echo "$log" >&2
    exit 1
fi
echo "$log" >&2
# 真实批量表较长，通过标准输入读取，避免受单个命令行参数长度限制。
"$py" -B - "$(dirname "$0")" "$#" 3<<<"$log" <<'PY'
import re
import sys
sys.path.insert(0, sys.argv[1])
from bench_recent_duel import require, storage_delta

log = open(3).read()
lines = re.findall(r"^Deck storage (.+)$", log, re.M)
n = 23 if sys.argv[2] == "5" else 3
prep = re.findall(r"^Deck preparation flat_v1 (recent|public_counts)$", log, re.M)
ready = re.findall(r"^Deck prepared rows=(\d+)$", log, re.M)
require(len(lines) == 2*n and len(prep) == 3 and len(set(prep)) == 1 and len(ready) == 3*n
        and all(ready[i:i+3] == ["8060", "16120", "21004"] for i in range(0, len(ready), n)),
        "快照或预处理不符")
for enabled in (0, 1):
    cold, warm, clear = lines[enabled*n:enabled*n+3]
    a = storage_delta(f"{enabled} 0 0 0 0 0 0 0 0", cold, enabled, 620, 8060)
    b = storage_delta(cold, warm, enabled, 620, 8060)
    c = storage_delta(warm, clear, enabled, 26, 4884)
    require(a["misses"] == 620 and a["encoded"] == 8060 and c["clears"] > 0
            and c["misses"] == 23 and c["encoded"] == 4621, "未覆盖冷启动、清空或同宽度复用")
    if enabled:
        require(a["clears"] == b["misses"] == 0 and a["copies"] == 589 and c["copies"] == 1, "压紧或热命中不符")
        unit, remainder = divmod(a["retained_bytes"], 1116)
        require(not remainder and a["copied_bytes"] == 589 * unit and a["saved_bytes"] == 6944 * unit
                and a["retained_bytes"] == b["retained_bytes"], "留存或复制字节不符")
    else:
        require(a["clears"] and b["clears"], "原存储未触及容量")
    print("CACHE", enabled, "cold/hot misses", a["misses"], b["misses"], "clears", a["clears"], b["clears"],
          "copies", a["copies"], "copied/saved", a["copied_bytes"], a["saved_bytes"])
print("COMPACT_DECK_OK", "3 x 1266 frames 21004 rows", "training+synthetic" if n == 23 else "synthetic")
PY

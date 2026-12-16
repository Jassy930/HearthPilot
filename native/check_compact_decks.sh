#!/usr/bin/env bash
# 合成压力只检查逐字节等价与淘汰边界，延迟和收益另用真实输入测量。
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "用法：bash native/check_compact_decks.sh 原服务 独立服务 V4-S近期查询导出包" >&2
    exit 2
fi
py=${PYTHON:-python3}
if ! log=$("$py" -B - "$@" 2>&1 <<'PY'
from itertools import combinations
import os
from pathlib import Path
import sys

env = os.environ | {"HEARTHPILOT_DECK_PREP": "1", "HEARTHPILOT_DECK_GRAPHS": "0"}
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "native")
from bench_policy_service import control_rpc, model_metadata, query, server

original, target, policy = map(Path, sys.argv[1:])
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

# 每个去重牌表数先填满一批，再每次只换最后一副。第二遍反转行序、事件和策略/估值。
phases = [[], [], []]
for k in range(2, 33):
    for last in range(k-1, 36):
        ids = [*range(k-1), last]
        op = 2 + last % 2
        phases[0].append(request(op, ids, events))
        phases[1].append(request(5-op, reversed(ids), events[::-1]))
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
for binary, flag in ((original, "0"), (target, "0"), (target, "1")):
    with server(binary, policy, env | {"HEARTHPILOT_COMPACT_DECK_CACHE": flag}) as (_, port, rpc):
        meta = model_metadata(policy, control_rpc(port, "vocab", slot=0))
        # 小模型的 variants() 默认省略 v4_size。
        if not (meta["prepared"] == "flat_v1 recent" and meta["action_head"] == "query" and
                meta["v4_size"] in (None, "s") and meta["history_mode"] == "public" and meta["mask_hand_age"]):
            raise ValueError("需要 V4-S 近期查询导出包")
        rows = batches = 0
        distinct = False
        for i, phase in enumerate(phases):
            for j, q in enumerate(phase):
                reply = rpc(q)
                values = q.validate(reply)
                distinct |= len({value for value, _ in values}) > 1
                if reply != expected.setdefault((i, j), reply):
                    raise ValueError(f"逐字节不符 {flag=} {i=} {j=}")
                rows += len(q.actions)
                batches += 1
            stats = control_rpc(port, "stats")
            if stats != dict(rows=rows, batches=batches, graphs=0, ties=0, fallback=rows):
                raise ValueError(f"分块或计数不符 {stats}")
        if not distinct:
            raise ValueError("参考状态未体现不同起始牌表的价值差异")
print("frames", batches, "rows", rows)
PY
); then
    echo "$log" >&2
    exit 1
fi
echo "$log" >&2
"$py" -B - "$log" "$(dirname "$0")" <<'PY'
import re
import sys
sys.path.insert(0, sys.argv[2])
from bench_recent_duel import require, storage_delta

log = sys.argv[1]
lines = re.findall(r"^Deck storage (.+)$", log, re.M)
require(len(lines) == 6 and log.count("Deck preparation flat_v1 recent\n") == 3
        and re.findall(r"^Deck prepared rows=(\d+)$", log, re.M) == ["8060", "16120", "21004"] * 3,
        "快照或预处理不符")
for enabled in (0, 1):
    cold, warm, clear = lines[enabled*3:enabled*3+3]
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
print("COMPACT_DECK_OK", "3 x 1266 frames 21004 rows")
PY

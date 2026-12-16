#!/usr/bin/env bash
# 只用合成公开输入。真实分片计时另走带 --data-index 的服务基准。
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "用法：bash native/check_recent_graph.sh 原服务 历史子图服务 recent导出包" >&2
    exit 2
fi
if ! log=$("${PYTHON:-python3}" -B - "$@" 2>&1 <<'PY'
from pathlib import Path
import os
import sys

env = os.environ | {"HEARTHPILOT_DECK_PREP": "1"}
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "native")
from bench_policy_service import control_rpc, model_metadata, query, server

original, candidate, policy = map(Path, sys.argv[1:])
action = dict(ActionType=5, SourceTokenIdx=0, TargetTokenIdx=0, Position=0, ChooseOne=0,
              HasTarget=False, TargetIsOwnHero=False, TargetIsEnemyHero=False, IsMinionPlayWithBoard=False)
token = dict(CardId="x", Zone=2, Slot=0, Attrs=[])
state = dict(Dense128=[0.] * 128, OwnDeck=[dict(Id="x", Count=1)], OppPlayed=[], Tokens=[token])
step = dict(State=state, Actions=[action, action])
decks = {"a": ((1, 1, 0, 1),), "b": ((2, 1, 0, 1),)}
events = [dict(EventType=k, IsOwn=i % 2, Turn=1) for i, k in enumerate((1, 2, 4, 7, 9))]
reverse = events[::-1]
long = events * 52
histories = [events, reverse, [], events[:1], long, [], events, reverse, long]
cases = {}
for i, history in enumerate(histories):
    for n in (1, 3, 32, 33):
        rows = [(step, "a", history)] + [(step, "b", histories[(i + j) % len(histories)]) for j in range(1, n)]
        for op in (1 if n == 1 else 3, 2):
            cases[i, n, op] = query(op, rows, {"x": 1}, decks, public=True)
# 单个不受支持的动作使整块回退。257 行分两块，尾行应重用已录制的单行策略图。
for name, actions, n in (("flag", [action | {"HasTarget": .5}], 3), ("wide", [action] * 257, 1),
                          ("tail", [action], 257)):
    rows = [(step, "a", events)] * (n - 1) + [(dict(step, Actions=actions), "b", reverse)]
    cases[name] = query(3, rows, {"x": 1}, decks, public=True)
# 连续八次同形状，跨过整图的四次预热门槛，两种公开顺序交替。
for op in (1, 2):
    for i in range(8):
        cases["repeat", op, i] = cases[6 + i % 2, 1, op]

expected = {}
for binary, graphs in ((original, "0"), (candidate, "0"), (candidate, "1")):
    with server(binary, policy, env | {"HEARTHPILOT_DECK_GRAPHS": graphs}) as (_, port, rpc):
        info = model_metadata(policy, control_rpc(port, "vocab", slot=0))
        if info["prepared"] != "flat_v1 recent" or info["public_history"] != "recent":
            raise ValueError("需要启用预处理的 recent 导出包")
        for key, q in cases.items():
            answer = rpc(q)
            q.validate(answer)
            if answer != expected.setdefault(key, answer):
                raise ValueError(f"响应逐字节不符 {key}")
        stats = control_rpc(port, "stats")
        if stats != dict(rows=1519, batches=92, graphs=0, ties=0, fallback=1519):
            raise ValueError(f"分块或计数不符 {stats}")
if all(expected[6, 1, op] == expected[7, 1, op] for op in (1, 2)):
    raise ValueError("参考模型未区分同计数的反序事件，需更换夹具或模型")
PY
); then
    echo "$log" >&2
    exit 1
fi
echo "$log" >&2
[[ $(grep -Fxc 'Deck prepared rows=1515' <<<"$log") == 3 ]]
[[ $(grep -Fxc 'Recent graph calls=71 captured=6 replayed=41' <<<"$log") == 2 ]]
echo 'RECENT_GRAPH_OK 3 x 91 frames 1519 rows'

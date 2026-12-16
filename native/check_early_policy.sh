#!/usr/bin/env bash
# Linux 独占短验。只对本脚本新建的子进程设置收帧屏障，不测延迟。
set -euo pipefail
if [[ $# != 5 ]]; then
    echo "用法：bash native/check_early_policy.sh 原服务 独立服务 lexquery导出包 训练分片 训练索引" >&2
    exit 2
fi
if ! log=$("${PYTHON:-python3}" -B - "$(dirname "$0")" "$@" 2>&1 <<'PY'
from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
from select import select
import signal
import socket
import struct
import sys

env = os.environ | {"HEARTHPILOT_DECK_PREP": "1", "HEARTHPILOT_DECK_GRAPHS": "0"}
env.pop("HEARTHPILOT_EARLY_POLICY", None)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, sys.argv[1])
from bench_recent_duel import deck_preparation, model_info, require
sys.path.insert(0, "native")
from bench_policy_service import control_rpc, frame, model_metadata, prepare, read_frame, samples, server

original, target, policy, shard, index = map(Path, sys.argv[2:])
require(not original.samefile(target), "需要两套独立服务")
info, mode = model_info(policy)
require(mode == b"deck_v2" and info["history_mode"] == "public" and info["mask_hand_age"]
        and deck_preparation(info, False) == "flat_v1 recent", "需要近期事件查询头")
pools, games = samples(shard, index)
cases = prepare(pools, shard, info)
roots = cases["Steps", 1]
rounds = []
for n in (8, 32, 128, 256):
    for i in (0, 1):
        value, branch = cases["EotSamples", n][i], cases["Steps", n][i]
        rounds.append((value, roots[1], branch) if not i else (branch, value, roots[0]))
# 有限的非二值动作标志迫使同块 9 行策略回退，估值仍预处理。
raw = replace(roots[0], payload=roots[0].payload[:-4] + struct.pack("<f", .5))
rounds.append((cases["EotSamples", 1][0], raw, cases["Steps", 8][0]))
bad = frame(b"\x81\0\0\0")
expected = {}

def reject(sock, stream):
    sock.sendall(bad)
    require(read_frame(stream) == b"\1Missing state data", "残留回包或错误帧不符")

def check(key, q, reply):
    q.validate(reply)
    require(expected.setdefault(key, reply) == reply, f"{arm} 回包字节不符 {key}")

for arm, binary, flag in (("original", original, None), ("default", target, None),
                          ("A", target, "0"), ("B", target, "1")):
    options = env if flag is None else env | {"HEARTHPILOT_EARLY_POLICY": flag}
    with server(binary, policy, options) as (pid, port, rpc), ExitStack() as stack:
        sockets, streams = [], []
        for _ in range(4):
            s = stack.enter_context(socket.create_connection(("127.0.0.1", port), timeout=30))
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sockets.append(s)
            streams.append(stack.enter_context(s.makefile("rb")))
            reject(s, streams[-1])
        # 最后接入的连接按 fd 顺序最后处理，屏障不会截在三条数据连接的接收循环中间。
        gate = sockets.pop(), streams.pop()
        meta = model_metadata(policy, control_rpc(port, "vocab", slot=0))
        require(meta["prepared"] == "flat_v1 recent", "模型预处理不符")
        for j, q in enumerate((roots[0], cases["EotSamples", 1][0], cases["Steps", 8][0])):
            check(("solo", j), q, rpc(q))
        ahead = 0
        for i, group in enumerate(rounds):
            for s, q in zip(sockets, group, strict=True):
                s.sendall(q.payload[:-1])
            # 只在三条连接各差最后一字节时暂停自己的空闲子进程。恢复后同一 poll 可读齐三帧。
            reject(*gate)
            try:
                os.kill(pid, signal.SIGSTOP)
                event = os.waitid(os.P_PID, pid, os.WSTOPPED | os.WEXITED | os.WNOWAIT)
                require(event.si_code == os.CLD_STOPPED, "未进入收帧屏障")
                for s, q in zip(sockets, group, strict=True):
                    s.sendall(q.payload[-1:])
            finally:
                os.kill(pid, signal.SIGCONT)
            # 偶数轮首连接是估值。第三连接的策略整帧读完后，检查估值是否还未可读。
            last = read_frame(streams[2])
            if i % 2 == 0 and not select([sockets[0]], [], [], 0)[0]:
                require(arm == "B" and i < 8, "对照或回退轮出现提前回包")
                ahead += 1
            for j, q in enumerate(group):
                check((i, j), q, last if j == 2 else read_frame(streams[j]))
        for s, stream in zip(sockets, streams):
            reject(s, stream)
        stats = control_rpc(port, "stats")
        require(stats == dict(rows=1724, batches=23, graphs=0, ties=0, fallback=1724), f"批形或计数不符 {stats}")
        require(arm != "B" or ahead, "未直接观察到策略先于估值可读")
        print(arm, "training_games", len(games), "frames", len(expected), "ahead", ahead, flush=True)
PY
); then
    echo "$log" >&2
    exit 1
fi
echo "$log"
[[ $(grep -cFx 'Deck preparation flat_v1 recent' <<<"$log") == 4 ]]
[[ $(grep -cFx 'Deck prepared rows=1715' <<<"$log") == 4 ]]
[[ $(grep '^Deck early ' <<<"$log") == $'Deck early 0 8 8 8 8 0 0 0\nDeck early 1 8 8 8 8 16 0 0' ]]
echo 'EARLY_POLICY_OK 4 x 30 frames 1724 rows'

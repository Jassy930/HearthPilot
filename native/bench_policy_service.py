"""用同一批真实决策和回合末状态逐个测量导出模型的原生服务。"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryFile
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp"))
from autostone_gpu_server import REQUEST_HEADER, control_rpc, frame, read_frame
from check_matchups import read_shard
from deck_pool import read_plan
from multideck import load_decks
from train_autostone import AutoConfig, encode_events, encode_state

SIZES = (1, 8, 32, 128, 256)
PUBLIC_EVENTS = (1, 2, 3, 4, 6, 7, 9, 13)


def training_games(path, index):
    import torch
    from distill_data import file_stamp
    from train_autostone import OfflineGame, load_indexed_games

    data = torch.load(index, map_location="cpu", weights_only=True)
    files = data["source"]["files"]
    stamp = file_stamp(path)
    if file_stamp(path.parent / "plan.json") not in files or stamp not in files:
        raise ValueError("分片或排表与训练索引不符")
    shard = files.index(stamp)
    held = set(data["source"]["held"])
    for i, offset, seed in data["splits"][0]:
        if i != shard:
            continue
        if seed in held or seed % 10 == 0:
            raise ValueError(f"训练索引含验证或留出种子 {seed}")
        game, = load_indexed_games([OfflineGame(path, offset, seed, None)])
        if game["Seed"] != seed:
            raise ValueError(f"训练偏移与种子不符 {offset}")
        yield game


def samples(path, index=None):
    plan = read_plan(path.parent / "plan.json", {})
    pools = {"Steps": [], "EotSamples": []}
    seen = {}
    games = training_games(path, index) if index else map(json.loads, read_shard(path))
    for game in games:
        key = seed, seat = game["Seed"], game["Seat"]
        if (seat not in (1, 2) or key in seen or game.get("Error") or game["GroupId"] != 0
                or plan.get(seed) != (game["Primary"], game["Opponent"])):
            raise ValueError(f"无效的配对或重复对局 {key}")
        seen[key] = None
        for kind, rows in pools.items():
            choices = game[kind]
            if kind == "Steps":
                choices = [s for s in choices if len(s["Actions"]) > 1]
            count = min(8, len(choices), SIZES[-1] - len(rows))
            for i in np.linspace(0, len(choices) - 1, count, dtype=int):
                item = choices[i]
                actor, cursor = item["Seat"], item["EventCursor"]
                if actor not in (1, 2):
                    raise ValueError(f"无效的行动方 {key}")
                events = game[f"EventsSeat{actor}"]
                if type(cursor) is not int or not 0 <= cursor <= len(events):
                    raise ValueError(f"无效的事件游标 {key}")
                deck = plan[seed][int(actor != seat)]
                rows.append((item, deck, events[:cursor]))
        if all(len(pool) == SIZES[-1] for pool in pools.values()):
            return pools, list(seen)
    raise ValueError("分片不足 256 条多动作决策或 256 条回合末估值，不能复制补齐")


@dataclass
class Query:
    payload: bytes
    actions: list[int]
    decks: int
    remaining: int
    states: int
    wire_widths: dict[str, int]

    def validate(self, reply):
        if not reply or reply[0]:
            raise ValueError(f"服务拒绝请求 {str(reply)[:128]}")
        op = self.payload[4] & 0x7f
        expected = 1 + 4 * (op != 1) + 4 * len(self.actions)
        if op != 2:
            expected += 4 * (len(self.actions) + sum(self.actions))
        if len(reply) != expected:
            raise ValueError("响应长度不符")
        offset = 1
        if op != 1:
            if struct.unpack_from("<i", reply, offset)[0] != len(self.actions):
                raise ValueError("响应行数不符")
            offset += 4
        rows = []
        for n in self.actions:
            value, = struct.unpack_from("<f", reply, offset)
            if not np.isfinite(value):
                raise ValueError("非有限价值")
            offset += 4
            logits = None
            if op != 2:
                if struct.unpack_from("<i", reply, offset)[0] != n:
                    raise ValueError("合法动作数不符")
                offset += 4
                logits = np.frombuffer(reply, "<f4", n, offset)
                if not np.isfinite(logits).all():
                    raise ValueError("非有限策略分数")
                offset += 4 * n
            rows.append((value, logits))
        return rows


def query(op, selected, vocab, decks, *, public=False):
    from test_autostone_stable_inference import wire_row

    cfg = AutoConfig(history_mode="none", use_deck_context=decks is not None, mask_hand_age=True)
    omit_history = op == 3 and not public
    parts, actions, starting, remaining = [], [], set(), set()
    widths = dict.fromkeys(("deck", "played", "tok_ids", "act_info", "ev_meta"), 0)
    for sample, label, events in selected:
        row = encode_state(sample, vocab, actions=op != 2, config=cfg)
        actions.append(len(row.get("act_info", ())))
        remaining.add(tuple(zip(row["deck"], row["deck_counts"], strict=True)))
        if public:
            events = [e for e in events if e["EventType"] in PUBLIC_EVENTS]
        prefix = b""
        if decks is not None:
            cards = decks[label]
            starting.add(cards)
            counts = np.zeros(32, dtype="<i4")
            for event in events:
                kind = event["EventType"]
                if kind not in (0, 5, 8, 10):
                    counts[kind + 16 * event["IsOwn"]] += 1
            prefix = struct.pack("<i", len(cards)) + np.asarray(cards, "<i4").tobytes() + counts.tobytes()
        # public 禁用客户端的 StepCache，批量策略也发送最近的事件。
        if not omit_history:
            recent = events[-cfg.max_events:]
            if public:
                recent = [dict(EventType=e["EventType"], IsOwn=e["IsOwn"], Turn=e["Turn"],
                               TargetSide=0, TurnStep=0, Delta6=[0.] * 6) for e in recent]
            row.update(encode_events(recent, vocab))
        for name in widths:
            widths[name] = max(widths[name], len(row.get(name, ())))
        parts.append(prefix + wire_row(row, omit_history=omit_history))
    widths["start_cards"] = max(map(len, starting), default=0)
    head = REQUEST_HEADER.pack(op | (0x80 if decks is not None else 0), 0, 0 if op == 1 else len(parts))
    return Query(frame(head + b"".join(parts)), actions, len(starting), len(remaining), len(set(parts)), widths)


def prepare(pools, path, info):
    public = info["history_mode"] == "public"
    modes = ("public_counts", "recent", "turns", "decay")
    if public and (not info.get("use_deck_context") or info.get("public_history") not in modes):
        raise ValueError("公开历史需要 deck_v2 和支持的 public_history")
    if info["history_mode"] not in ("none", "public") or not info["static_weights"] or info["arch_version"] != 3:
        raise ValueError("需要固定权重的无历史 V3、deck_v1 或公开历史 deck_v2 导出包")
    vocab = info["vocab"]
    decks = load_decks([path.parent], vocab) if info.get("use_deck_context") else None
    cases = {}
    for key, rows in pools.items():
        for n in SIZES:
            op = 2 if key == "EotSamples" else 1 if n == 1 else 3
            cases[key, n] = [query(op, part, vocab, decks, public=public) for part in (rows[:n], rows[-n:][::-1])]
    return cases


@contextmanager
def server(binary, policy, env):
    with subprocess.Popen([binary, policy], stdout=subprocess.PIPE, text=True, env=env) as proc:
        try:
            if not select.select([proc.stdout], [], [], 120)[0]:
                raise TimeoutError("等待推理服务超时")
            ready = proc.stdout.readline().split()
            if len(ready) != 2 or ready[0] != "READY":
                raise RuntimeError(f"原生服务启动失败 {ready}")
            port = int(ready[1])
            with socket.create_connection(("127.0.0.1", port), timeout=120) as sock, sock.makefile("rb") as stream:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

                def rpc(q):
                    sock.sendall(q.payload)
                    return read_frame(stream)

                yield proc.pid, port, rpc
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def reference(cases, rpc):
    outputs = {}
    for key, pair in cases.items():
        outputs[key] = []
        for q in pair:
            reply = rpc(q)
            q.validate(reply)
            outputs[key].append(reply)
    return outputs


def differences(base, batch):
    errors = np.array([abs(a[0] - b[0]) for a, b in zip(base, batch, strict=True)])
    result = dict(rows=len(errors), value_changed=int(np.count_nonzero(errors)),
                  value_mae=errors.mean(), value_max=errors.max())
    if base[0][1] is not None:
        kl, changed, flips = [], 0, 0
        for (_, x), (_, y) in zip(base, batch):
            changed += int(not np.array_equal(x, y))
            flips += int(x.argmax() != y.argmax())
            a, b = x.astype(float), y.astype(float)
            a -= np.logaddexp.reduce(a)
            b -= np.logaddexp.reduce(b)
            kl.append(np.exp(a) @ (a - b))
        result.update(logits_changed=changed, top1_changed=flips, kl_mean=np.mean(kl), kl_max=max(kl))
    return result


def batch_drift(pools, path, info, rpc, expected=None):
    public = info["history_mode"] == "public"
    vocab = info["vocab"]
    decks = load_decks([path.parent], vocab) if info.get("use_deck_context") else None
    results, replies = [], {}

    def checked(key, op, part):
        q = query(op, part, vocab, decks, public=public)
        reply = replies[key] = rpc(q)
        if expected is not None and reply != expected[key]:
            raise ValueError(f"批量复核 {key} 与对照不符")
        return q.validate(reply)

    for kind, rows in pools.items():
        for n in SIZES:
            op = 2 if kind == "EotSamples" else 1 if n == 1 else 3
            batch = []
            for i in range(0, len(rows), n):
                batch.extend(checked((kind, n, i), op, rows[i:i + n]))
            if n == 1:
                base = batch
            else:
                results.append(dict(kind=kind, batch=n, **differences(base, batch)))
        reverse = checked((kind, n, "reverse"), op, rows[::-1])
        results.append(dict(kind=kind, reverse=n, **differences(batch, reverse[::-1])))
    return results, replies


def measure(cases, rpc, stats, expected, warmup, repeat):
    results = []
    for (kind, size), pair in cases.items():
        durations = []
        for i in range(warmup + repeat):
            if i == warmup:
                before = stats()
            j = i % 2
            start = perf_counter_ns()
            answer = rpc(pair[j])
            elapsed = perf_counter_ns() - start
            if answer != expected[kind, size][j]:
                raise ValueError(f"{kind} 批量 {size} 第 {i+1} 次响应与对照不符，输入组 {j+1}")
            if i >= warmup:
                durations.append(elapsed)
        after = stats()
        delta = {k: after[k] - before[k] for k in ("rows", "batches", "ties", "fallback", "graphs")}
        if delta["rows"] != repeat * size or delta["batches"] != repeat:
            raise ValueError(f"独占服务计数不符 {delta}")
        inputs = []
        for j, q in enumerate(pair):
            # 预热次数为奇数时，第二组先进入计时。
            times = durations[(warmup + j) % 2::2]
            p50, p95, p99 = np.percentile(times, [50, 95, 99]) / 1000
            inputs.append(dict(wire_widths=q.wire_widths, actions=sum(q.actions), samples=len(times),
                               p50_us=p50, p95_us=p95, p99_us=p99))
        p50, p95, p99 = np.percentile(durations, [50, 95, 99]) / 1000
        results.append(dict(kind=kind, size=size, bytes=[len(q.payload) for q in pair], inputs=inputs,
                            unique_starting=[q.decks for q in pair], unique_remaining=[q.remaining for q in pair],
                            unique_rows=[q.states for q in pair], p50_us=p50, p95_us=p95, p99_us=p99,
                            rows_per_s=repeat * size * 1e9 / sum(durations), graphs=after["graphs"],
                            measured=delta, seconds=sum(durations) / 1e9))
    return results


def model_metadata(policy, actual):
    with ZipFile(policy) as package:
        name, = [p for p in package.namelist() if p.endswith("/extra/vocab.json")]
        if json.loads(package.read(name)) != actual:
            raise ValueError("服务返回的模型元数据与导出包不符")
        manifest = name.removesuffix("vocab.json") + "prepared"
        prepared = package.read(manifest).decode() if manifest in package.namelist() else None
        if actual.get("history_mode") == "public":
            tags = package.read(name.removesuffix("vocab.json") + "preprocess").split()
            if tags[1:2] != [b"deck_v2"]:
                raise ValueError("公开历史导出包需要 deck_v2 预处理")
    fields = ("arch_version", "mask_hand_age", "use_deck_context", "history_mode", "public_history",
              "token_init", "action_head", "resource_encoder", "v4_size")
    return {k: actual.get(k) for k in fields} | {"prepared": prepared}


def bench(args, label, policy, pools, env):
    expected = info = batch_reference = None
    if args.reference:
        baseline = env | {"HEARTHPILOT_DECK_GRAPHS": "0", "HEARTHPILOT_DECK_PREP": "0"}
        with server(args.reference, policy, baseline) as (_, port, rpc):
            info = control_rpc(port, "vocab", slot=0)
            cases = prepare(pools, args.rollout, info)
            expected = reference(cases, rpc)
            if args.batch_drift:
                _, batch_reference = batch_drift(pools, args.rollout, info, rpc)
    monitor = ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits", "-lms", "100"]
    with TemporaryFile(mode="w+t") as log, subprocess.Popen(monitor, stdout=log) as sampler:
        try:
            start = perf_counter_ns()
            with server(args.server, policy, env) as (pid, port, rpc):
                startup = (perf_counter_ns() - start) / 1e6
                actual = control_rpc(port, "vocab", slot=0)
                metadata = model_metadata(policy, actual)
                if info is not None and info != actual:
                    raise ValueError("两版服务返回的模型元数据不同")
                if expected is None:
                    cases = prepare(pools, args.rollout, actual)
                    expected = reference(cases, rpc)
                results = measure(cases, rpc, lambda: control_rpc(port, "stats"), expected, args.warmup, args.repeat)
                extra = {}
                if args.batch_drift:
                    extra["batch_drift"], _ = batch_drift(pools, args.rollout, actual, rpc, batch_reference)
                    control_rpc(port, "stats")
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
        log.seek(0)
        readings = [int(line.split(",")[1]) for line in log if line.startswith(f"{pid},")]
    if not readings:
        raise RuntimeError("未采集到本次推理服务的进程显存")
    return dict(model=label, metadata=metadata, requested_deck_graphs=env.get("HEARTHPILOT_DECK_GRAPHS") == "1",
                requested_deck_prep=env.get("HEARTHPILOT_DECK_PREP") == "1",
                reference="external" if args.reference else "self", sampled_peak_mib=max(readings),
                samples=len(readings), startup_ms=startup, cases=results, **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("models", nargs="+", metavar="模型名=policy.pt")
    parser.add_argument("--data-index", type=Path, help="按索引只取训练局，避免验证和构筑留出参与计时或批量差异分析")
    parser.add_argument("--reference", type=Path, help="使用同一导出包的对照服务，按模型串行启动")
    parser.add_argument("--batch-drift", action="store_true", help="计时后复核相同样本在不同批量下的数值和首选差异")
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()
    if min(args.warmup, args.repeat) < 2:
        parser.error("预热和计时至少各两次，覆盖两组输入")
    env = os.environ.copy()
    # 只有子进程中的原生服务使用 GPU。Python 只准备公开输入和测量本机往返。
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    pools, games = samples(args.rollout, args.data_index)
    old = sum(any(s["State"]["Dense128"][84:89]) for rows in pools.values() for s, _, _ in rows)
    source = dict(shard=args.rollout.name, games=games, source_age_nonzero=old, mask_hand_age=True,
                  training_only=args.data_index is not None, warmup=args.warmup, repeat=args.repeat)
    models = {}
    for spec in args.models:
        name, sep, policy = spec.partition("=")
        if not name or not sep or not policy or name in models:
            parser.error("请按 模型名=policy.pt 指定模型，名称须唯一")
        models[name] = Path(policy)
    for name, policy in models.items():
        result = bench(args, name, policy, pools, env)
        print(json.dumps(source | result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

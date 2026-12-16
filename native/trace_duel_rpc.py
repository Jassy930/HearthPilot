"""给本次自启的两款冻结服务录制主轮首片，离线复核单路双座请求和动作。"""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
from itertools import groupby, zip_longest
import json
import math
import os
from pathlib import Path
import select
import shutil
import socket
import struct
import subprocess
from tempfile import TemporaryFile
from types import SimpleNamespace

from bench_recent_duel import ROLES, client_counts, control, fields, require
from bench_worker_split import read_frame


SEARCH = dict(search_mode="gumbel", rollout_k="16", lethal_k="64", lethal_ms="0", mull_draws="4", plan_reuse="1")
ENGINE = Path("native/build/cpp/Experiment")
SERVER = Path("native/build/policy_server")


def packet(data):
    return struct.pack(">I", len(data)) + data


@dataclass
class Call:
    number: int
    role: str
    request: bytes
    reply: bytes

    def decode(self):
        require(len(self.request) >= 4, "请求头截断")
        tag, slot, n = struct.unpack_from("<BBH", self.request)
        self.op = tag & 127
        require(not slot and self.op in (1, 2, 3) and (self.op == 1) == (n == 0)
                and bool(tag & 128) == (self.role == "candidate"), "操作码、模型或行数错位")
        n = n or 1
        pos = 4

        def skip(width):
            nonlocal pos
            require(pos + 4 <= len(self.request), "请求字段截断")
            size, = struct.unpack_from("<i", self.request, pos)
            pos += 4 + size * width
            require(size >= 0 and pos <= len(self.request), "请求数组截断")
            return size

        self.widths = [0] * 6
        self.dense_offsets = []
        actions = []
        for i in range(n):
            start = skip(16) if tag & 128 else 0
            if tag & 128:
                pos += 32 * 4
            dense = pos
            self.dense_offsets.append(dense)
            pos += 128 * 4
            # wire.h 的计数对、实体字段、事件及动作。这里只取尺寸和定位根请求所需的公开字段。
            deck, played, tokens, events = skip(8), skip(8), skip(4 + 2 + 44*4 + 6*5), skip(37)
            if i == 0:
                self.turn = round(struct.unpack_from("<f", self.request, dense + 4)[0] * 10)
                step = round(struct.unpack_from("<f", self.request, dense + 107*4)[0] * 10)
                meta = pos - events * 29
                current = [self.request[j] for j in range(meta, meta + events*5, 5)
                           if self.request[j+4] == self.turn]
                # 仅 R12a 原始根帧保留全部动作。牌表帧会过滤事件，满窗也不能排除前缀缺失。
                if step == 15 and tag == 1 and events < 256 and len(current) >= 15:
                    step = len(current)
                elif step >= 15:
                    step = None
                self.step = None if step is None or self.turn >= 30 else step - current.count(13)
            actions.append(0 if self.op == 2 else skip(34))
            self.widths = list(map(max, self.widths, (start, deck, played, tokens, events, actions[-1])))
        require(pos == len(self.request), "请求尾部多余")
        offset = 1 if self.op == 1 else 5
        expected = offset + 4*n + (0 if self.op == 2 else 4*(n + sum(actions)))
        require(len(self.reply) == expected and self.reply[0] == 0, "回包错误或长度不符")
        if self.op != 1:
            require(struct.unpack_from("<i", self.reply, 1)[0] == n, "回包行数错位")
        self.scores = []
        for size in actions:
            value, = struct.unpack_from("<f", self.reply, offset)
            offset += 4
            if self.op != 2:
                require(size > 0 and struct.unpack_from("<i", self.reply, offset)[0] == size, "策略宽度错位")
                offset += 4
            logits = struct.unpack_from(f"<{size}f", self.reply, offset)
            offset += 4 * size
            require(math.isfinite(value) and all(map(math.isfinite, logits)), "存在非有限分数")
            self.scores.append((value, logits))
        return self

    def info(self):
        return dict(rpc=self.number, role=self.role, op=self.op, rows=len(self.scores), widths=self.widths)


def difference(a, b):
    value = policy = top = 0
    vmax = pmax = 0.
    first_flip = None
    for i, ((v, p), (w, q)) in enumerate(zip(a, b, strict=True)):
        value += v != w
        vmax = max(vmax, abs(v-w))
        if p:
            policy += p != q
            pmax = max(pmax, max(abs(x-y) for x, y in zip(p, q, strict=True)))
            left, right = p.index(max(p)), q.index(max(q))
            if left != right:
                top += 1
                first_flip = first_flip or [i, left, right]
    return dict(values=value, vmax=vmax, policies=policy, pmax=pmax, top1=top, first_flip=first_flip)


def tape(path, expected=None):
    if expected is None:
        expected = json.loads((path / "trace.json").read_text())["frames"]
    with gzip.open(path / "rpc.gz", "rb") as stream:
        number = 0
        vocab = set()
        while tag := stream.read(1):
            req, reply = read_frame(stream), read_frame(stream)
            require(tag[0] < 2 and req and reply and not reply[0], f"录制帧不完整 {number}")
            c = Call(number, ROLES[tag[0]], req, reply)
            if req[0]:
                require(c.role in vocab, "数据帧缺少本模型词表")
                c.decode()
            else:
                require(json.loads(req[1:]) in (dict(op="vocab", slot=0), dict(op="vocab")), "非词表控制帧")
                meta = json.loads(reply[1:])
                public = c.role == "candidate"
                require(meta.get("history_mode") == ("public" if public else "none")
                        and bool(meta.get("use_deck_context")) == public, "词表回包与角色错位")
                vocab.add(c.role)
            yield c
            number += 1
    require(number == expected, "录制帧数不符")


def games(path):
    with (path / "primary-0.jsonl").open(encoding="utf-8-sig") as f:
        pair = list(map(json.loads, f))
    require(sorted(g["Seat"] for g in pair) == [1, 2] and pair[0]["Seed"] == pair[1]["Seed"], "缺座或重复座")
    for g in pair:
        require(not g.get("Error") and len(g["DecisionTimes"]) == 2 + g["Steps"] + g["OpponentSteps"], "对战未完成")
        for key in ("AvgDecisionMs", "MaxDecisionMs", "MaxTurnMs", "AvgTurnMs"):
            g.pop(key, None)
        for t in g["DecisionTimes"]:
            t.pop("Ms")
    return pair


def paired(x, y):
    for g, h in zip(x, y, strict=True):
        require(all(g[k] == h[k] for k in ("Seed", "Seat", "Primary", "Opponent", "FirstSeat")), "换座或排表错位")
        yield g, h


def anchored(path, pair, expected=None):
    # 原生单路按顺序出局。换牌两方各有一帧估值，计划复用和唯一动作可能没有根 RPC。
    openings = 0
    last = -1
    root = None
    for c in tape(path, expected):
        if not c.request[0]:
            continue
        if c.op == 2 and c.turn == 0:
            require(openings < 4, "多余的换牌请求")
            g, index = pair[openings // 2], openings % 2
            if index == 0:
                last = -1
            root = None
            openings += 1
        elif c.op == 1:
            require(openings in (2, 4), "换牌帧不完整")
            turn = [i for i, t in enumerate(g["DecisionTimes"]) if t["Turn"] == c.turn]
            require(c.step is None or 0 <= c.step < len(turn), f"根请求步号错位 {c.number}")
            index = None if c.step is None else turn[c.step]
            if index is None:
                # groupby 会预读下一个根，不能因此丢掉已定位的同回合前缀。
                c.cutoff_index = max(last + 1, turn[0] if turn else 0)
            root = c.role
        else:
            require(c.role == root, "根与分支模型错位")
            yield (g["Seat"], index), c
            continue
        if index is not None:
            t = g["DecisionTimes"][index]
            require(index > last and t["Turn"] == c.turn and (g["Seat"] == t["Seat"]) == (c.role == "candidate")
                    and c.widths[-1] <= t["LegalCount"], f"根请求与决策错位 {c.number}")
            last = index
        yield (g["Seat"], index), c
    require(openings == 4, "需要两局完整的双端换牌请求")


def windows(path, pair, summary):
    def assigned():
        for key, call in anchored(path, pair):
            if key[1] is None:
                summary["unplaced"] += 1
                if call.op == 1:
                    seat = key[0]
                    summary["cutoff"][seat] = min(call.turn, summary["cutoff"].get(seat, call.turn))
                    bounds = summary["cutoff_index"]
                    bounds[seat] = min(call.cutoff_index, bounds.get(seat, call.cutoff_index))
            else:
                yield key, call

    groups = groupby(assigned(), key=lambda item: item[0])
    key, group = next(groups, (None, None))
    for g in pair:
        for i in range(len(g["DecisionTimes"])):
            if key == (g["Seat"], i):
                yield [call for _, call in group]
                key, group = next(groups, (None, None))
            else:
                yield []
    require(key is None, "决策次序不符")


def compare(left, right):
    a, b = [json.loads((p / "trace.json").read_text()) for p in (left, right)]
    require(a["identity"] == b["identity"], "引擎、模型或首种子不一致")
    require(a["cache"] == b["cache"], "缓存开关改变送服序列，不能逐帧配对")
    plans = [json.loads((p / "plan.json").read_bytes()) for p in (left, right)]
    require(dict(plans[0], Pairs=plans[0]["Pairs"][:1]) == dict(plans[1], Pairs=plans[1]["Pairs"][:1]),
            "牌池或首种子配对不同")
    result = dict(unplaced=0, cutoff={}, cutoff_index={}, seats={}, counts=[(x["client"], x["service"]) for x in (a, b)])
    x, y = games(left), games(right)
    one, two = windows(left, x, result), windows(right, y, result)
    for g, h in paired(x, y):
        s = result["seats"][g["Seat"]] = dict(action=None, same_requests=0, changed_replies=0)
        previous = {}
        for i, (u, v) in enumerate(zip_longest(g["DecisionTimes"], h["DecisionTimes"])):
            lhs, rhs = next(one) if u else [], next(two) if v else []
            if s["action"]:
                continue
            if u != v:
                s["action"] = dict(index=i, left=u, right=v, frames=[len(lhs), len(rhs)])
            cutoff = result["cutoff_index"].get(g["Seat"])
            if cutoff is not None and i >= cutoff:
                if s["action"]:
                    s["action"]["unaligned"] = True
                continue
            if not lhs and not rhs:
                if u and v and u != v and (u["Turn"], u["Seat"]) == (v["Turn"], v["Seat"]):
                    s["previous_root"] = previous.get((u["Turn"], u["Seat"]))
                continue
            root = dict(index=i, role=(lhs or rhs)[0].role, frames=[len(lhs), len(rhs)],
                        rpc=[a[0].number if a else None for a in (lhs, rhs)], same_requests=0, changed_replies=0)
            if u == v and u["Turn"]:
                previous[u["Turn"], u["Seat"]] = root
            for p, q in zip_longest(lhs, rhs):
                if p is None or q is None or p.request != q.request or p.role != q.role:
                    mismatch = dict(index=i, left=p and p.info(), right=q and q.info())
                    root["first_request_diff"] = mismatch
                    s.setdefault("first_request_diff", mismatch)
                    if s["action"]:
                        s["at_action_request_diff"] = mismatch
                    break  # 下一根重新对齐，不能把错位后的响应当成数值差。
                s["same_requests"] += 1
                root["same_requests"] += 1
                if p.reply != q.reply:
                    s["changed_replies"] += 1
                    root["changed_replies"] += 1
                    delta = difference(p.scores, q.scores)
                    where = dict(index=i, left=p.info(), right_rpc=q.number, **delta)
                    if p.op == 2 and p.turn == 0:
                        where["masks"] = [best_mask(c.scores) for c in (p, q)]
                    s.setdefault("first_reply_diff", where)
                    for k in ("values", "policies", "top1"):
                        if delta[k]:
                            s.setdefault("first_" + k, where)
                    if s["action"]:
                        s.setdefault("at_action", where)
    require(next(one, None) is None and next(two, None) is None, "多余决策")
    return result


def best_mask(scores):
    require(len(scores) % 4 == 0, "换牌每种掩码应抽四次")
    return max(range(len(scores)//4), key=lambda j: sum(v for v, _ in scores[4*j:4*j+4]))


def shape(call, rpc):
    # 单路重发原帧，再重复相同行。op1 的单行与 op3 的一行先单独核对。
    def send(req):
        reply = rpc(SimpleNamespace(payload=packet(req)))
        require(reply, "批形复验缺失回包")
        return Call(call.number, call.role, req, reply).decode()

    n = len(call.scores)
    k = min(8, 256 // n, ((64 << 20) - 4) // (len(call.request) - 4))
    require(k >= 2, "重复后超过单批或帧上限")
    solo = send(call.request)
    require(solo.reply == send(call.request).reply, "同形同序重放不稳定")
    tag = call.request[0] | 2 if call.op == 1 else call.request[0]
    if call.op == 1:
        one = send(struct.pack("<BBH", tag, 0, 1) + call.request[4:])
        require(one.reply[5:] == solo.reply[1:], "单行 op1 与 op3 不同")
    batch = send(struct.pack("<BBH", tag, 0, k*n) + call.request[4:]*k)
    return dict(**call.info(), copies=k, same_bytes=solo.reply == call.reply,
                live_vs_solo=difference(call.scores, solo.scores),
                solo_vs_repeated=difference(solo.scores, batch.scores[:n]))


def ports(links):
    return [f"{k}=gpu:127.0.0.1:{port}/0" for k, port in zip(("model", "opp_model"), links, strict=True)]


def start(stack, directory, endpoints, plan, first, cache, workers=1, *, target=False, engine=None, population=None):
    log = stack.enter_context((directory / "primary-0.log").open("xb")) if target else subprocess.DEVNULL
    out = directory / "primary-0.jsonl" if target else os.devnull
    cmd = [(engine or ENGINE).resolve(), "autostone-duel", *(f"{k}={v}" for k, v in SEARCH.items()), *ports(endpoints),
           f"matchups={plan}", f"first={first}", "seeds=1", f"workers={workers}", f"out={out}"]
    if population is not None:
        cmd.append(f"population={population}")
    env = os.environ | dict(CUDA_VISIBLE_DEVICES="", AUTOSTONE_BENCH_CLIENT_CACHE=str(int(cache)), OMP_NUM_THREADS="1")
    child = stack.enter_context(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
    stack.callback(child.kill)
    return child


def play(stack, directory, plan, first, cache, exchange, background=(), *, engine=None, population=None):
    listeners, clients = {}, {}
    for role in ROLES:
        listen = stack.enter_context(socket.socket())
        listen.bind(("127.0.0.1", 0))
        listen.listen()
        listeners[listen] = role
    target = start(stack, directory, [s.getsockname()[1] for s in listeners], plan, first, cache,
                   target=True, engine=engine, population=population)
    others = [start(stack, directory, endpoints, plan, first+i, cache, engine=engine, population=population)
              for i, endpoints in enumerate(background, 1)]
    while clients or target.poll() is None:
        ready = select.select([*listeners, *clients], [], [], 120 if clients else .2)[0]
        if clients and not ready:
            raise TimeoutError("目标分片长时间无帧")
        for fd in ready:
            if fd in listeners:
                conn = stack.enter_context(fd.accept()[0])
                conn.settimeout(120)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                clients[stack.enter_context(conn.makefile("rb"))] = listeners[fd], conn
                continue
            req = read_frame(fd)
            if req is None:
                del clients[fd]
                continue
            role, conn = clients[fd]
            conn.sendall(packet(exchange(role, req)))
    for i, child in enumerate([target, *others]):
        require(child.wait(timeout=120) == 0, f"分片 {i} 失败")
    lines = (directory / "primary-0.log").read_text().splitlines()
    require("AutoStone opponent hand age: masked" in lines and not any(
        s.startswith("GUMBEL_REJECT ") for s in lines), "首片屏蔽缺失或模拟拒绝")
    require(cache == any(s.startswith("AutoStone bench client cache") for s in lines), "缓存开关未生效")
    return client_counts(directory, "primary", 1)[0] if cache else None


def capture(directory, plan, first, cache, servers, background=(), *, engine=None, population=None):
    recorded = 0
    # 转发已经会改变请求到达顺序，压缩和解析都留到对局结束。
    with TemporaryFile(dir=directory) as stream, ExitStack() as stack:
        def forward(role, req):
            nonlocal recorded
            payload = packet(req)
            reply = servers[role][2](SimpleNamespace(payload=payload))
            require(reply and not reply[0], "服务未成功返回")
            stream.writelines((bytes([ROLES.index(role)]), payload, packet(reply)))
            recorded += 1
            return reply

        client = play(stack, directory, plan, first, cache, forward, background,
                      engine=engine, population=population)
        raw_bytes = stream.tell()
        stream.seek(0)
        with gzip.open(directory / "rpc.gz", "xb", compresslevel=1) as compressed:
            shutil.copyfileobj(stream, compressed, 1 << 20)
    return dict(frames=recorded, raw_bytes=raw_bytes, client=client)


def record(source, out, cache, probe):
    m = fields(source)
    first, count = int(m["first"]), int(m["shards"])
    expected = SEARCH | {"workers": "1", "seeds": str(count), "primary.model": "candidate", "primary.opp_model": "baseline",
                         "mulligan_only": "0", "AUTOSTONE_BENCH_CLIENT_CACHE": "1",
                         "HEARTHPILOT_DECK_PREP": "1", "HEARTHPILOT_DECK_GRAPHS": "0",
                         "candidate_preparation": "flat_v1 public_counts", "baseline_preparation": "unsupported"}
    require(expected.items() <= m.items() and "duel_turn_ms" not in m and 1 <= count <= 8
            and ENGINE.samefile(m["engine"]) and SERVER.samefile(m["policy_server"])
            and (source / "duel.json").is_file() and not (source / "population.json").exists(), "需要原版固定搜索单路分片")
    identity = {k: m[k] for k in ("candidate", "baseline", "policy_server", "engine", "first")}
    plan = out / "plan.json"
    plan.write_bytes((source / "plan.json").read_bytes())
    schedule = json.loads(plan.read_bytes())
    original = games(source)
    require(schedule["First"] == first == original[0]["Seed"] and len(schedule["Pairs"]) == count, "首种子或排表长度不符")
    warm = source / "warm/plan.json"
    require(json.loads(warm.read_bytes())["First"] == first-1, "预热种子不符")
    env = os.environ | dict(HEARTHPILOT_DECK_PREP="1", HEARTHPILOT_DECK_GRAPHS="0", OMP_NUM_THREADS="1")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from bench_policy_service import server

    with ExitStack() as stack:
        servers = {k: stack.enter_context(server(SERVER, Path(m[k]), env)) for k in ROLES}
        endpoints = [s[1] for s in servers.values()]
        for pair in (endpoints, endpoints[::-1]):
            require(start(stack, out, pair, warm, first-1, cache, 2).wait(timeout=120) == 0, "预热失败")
        before = {k: control(port, "stats") for k, (_, port, _) in servers.items()}
        captured = capture(out, plan, first, cache, servers, [endpoints]*(count-1))
        service = {}
        for k, (_, port, _) in servers.items():
            end = control(port, "stats")
            service[k] = {key: end[key]-v for key, v in before[k].items()}
        pair = games(out)
        vs_source = {}
        for g, h in paired(original, pair):
            steps = zip_longest(g["DecisionTimes"], h["DecisionTimes"])
            vs_source[g["Seat"]] = dict(first=next((i for i, (u, v) in enumerate(steps) if u != v), None),
                                        winners=[g["Winner"], h["Winner"]], same_summary=g == h)
        result = dict(identity=identity, shards=count, **captured, cache=cache, service=service, vs_source=vs_source)
        hits, rows, tested = set(), 0, []
        for key, call in anchored(out, pair, captured["frames"]):
            if call.role == "baseline" and call.op == 3:
                rows += len(call.scores)
            if probe and list(key) == probe and call.op not in hits:
                tested.append(shape(call, servers[call.role][2]))
                hits.add(call.op)
        require(not cache or rows == captured["client"]["server_rows"], "R12a 分支送服行数不符")
        result.update(probe=probe, shapes=tested)
        with (out / "trace.json").open("x") as f:
            json.dump(result, f)
        return result


def replay(source, out):
    meta = json.loads((source / "trace.json").read_text())
    require(ENGINE.samefile(meta["identity"]["engine"]), "回放引擎不符")
    calls = tape(source)

    def respond(role, req):
        call = next(calls, None)
        require(call is not None, "多余的客户端请求")
        require((role, req) == (call.role, call.request), f"回放请求错位 {call.number}")
        return call.reply

    with ExitStack() as stack:
        client = play(stack, out, source / "plan.json", int(meta["identity"]["first"]), meta["cache"], respond)
    require(next(calls, None) is None, "回放未用完整份录制")
    require(games(source) == games(out), "去计时后的整局摘要变化")
    require(meta["client"] == client, "回放缓存边界改变")
    return dict(replay="ok", frames=meta["frames"], games=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "compare", "replay"))
    parser.add_argument("source", type=Path)
    parser.add_argument("other", type=Path, help="新私有输出目录，compare 时为第二份录制")
    parser.add_argument("--no-cache", action="store_true", help="仅录制时禁用客户端缓存和批内去重")
    parser.add_argument("--probe", nargs=2, type=int, metavar=("SEAT", "INDEX"), help="结束后单独复核该主座、决策号的批形")
    args = parser.parse_args()
    source, other = args.source.resolve(strict=True), args.other.resolve()
    if args.mode != "record" and (args.no_cache or args.probe):
        parser.error("只有 record 可调整缓存或追加批形复验")
    if args.probe and (args.probe[0] not in (1, 2) or args.probe[1] < 0):
        parser.error("--probe 主座应为 1 或 2，决策序号从 0 开始")
    if args.mode == "compare":
        result = compare(source, other)
    else:
        other.mkdir(mode=0o700)
        result = replay(source, other) if args.mode == "replay" else record(source, other, not args.no_cache, args.probe)
    print(json.dumps(result, ensure_ascii=False))

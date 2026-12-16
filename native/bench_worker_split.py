"""用同一份单路录制比较原生搜索的分片或回包节奏。仅限 Linux CPU，不运行模型。"""
import argparse
from collections import Counter, deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import resource
import select
import socket
import subprocess
import time


def read_frame(stream):
    header = stream.read(4)
    if not header:
        return None
    size = int.from_bytes(header, "big")
    if len(header) != 4 or not 0 < size <= 64 * 1024 * 1024:
        raise ValueError("无效帧头")
    body = stream.read(size)
    if len(body) != size:
        raise ValueError("截断帧")
    return body


def recording(stream):
    replies, counts, branches = {}, Counter(), Counter()
    control = read_frame(stream)
    if not control or control[0] or json.loads(control[1:]) not in ({"op": "vocab", "slot": 0}, {"op": "vocab"}):
        raise ValueError("第一帧须为槽位 0 的词表请求")
    request = control
    while True:
        response = read_frame(stream)
        if not response or response[0]:
            raise ValueError("缺少成功响应")
        packet = len(response).to_bytes(4, "big") + response
        if replies.setdefault(request, packet) != packet:
            raise ValueError("相同请求有不同响应，不能并发回放")
        previous, request = request, read_frame(stream)
        if not request:
            break
        if len(request) < 4 or request[0] not in (1, 2, 3) or request[1]:
            raise ValueError("只接受单槽 1/2/3 数据帧")
        if (request[0] == 1) != (request[2:4] == b"\0\0"):
            raise ValueError("数据帧行数不符")
        counts[request] += 1
        if request[0] == 3:
            branches[previous, request] += 1
    if not counts:
        raise ValueError("录制无数据帧")
    return control, replies, counts, branches


def process_cpu(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def recent_replies(last, now):
    # 下帧抵达即移出。连接可能活到整个进程结束，不能无限等它再发一帧。
    return [sent + .008 for _, sent in last.values() if sent + .008 > now]


def serve(stack, engines, tape, pace=None):
    control, replies, counts, branches = tape
    remaining, links = counts.copy(), branches.copy()
    clients, spans, last = {}, {}, {}
    gaps = []

    def accept(listener):
        sock = stack.enter_context(listener.accept()[0])
        sock.settimeout(15)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        stream = stack.enter_context(sock.makefile("rb"))
        clients[stream] = sock
        return stream

    # 每个进程先请求一次词表。两边都到达后再放行，以区分额外进程的初始化成本。
    for i, (listener, child) in enumerate(engines.items()):
        deadline = time.monotonic() + listener.gettimeout()
        while not select.select([listener], [], [], .1)[0]:
            if child.poll() is not None:
                raise RuntimeError(f"引擎在词表连接前退出，退出码 {child.returncode}，见 rollout-{i}.log")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"等待词表连接超时，见 rollout-{i}.log")
        if read_frame(accept(listener)) != control:
            raise ValueError("客户端与录制词表请求不符")
    init_cpu = sum(process_cpu(child.pid) for child in engines.values())
    ready = time.monotonic()
    for sock in clients.values():
        sock.sendall(replies[control])

    # 延迟各自从收齐请求起算，不把并发连接串成每帧一次 sleep。
    pending = deque()
    delay = 0.0
    recent = Counter()
    held = 0
    blocked = None
    blocked_seconds = 0.0
    while clients:
        timeout = 15
        while pending:
            due, stream, request = pending[0]
            now = time.monotonic()
            if now < due:
                timeout = due - now
                break
            if pace is not None:
                expiry = recent_replies(last, now)
                if pace and len(expiry) >= 3:
                    if blocked is None:
                        held += 1
                        blocked = now
                    timeout = min(expiry) - now
                    break
                if blocked is not None:
                    blocked_seconds += now - blocked
                    blocked = None
                recent[len(expiry)] += 1
            pending.popleft()
            clients[stream].sendall(replies[request])
            sent = time.monotonic()
            delay += sent - due
            last[stream] = request, sent
        readable, _, _ = select.select([*engines, *clients], [], [], timeout)
        if not readable and not pending:
            raise TimeoutError("未收到下一帧")
        for source in readable:
            if source in engines:
                accept(source)
                continue
            request = read_frame(source)
            if request is None:
                if any(stream == source for _, stream, _ in pending):
                    raise ValueError("客户端未收完响应即退出")
                last.pop(source, None)
                del clients[source]
                continue
            now = time.monotonic()
            previous, sent = last.pop(source, (control, ready))
            if not remaining[request]:
                raise ValueError(f"未知或多余请求，操作码 {request[0]}，长度 {len(request)}")
            remaining[request] -= 1
            spans.setdefault(source, [now, now])[1] = now
            if request[0] == 3:
                # 不同连接的顺序可以交错，同一连接内发往分支的相邻帧须与单路录制一致。
                if not links[previous, request]:
                    raise ValueError(f"分支前序请求不符，操作码 {previous[0]} → 3")
                links[previous, request] -= 1
                if previous[0] == 3:
                    gaps.append(now - sent)
            pending.append((now + .0012, source, request))
    if pending or any(remaining.values()) or any(links.values()):
        raise ValueError("录制请求或响应未用完")
    times = sorted((t, delta) for a, b in spans.values() for t, delta in ((a, 1), (b, -1)) if a < b)
    active = peak = 0
    full, previous = 0.0, ready
    for instant, delta in times:
        if active >= 8:
            full += instant - previous
        previous = instant
        active += delta
        peak = max(peak, active)
    gaps.sort()
    pacing = {}
    if pace is not None:
        if recent.total() != counts.total() or (pace and max(recent) >= 3):
            raise ValueError("回包计数或并发限制不符")
        pacing = dict(paced=pace, recent_peers=dict(sorted(recent.items())), held_replies=held,
                      head_wait_seconds=blocked_seconds)
    return dict(init_cpu=init_cpu, ready=ready, connections=len(spans), peak_connections=peak,
                span_seconds=sum(b - a for a, b in spans.values()), eight_seconds=full,
                send_late_us=delay * 1e6 / counts.total(), consecutive=len(gaps), gap_seconds=sum(gaps),
                gap_p95_us=gaps[(95 * len(gaps) - 1) // 100] * 1e6 if gaps else None, **pacing)


def run(build, plan, tape, target, processes, pace=None):
    # RUSAGE_CHILDREN 只计已回收的进程，先收引擎即可分开统计压缩成本。
    def finish(group):
        for child in group:
            if child.wait(timeout=15):
                raise RuntimeError(f"{child.args[0]} 退出码 {child.returncode}")
        return resource.getrusage(resource.RUSAGE_CHILDREN)

    config = json.loads(plan.read_bytes())
    seeds = len(config["Pairs"])
    if seeds < 4 or seeds % 2:
        raise ValueError("至少四个种子，且能均分给两个进程")
    workers = 8 // processes
    checker = build / "check_matchups_zstd"
    target.mkdir()
    parts, packs, engines = [], [], {}
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic()
    replay_start = time.process_time()
    with ExitStack() as stack:
        for i in range(processes):
            listener = stack.enter_context(socket.socket())
            listener.bind(("127.0.0.1", 0))
            listener.listen(16)
            listener.settimeout(15)
            part = target / f"rollout-{i}.jsonl.zst"
            parts.append(part)
            with part.open("xb") as output:
                pack = stack.enter_context(subprocess.Popen([checker, "--pack"], stdin=subprocess.PIPE, stdout=output))
            packs.append(pack)
            stack.callback(pack.kill)
            with pack.stdin, (target / f"rollout-{i}.log").open("xb") as log:
                fd = pack.stdin.fileno()
                command = [build / "cpp/Experiment", "autostone-rollout",
                           f"model=gpu:127.0.0.1:{listener.getsockname()[1]}/0", "opp_model=self",
                           "search_mode=gumbel", "rollout_k=16", "lethal_k=64", "lethal_ms=0",
                           "group_k=1", "mull_draws=4", "plan_reuse=0", "include_privileged=1",
                           f"workers={workers}", f"matchups={plan}", f"first={config['First'] + i * (seeds // processes)}",
                           f"seeds={seeds // processes}", f"out=/dev/fd/{fd}"]
                child = stack.enter_context(subprocess.Popen(
                    command, stdout=log, stderr=log, pass_fds=(fd,),
                    env=dict(os.environ, AUTOSTONE_BENCH_CLIENT_CACHE="1", CUDA_VISIBLE_DEVICES="")))
                stack.callback(child.kill)
                engines[listener] = child
        result = serve(stack, engines, tape, pace)
        engine = finish(engines.values())
        after = finish(packs)
    end = time.monotonic()
    result.update(processes=processes, workers=workers, elapsed=end - start,
                  after_vocab=end - result.pop("ready"), replay_cpu=time.process_time() - replay_start,
                  user=engine.ru_utime - before.ru_utime, system=engine.ru_stime - before.ru_stime,
                  pack_cpu=after.ru_utime + after.ru_stime - engine.ru_utime - engine.ru_stime,
                  major_faults=engine.ru_majflt - before.ru_majflt)
    checked = json.loads(subprocess.check_output([checker, plan, "--training", *parts]))
    if checked != json.loads(plan.with_name("record.checked").read_bytes()):
        raise ValueError("校验摘要和录制不一致")
    if checked["games"] != 2 * seeds or not checked["search_visits"]:
        raise ValueError("回放缺局或没有搜索访问")
    cache = Counter()
    for i in range(processes):
        log = (target / f"rollout-{i}.log").read_text()
        if "AutoStone opponent hand age: masked" not in log:
            raise ValueError("未确认对手手牌年龄已屏蔽")
        stats, = re.findall(r"AutoStone bench client cache slot=0 (.*)", log)
        shard = {key: int(n) for key, n in re.findall(r"(\w+)=(\d+)", stats)}
        if shard["rows"] != shard["cache_hits"] + shard["batch_hits"] + shard["server_rows"]:
            raise ValueError("分片缓存计数不符")
        cache.update(shard)
    rows = Counter()
    _, _, counts, branches = tape
    for req, n in counts.items():
        rows[req[0]] += n * (int.from_bytes(req[2:4], "little") or 1)
    if cache["server_rows"] != rows[3] or checked["steps"] != rows[1]:
        raise ValueError("分支行数或根策略请求数不一致")
    actual = subprocess.check_output(["zstd", "-qdc", *parts])
    original = subprocess.check_output(["zstd", "-qdc", plan.with_name("record.jsonl.zst").resolve(strict=True)])
    if sorted(actual.splitlines(True)) != sorted(original.splitlines(True)):
        raise ValueError("按局对齐的训练轨迹不一致")
    result.update(checked=checked, requests=counts.total(), rows=rows.total(),
                  branch_requests=branches.total(), cache=cache,
                  compressed=sum(p.stat().st_size for p in parts))
    if pace is not None:
        visits = checked["search_visits"]
        cpu = result["user"] + result["system"]
        result.update(after_vocab_visits_per_s=visits / result["after_vocab"],
                      engine_cpu_us_per_visit=cpu * 1e6 / visits,
                      after_vocab_cpu_us_per_visit=(cpu - result["init_cpu"]) * 1e6 / visits)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="与录制同版的 native/build")
    parser.add_argument("source", type=Path, help="含 plan.json、record.jsonl.zst、record.checked 和 rpc.zst 的录制目录")
    parser.add_argument("output", type=Path, help="新建的结果目录")
    parser.add_argument("--pace-replies", action="store_true", help="固定单进程八路，对比正常回包与限制同时恢复的连接数")
    parser.add_argument("--reverse", action="store_true", help="先跑双进程，回包实验则先跑限流组")
    args = parser.parse_args()
    # 旧录制通过软链接复用，部分 zstd 版本默认跳过软链接。
    trace = (args.source / "rpc.zst").resolve(strict=True)
    with subprocess.Popen(["zstd", "-qdc", trace], stdout=subprocess.PIPE) as proc:
        with proc.stdout:
            tape = recording(proc.stdout)
        if proc.wait():
            raise ValueError("录制解压失败")
    args.output.mkdir()
    arms = [("open", 1, False), ("paced", 1, True)] if args.pace_replies else [("1", 1, None), ("2", 2, None)]
    if args.reverse:
        arms.reverse()
    results = [run(args.build.resolve(), args.source.resolve() / "plan.json", tape,
                   args.output / name, n, pace) for name, n, pace in arms]
    if results[0]["cache"] != results[1]["cache"]:
        raise ValueError("两臂缓存计数不同")
    if args.pace_replies and not any(r["held_replies"] for r in results):
        raise ValueError("没有延迟过回包，无法判断收益")
    print("REPLAY_OK", flush=True)


if __name__ == "__main__":
    main()

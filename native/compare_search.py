"""用固定测试分数逐请求比较两版单路 Gumbel 采样，仅读取导出包的词表。"""
import argparse
from contextlib import ExitStack
from filecmp import cmp
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
sys.path.insert(0, str(HERE.parent / "exp"))
from autostone_gpu_server import FrameReader, REQUEST_HEADER, frame, read_frame


def rows(payload):
    op, slot, count = REQUEST_HEADER.unpack_from(payload)
    if slot or op not in (1, 2, 3) or (op == 1) != (count == 0):
        raise ValueError("只支持原版单槽策略和估值请求")
    reader = FrameReader(payload, REQUEST_HEADER.size)
    for _ in range(count or 1):
        row = reader.state(128, 44, 6)
        if op != 2:
            reader.actions(row)
        yield row
    if reader.offset != len(payload):
        raise ValueError("请求有多余字节")


def reply(payload, vocab):
    if payload[0] == 0:
        if json.loads(payload[1:]) != {"op": "vocab", "slot": 0}:
            raise ValueError("未知控制请求")
        return b"\0" + vocab
    op, _, count = REQUEST_HEADER.unpack_from(payload)
    answer = bytearray(b"\0")
    if op != 1:
        answer.extend(struct.pack("<i", count))
    for row in rows(payload):
        dense = row["dense"][:6].tolist()
        value = dense[0] - dense[1] + (dense[4] - dense[5]) * 0.25
        answer.extend(struct.pack("<f", value))
        if op != 2:
            # 让分数随合法动作改变，降低立即结束回合的倾向，以覆盖更深的搜索。
            logits = [((13 * src + 3 * tgt + 5 * pos + choice + 7 * j) % 23 - 11) / 8 - 2 * (kind == 5)
                      for j, (kind, src, tgt, pos, choice) in enumerate(row["act_info"].tolist())]
            answer.extend(struct.pack(f"<i{len(logits)}f", len(logits), *logits))
    return answer


def difference(left, right):
    if not left or not right or not left[0] or left[:4] != right[:4]:
        return f"帧头 {(left or b'')[:4].hex()} / {(right or b'')[:4].hex()}"
    for index, (a, b) in enumerate(zip(rows(left), rows(right))):
        changes = []
        for field, values in a.items():
            other = b[field]
            if values.shape != other.shape:
                changes.append(f"{field} 形状 {values.shape} / {other.shape}")
            elif values.tobytes() != other.tobytes():
                pos = next(i for i, (x, y) in enumerate(zip(values.flat, other.flat)) if x.tobytes() != y.tobytes())
                changes.append(f"{field}[{pos}] {values.flat[pos]} / {other.flat[pos]}")
        if changes:
            return f"第 {index + 1} 行 " + "，".join(changes)
    return f"帧长 {len(left)} / {len(right)}"


def compare(reference, candidate, policy, first, seeds):
    with ZipFile(policy) as package:
        name, = [p for p in package.namelist() if p.endswith("/extra/vocab.json")]
        vocab = package.read(name)
    checker = BUILD / "check_matchups_zstd"
    with TemporaryDirectory(dir=BUILD) as tmp, ExitStack() as stack:
        plan = Path(tmp) / "plan.json"
        with plan.open("wb") as output:
            subprocess.run([BUILD / "matchups", HERE / "hsguru-37.2.2-20261214.tsv", "100", first, seeds],
                           stdout=output, check=True)

        def launch(executable, label):
            listener = stack.enter_context(socket.socket())
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(60)
            model = f"gpu:127.0.0.1:{listener.getsockname()[1]}/0"
            path = Path(tmp) / f"{label}.jsonl.zst"
            with path.open("wb") as output:
                pack = stack.enter_context(subprocess.Popen([checker, "--pack"], stdin=subprocess.PIPE, stdout=output))
            with pack.stdin:
                fd = pack.stdin.fileno()
                process = stack.enter_context(subprocess.Popen([
                    executable, "autostone-rollout", "model=" + model, "opp_model=self", "search_mode=gumbel",
                    "rollout_k=16", "lethal_k=64", "lethal_ms=0", "group_k=1", "workers=1",
                    f"matchups={plan}", f"first={first}", f"seeds={seeds}", f"out=/dev/fd/{fd}"],
                    pass_fds=(fd,), env=dict(os.environ, AUTOSTONE_BENCH_CLIENT_CACHE="1")))
            stack.callback(process.kill)
            conn = stack.enter_context(listener.accept()[0])
            conn.settimeout(120)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return conn, stack.enter_context(conn.makefile("rb")), path, process, pack

        sock_a, stream_a, path_a, process_a, pack_a = launch(reference, "reference")
        sock_b, stream_b, path_b, process_b, pack_b = launch(candidate, "candidate")
        count = 0
        while True:
            left, right = read_frame(stream_a), read_frame(stream_b)
            if left != right:
                raise ValueError(f"第 {count + 1} 次请求不同，{difference(left, right)}")
            if left is None:
                break
            response = frame(reply(left, vocab))
            sock_a.sendall(response)
            sock_b.sendall(response)
            count += 1
        for path, process, pack in ((path_a, process_a, pack_a), (path_b, process_b, pack_b)):
            if process.wait(timeout=60) or pack.wait(timeout=60):
                raise RuntimeError(f"{path.name} 采样或压缩失败")
            subprocess.run([checker, plan, path], check=True)
        if count < 2 or not cmp(path_a, path_b, shallow=False):
            raise ValueError("缺少推理请求或完整轨迹字节不同")
        print(f"{count} 次请求和 {2 * int(seeds)} 局轨迹逐字节一致")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("policy", type=Path)
    parser.add_argument("first")
    parser.add_argument("seeds")
    compare(**vars(parser.parse_args()))

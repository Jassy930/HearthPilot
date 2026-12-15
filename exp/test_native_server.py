"""固定输入，与原版 CUDA 快速推理协议逐字节对照。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
from types import SimpleNamespace

from autostone_gpu_server import Handler, InferenceWorker, REQUEST_HEADER, control_rpc, frame, read_frame
from test_autostone_fast_inference import make_row, with_history
from test_autostone_stable_inference import real_rows, wire_row


def check(binary, policy, checkpoint, rollout):
    server = subprocess.Popen([binary, policy], stdout=subprocess.PIPE, text=True)
    worker = InferenceWorker("cuda", True, False, fast_sampling=True)
    try:
        ready = server.stdout.readline().split()
        if len(ready) != 2 or ready[0] != "READY":
            raise RuntimeError(f"Native server did not start: {ready}")
        port = int(ready[1])
        vocab = worker.reload(0, checkpoint)
        info = control_rpc(port, "vocab", slot=0)
        model, _, cfg, tag406, global_ids, eot_ids = worker.slots[0]
        assert info["vocab"] == vocab
        assert info["history_mode"] == cfg.history_mode
        assert info["has_delta_head"] == cfg.use_delta_head
        assert info["has_clock_head"] == (cfg.use_delta_head and cfg.use_clock_head)
        rows = real_rows(rollout, vocab, cfg)
        handler = SimpleNamespace(server=SimpleNamespace(worker=worker))

        def request(op, values):
            count = 0 if op == 1 else len(values) - int(op >= 4)
            return REQUEST_HEADER.pack(op, 0, count) + b"".join(map(wire_row, values))

        def connect():
            return socket.create_connection(("127.0.0.1", port), timeout=60)

        def rpc(payload):
            with connect() as sock, sock.makefile("rb") as stream:
                sock.sendall(frame(payload))
                return read_frame(stream)

        checked = 0
        for op in (1, 2, 3):
            source = rows[3 if op == 1 else op]
            assert source
            for count in ((1,) if op == 1 else (1, 4, 8, 17, 32, 64, 128, 192)):
                sub = source[:count]
                data = request(op, sub)
                expected = Handler.infer(handler, data)
                actual = rpc(data)
                if actual != expected:
                    diff = next((i for i, (x, y) in enumerate(zip(actual, expected)) if x != y), None)
                    raise AssertionError(f"op={op} rows={len(sub)} first different byte={diff} "
                                         f"actual={actual[:24]!r}, expected={expected[:24]!r}")
                checked += len(sub)

        # 超过图宽度时回退到真实尺寸，整批可能既无已打出卡牌也无剩余牌库。
        wide = make_row(65, 65)
        for name in ("deck", "deck_counts", "played", "played_counts"):
            wide[name] = wide[name][:0]
        components = make_row(8, 8)
        components["tok_comp_ids"][:] = [1, 2, 3, 4, 5, len(vocab)]
        for role in range(8):
            components["tok_comp_roles"][role, :] = role
            components["act_info"][role, 1:3] = [0, -1]
            components["act_ids"][role] = [role, len(vocab) - role]
        masked = make_row(6, eot=True)
        masked["tok_zone"][:] = [6, 6, 7, 7, 1, 3]
        if eot_ids:
            masked["tok_ids"][[0, 2]] = min(eot_ids)
        synthetic = ((1, wide), (2, masked), (3, make_row(0, 0)), (3, components),
                     *((1, with_history(make_row(4, 3), length)) for length in (0, 32, 33, 96, 97, 256)))
        for op, row in synthetic:
            data = request(op, [row])
            assert rpc(data) == Handler.infer(handler, data), f"synthetic opcode {op}"

        small = rows[3][0]
        bad = make_row(3, 1)
        bad["act_info"][0, 1] = 4
        nan = make_row(3, 1)
        nan["dense"][0] = float("nan")
        delta = make_row(3)
        delta["ev_delta"][0, 1] = float("inf")
        event = make_row(3)
        event["ev_meta"][0, 4] = 64
        valid = request(1, [small])
        # 同一请求横跨原尺寸批次和图批次。客户端提前发下一帧，前一帧的行必须仍然有效。
        split = request(3, [make_row(4, 3)] * 256 + [components])
        with connect() as sock, sock.makefile("rb") as stream:
            sock.sendall(frame(split) + frame(valid))
            assert read_frame(stream) == Handler.infer(handler, split)
            assert read_frame(stream) == Handler.infer(handler, valid)

        # 每个连接都恰好占满一批，合批顺序不会改变数值。断开的连接不能影响其余回包。
        full = [request(3, [make_row(4, actions)] * 256) for actions in (2, 5)]
        expected = [Handler.infer(handler, data) for data in full]
        with connect() as dropped:
            dropped.sendall(frame(full[0]))
        with ThreadPoolExecutor(2) as pool:
            assert list(pool.map(rpc, full)) == expected

        invalid = (valid[:-1], valid + b"x", request(3, [bad]), request(1, [nan]), request(2, [delta]),
                   REQUEST_HEADER.pack(2, 0, 65535), valid[:1] + b"\x01" + valid[2:],
                   request(2, [event]), request(2, [with_history(make_row(2), 257)]))
        with connect() as sock, sock.makefile("rb") as stream:
            for payload in invalid:
                sock.sendall(frame(payload))
                assert read_frame(stream)[:1] == b"\x01"
            sock.sendall(frame(valid))
            assert read_frame(stream) == Handler.infer(handler, valid)

        def concurrent_pair(pair, expected, batches=1):
            # 只暂停本测试拉起的子进程，保证两个已连接的请求出现在同一轮 poll 中。
            with connect() as a, connect() as b, a.makefile("rb") as sa, b.makefile("rb") as sb:
                for sock, stream in ((a, sa), (b, sb)):
                    sock.sendall(frame(b'\x00{"op":"stats"}'))
                    assert read_frame(stream)[0] == 0
                before = control_rpc(port, "stats")["batches"]
                try:
                    server.send_signal(signal.SIGSTOP)
                    assert os.WIFSTOPPED(os.waitpid(server.pid, os.WUNTRACED)[1])
                    a.sendall(frame(pair[0]))
                    b.sendall(frame(pair[1]))
                finally:
                    server.send_signal(signal.SIGCONT)
                assert read_frame(sa) == expected[0]
                assert read_frame(sb) == expected[1]
                assert control_rpc(port, "stats")["batches"] == before + batches

        pair = (request(1, [make_row(5, 3)]), request(2, [make_row(4, eot=True)]))
        concurrent_pair(pair, [Handler.infer(handler, payload) for payload in pair],
                        batches=1 if cfg.history_mode == "none" else 2)
        grouped = 0
        for op, flag in ((4, "has_delta_head"), (5, "has_clock_head")):
            # 根带结束事件，候选不带，确保分组掩码不依赖末条事件。
            groups = [[make_row(3, eot=True), make_row(5)], rows[2][:8]]
            payloads = [request(op, group) for group in groups]
            assert rpc(payloads[0][:-1])[0] == 1
            assert rpc(REQUEST_HEADER.pack(op, 0, 0))[0] == 1
            if not info[flag]:
                assert rpc(payloads[0])[0] == 1
                continue
            for group in (*groups, [make_row(0), make_row(0)], rows[2][:33]):
                data = request(op, group)
                assert rpc(data) == Handler.infer(handler, data), (op, len(group))
                grouped += len(group)
            results = worker.predict(model, len(vocab), cfg, op, groups, tag406_id=tag406,
                                     global_strip_ids=global_ids, eot_strip_ids=eot_ids)
            concurrent_pair(payloads, [bytes([op]) + b"".join(field.astype("<f4").tobytes() for field in result)
                                       for result in results])

        # 不同连接并发入队时形状可能变化，检查响应边界和动作个数。
        def concurrent(row):
            reply = rpc(request(1, [row]))
            assert reply[0] == 0 and struct.unpack_from("<i", reply, 5)[0] == len(row["act_info"])
            assert len(reply) == 9 + 4 * len(row["act_info"])
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(concurrent, rows[3]))
        print("identical_rows", checked, "synthetic_rows", len(synthetic), "mixed_rows", 2, "concurrent_rows", len(rows[3]),
              "grouped_rows", grouped, "pipelined_rows", 258, "parallel_rows", 512,
              "invalid_frames", len(invalid), "server", control_rpc(port, "stats"))
    finally:
        worker.close()
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "policy", "checkpoint", "rollout"):
        parser.add_argument(name, type=Path)
    check(**vars(parser.parse_args()))

"""从真实对局生成多牌组请求和期望响应，对照训练前向、TorchScript 及可选的原生服务。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
from pathlib import Path
import socket
import struct
from types import SimpleNamespace

import numpy as np
import torch

from autostone_gpu_server import REQUEST_HEADER, control_rpc, frame, read_frame
from multideck import load_decks, public_kind
from test_autostone_stable_inference import wire_row
import train_autostone as auto


def sample_games(games, key, single):
    for game in games:
        samples = game[key]
        if key == "Steps":
            samples = [s for s in samples if len(s["Actions"]) > 1]
        if not samples:
            continue
        indices = np.linspace(0, len(samples) - 1, 1 if single else min(8, len(samples)), dtype=int)
        subset = dict(game, Steps=[], Turn0Samples=[], EotSamples=[])
        subset[key] = [samples[i] for i in indices]
        yield game, subset
        if single:
            return


def value_is_eot(events, window):
    # 结束回合后可能紧跟烧牌，烧牌仍进入累计次数和原始历史。
    for event in reversed(events[-window:]):
        if event["EventType"] != 13:
            return event["EventType"] == 6 and bool(event["IsOwn"])
    return False


def request(op, key, games, vocab, cfg, decks, batch, *, histories=None):
    rows, counts = [], []
    cards = batch["start_cards"][batch["start_rows"]].cpu().numpy()
    for game in games:
        for sample in game[key]:
            seat = sample["Seat"]
            deck = decks[game["Primary"] if seat == game["Seat"] else game["Opponent"]]
            padded = cards[len(rows)]
            np.testing.assert_array_equal(padded[padded[:, 0] != 0], deck)
            events = game[f"EventsSeat{seat}"][:sample.get("EventCursor", 0)]
            if cfg.public_history != "counts":
                events = [dict(EventType=e["EventType"], IsOwn=e["IsOwn"], Turn=e["Turn"],
                               TargetSide=0, TurnStep=0, Delta6=[0.] * 6)
                          for e in events if public_kind(e["EventType"])]
            if op == 2 and value_is_eot(events, cfg.max_events) != (key == "EotSamples"):
                raise ValueError(f"Wire EOT mask differs from training for seed {game['Seed']}, seat {seat}")
            count = np.zeros(32, dtype="<i4")
            for event in events:
                kind = event["EventType"]
                if kind not in (0, 5, 8, 10):
                    count[kind + 16 * event["IsOwn"]] += 1
            counts.append(count)
            row = auto.encode_state(sample, vocab, actions=op != 2, config=cfg)
            history = auto.encode_events(events[-cfg.max_events:], vocab)
            if histories is not None:
                histories.append(history)
            row.update(history)
            rows.append(struct.pack("<i", len(deck)) + np.asarray(deck, dtype="<i4").tobytes()
                        + count.tobytes() + wire_row(row))
    logged = torch.as_tensor(np.stack(counts), device=batch["dense"].device).float().log1p()
    torch.testing.assert_close(batch["event_counts"], logged, rtol=0, atol=0)
    return REQUEST_HEADER.pack(op | 0x80, 0, 0 if op == 1 else len(rows)) + b"".join(rows)


def response(op, expected, sizes):
    data = bytearray(b"\0")
    if op != 1:
        data.extend(struct.pack("<i", len(sizes)))
    for row, n in zip(expected.cpu().numpy(), sizes, strict=True):
        assert np.isfinite(row[:n + 1]).all()
        data.extend(struct.pack("<f", row[0]))
        if op != 2:
            data.extend(struct.pack("<i", n))
            data.extend(row[1:n + 1].astype("<f4", copy=False).tobytes())
    return bytes(data)


def check_concurrent(port, payload):
    # 固定同一副牌和张量宽度，只改变公开血量。批大小会影响 BF16 舍入。
    def connect():
        return socket.create_connection(("127.0.0.1", port), timeout=60)

    def rpc(sock, stream, data):
        sock.sendall(frame(data))
        reply = read_frame(stream)
        assert reply and reply[0] == 0, reply
        return reply[1:]

    clients = 8
    cases = []
    with connect() as sock, sock.makefile("rb") as stream:
        row = bytearray(payload[REQUEST_HEADER.size:])
        dense = 4 + 16 * struct.unpack_from("<i", row)[0] + 32 * 4
        for hp in (0.2, 2.9):
            struct.pack_into("<f", row, dense + 3 * 4, hp)
            request = payload[:REQUEST_HEADER.size] + row
            expected = set()
            for n in range(1, clients + 1):
                result = rpc(sock, stream, REQUEST_HEADER.pack(0x83, 0, n) + row * n)
                assert struct.unpack_from("<i", result)[0] == n and (len(result) - 4) % n == 0
                size = (len(result) - 4) // n
                expected.update(result[i:i + size] for i in range(4, len(result), size))
            cases.append((request, expected))

    def repeat(i):
        with connect() as sock, sock.makefile("rb") as stream:
            for j in range(24):
                request, expected = cases[(i + j) % len(cases)]
                assert rpc(sock, stream, request) in expected, (i, j)

    with ThreadPoolExecutor(clients) as pool:
        list(pool.map(repeat, range(clients)))
    print(f"concurrent clients={clients} rows={24 * clients} OK")


@torch.no_grad()
def check(checkpoint, policy, rollout, out, device, port, mask_hand_age=False):
    model, vocab = auto.load_checkpoint(checkpoint, device, mask_hand_age=mask_hand_age)
    model.eval().requires_grad_(False)
    cfg = model.config
    extra = {"vocab.json": "", "preprocess": ""}
    traced = torch.jit.load(str(policy), map_location=device, _extra_files=extra).eval()
    info = json.loads(extra["vocab.json"])
    public = cfg.public_history != "counts"
    assert cfg.use_deck_context and info["use_deck_context"]
    assert info["history_mode"] == ("public" if public else "none")
    assert info.get("public_history", "counts") == cfg.public_history
    assert info["vocab"] == vocab
    assert info.get("mask_hand_age", False) == cfg.mask_hand_age
    assert info.get("action_head", "v3") == cfg.action_head and info.get("token_init") == cfg.token_init
    assert info.get("combat_bias", False) == cfg.combat_bias, "Policy combat_bias mismatch"
    assert info.get("deck_summary", False) == cfg.deck_summary, "Policy deck_summary mismatch"
    assert info.get("resource_encoder", "mean") == cfg.resource_encoder
    assert info.get("v4_size") == cfg.variants().get("v4_size"), "Policy v4_size mismatch"
    assert info.get("aux_task") == cfg.aux_task
    assert info.get("card_init") == cfg.card_init
    assert cfg.variants().items() <= info.items()
    assert extra["preprocess"].split()[1] == (b"deck_v2" if public else b"deck_v1")
    if port:
        remote = control_rpc(port, "vocab", slot=0)
        assert remote["use_deck_context"] and remote["vocab"] == vocab
        assert remote.get("action_head", "v3") == cfg.action_head and remote.get("token_init") == cfg.token_init
        assert remote.get("combat_bias", False) == cfg.combat_bias, "Server combat_bias mismatch"
        assert remote.get("deck_summary", False) == cfg.deck_summary, "Server deck_summary mismatch"
        assert remote.get("resource_encoder", "mean") == cfg.resource_encoder
        assert remote.get("v4_size") == info.get("v4_size"), "Server v4_size mismatch"
        assert remote.get("public_history", "counts") == cfg.public_history
        assert remote["history_mode"] == info["history_mode"]
        assert remote.get("aux_task") == cfg.aux_task
        assert remote.get("card_init") == cfg.card_init
        assert cfg.variants().items() <= remote.items()
    games = list(islice(auto.read_games([rollout]), 4))
    args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=load_decks([rollout.parent], vocab))
    out.mkdir(parents=True, exist_ok=True)
    for op, key in ((1, "Steps"), (2, "Turn0Samples"), (2, "EotSamples"), (3, "Steps")):
        selected = list(sample_games(games, key, op == 1))
        assert selected, f"Missing {key}"
        # 只编码抽中的行，保留完整双座日志供跨回合重来校验。
        subset = [part for _, part in selected]
        encoded = (auto.encode_trajectory(g, vocab, args, config=cfg, samples=part) for g, part in selected)
        inputs, _ = auto.pack_trajectories(encoded, device, config=cfg)
        batch = inputs[0]
        histories = [] if public else None
        payload = request(op, key, subset, vocab, cfg, args.decks, batch, histories=histories)
        with torch.autocast(device, dtype=torch.bfloat16, cache_enabled=False):
            ref = model.forward_game_trajectory(*inputs)
            expected = torch.cat((ref["value_logit"][:, None], ref["policy_logits"]), dim=1)
            memory = model.encode_starting_decks(batch["start_cards"])
        with torch.jit.optimized_execution(False):
            encoded = traced.encode_decks(batch.pop("start_cards"))
            torch.testing.assert_close(encoded, memory, atol=0, rtol=0)
            batch["start_memory"], batch["start_mask"] = encoded
            if public:
                # 按实际帧宽度合批，清除无关列，独立对照训练的定宽前缀。
                packed = auto.pack_history(histories, device)
                packed["ev_meta"][..., 2:4] = 0
                batch.update(ev_meta=packed["ev_meta"], ev_lengths=packed["ev_lengths"])
            values = traced.values({k: v for k, v in batch.items() if not k.startswith("act_")})
            torch.testing.assert_close(values, expected[:, :1], atol=0, rtol=0)
            if op != 2:
                torch.testing.assert_close(traced(batch), expected, atol=0, rtol=0)
        reply = response(op, expected, batch["act_mask"].sum(1).tolist())
        name = f"{op | 0x80:02x}-{key}"
        (out / f"{name}.request").write_bytes(frame(payload))
        (out / f"{name}.expected").write_bytes(frame(reply))
        if port:
            with socket.create_connection(("127.0.0.1", port), timeout=60) as sock, sock.makefile("rb") as stream:
                # 同一批再发一次，覆盖服务复用起始牌组表示的路径。
                for attempt in range(2):
                    sock.sendall(frame(payload))
                    actual = read_frame(stream)
                    if not actual or actual[0] != 0:
                        raise RuntimeError(f"{name} rejected: {actual!r}")
                    if actual != reply:
                        first = next((i for i, (a, b) in enumerate(zip(actual, reply)) if a != b),
                                     min(len(actual), len(reply)))
                        raise AssertionError(f"{name} attempt {attempt + 1} first different payload byte {first}")
            if op == 1:
                check_concurrent(port, payload)
        print(f"{name} rows={len(expected)} decks={len(encoded[0])} bytes={len(payload)} OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    auto.add_hand_age_option(parser)
    for field in ("checkpoint", "policy", "rollout", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--port", type=int, help="已启动且加载同一策略的本机服务端口")
    check(**vars(parser.parse_args()))

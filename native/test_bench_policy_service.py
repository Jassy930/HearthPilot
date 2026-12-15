"""不启动 GPU，核对基准输入、逐帧对照和计时边界。"""

import json
import struct
from zipfile import ZipFile

import pytest
import torch

import bench_policy_service as bench
from autostone_gpu_server import FrameReader
from check_multideck_policy import request


def sample():
    event = dict(EventType=6, IsOwn=True, TargetSide=0, TurnStep=1, Turn=3, Delta6=[0.] * 6)
    action = dict(ActionType=5, SourceTokenIdx=0, TargetTokenIdx=0, Position=0, ChooseOne=0,
                  HasTarget=False, TargetIsOwnHero=False, TargetIsEnemyHero=False, IsMinionPlayWithBoard=False)
    state = dict(Dense128=[1.] * 128, OwnDeck=[dict(Id="b", Count=2), dict(Id="a", Count=1)],
                 OppPlayed=[], Tokens=[])
    step = dict(Seat=2, EventCursor=2, State=state, Actions=[action, action], OppHandIds=["secret"])
    return dict(Seed=10, Seat=1, GroupId=0, Primary="P", Opponent="O", Steps=[step], EotSamples=[step],
                EventsSeat2=[event | {"EventType": 5}, event, event | {"EventType": 13}])


def test_visible_inputs(monkeypatch, tmp_path):
    game = sample()
    monkeypatch.setattr(bench, "SIZES", (1,))
    monkeypatch.setattr(bench, "read_plan", lambda *_: {10: ("P", "O")})
    monkeypatch.setattr(bench, "read_shard", lambda _: [json.dumps(game)])
    pools, games = bench.samples(tmp_path / "shard")
    assert games == [(10, 1)]
    vocab, decks = {"a": 1, "b": 2}, {"O": ((2, 2, 0, 1),)}
    cfg = bench.AutoConfig(history_mode="none", mask_hand_age=True, use_deck_context=True)
    counts = torch.zeros(1, 32)
    counts[0, 22] = 1
    batch = dict(dense=torch.empty(1, 128), start_rows=[0], start_cards=torch.tensor([decks["O"]]),
                 event_counts=counts.log1p())
    for op, kind in ((1, "Steps"), (2, "EotSamples")):
        q = bench.query(op, pools[kind], vocab, decks)
        assert q.payload == bench.frame(request(op, kind, [game], vocab, cfg, decks, batch))
    game["Steps"][0]["EventCursor"] = 4
    with pytest.raises(ValueError, match="游标"):
        bench.samples(tmp_path / "shard")


def test_service_timing_reads_only_training_offsets(tmp_path, monkeypatch):
    from distill_data import file_stamp

    monkeypatch.setattr(bench, "SIZES", (1,))
    monkeypatch.setattr(bench, "read_plan", lambda *_: {s: ("P", "O") for s in (10, 11, 12)})
    plan, shard, path = (tmp_path / name for name in ("plan.json", "rollout-0.jsonl", "data.pt"))
    plan.write_text("{}")
    # 两个非训练偏移不能交给服务，也不应当尝试解析。
    shard.write_bytes(b"validation\nheld\n" + json.dumps(sample() | {"Seed": 12}).encode() + b"\n")
    offset = len(b"validation\nheld\n")
    source = dict(files=[file_stamp(shard), file_stamp(plan)], held=[11])
    train = [(0, offset, 12)]
    index = dict(source=source, splits=[train, [(0, 0, 10)], [(0, 11, 11)]])
    torch.save(index, path)
    assert bench.samples(shard, path)[1] == [(12, 1)]
    for changed in (10, 11, 13):
        train[0] = (0, offset, changed)
        torch.save(index, path)
        with pytest.raises(ValueError, match="训练"):
            bench.samples(shard, path)
    train[0] = (0, offset, 12)
    torch.save(index, path)
    plan.write_text("changed")
    with pytest.raises(ValueError, match="排表"):
        bench.samples(shard, path)


def test_branch_and_value():
    g = sample()
    rows = [(g["Steps"][0], "O", g["EventsSeat2"][:2])] * 8
    q = bench.query(3, rows, {}, None)
    assert q.payload[4:8] == b"\x03\0\x08\0"
    reader = struct.unpack_from
    assert reader("<5f", q.payload, 8 + 84 * 4) == (0.,) * 5
    assert reader("<ii", q.payload, 8 + 512 + 3 * 4 + 2 * 8) == (0, 2)
    assert q.states == q.remaining == 1 and q.decks == 0
    assert q.wire_widths == dict(deck=2, played=0, tok_ids=0, act_info=2, ev_meta=0, start_cards=0)
    out = struct.pack("<Bi", 0, 8) + struct.pack("<fi2f", 1., 2, 2., 2.) * 8
    q.validate(out)
    for invalid in (b"", b"\1", out[:-1], out + b"x", out[:1] + b"\0" + out[2:],
                    out[:9] + b"\1" + out[10:], out[:13] + struct.pack("<f", float("nan")) + out[17:]):
        with pytest.raises(ValueError):
            q.validate(invalid)
    value = bench.query(2, rows, {}, None)
    assert value.wire_widths == q.wire_widths | dict(act_info=0, ev_meta=2)
    value.validate(struct.pack("<Bi8f", 0, 8, *range(8)))
    with pytest.raises(ValueError):
        value.validate(out)


def test_mixed_widths():
    g = sample()
    step = g["Steps"][0]
    token = dict(CardId="a", Zone=2, Slot=0, Attrs=[])
    state = dict(step["State"], OwnDeck=[], OppPlayed=[dict(Id="b", Count=1)], Tokens=[token])
    rows = [(step, "A", []), (dict(step, State=state, Actions=step["Actions"][:1]), "B", g["EventsSeat2"])]
    decks = {"A": ((1, 2, 0, 1), (2, 1, 0, 1)), "B": ((2, 1, 0, 1),)}
    for order in (rows, rows[::-1]):
        q = bench.query(3, order, {"a": 1, "b": 2}, decks, public=True)
        assert q.wire_widths == dict(deck=2, played=1, tok_ids=1, act_info=2, ev_meta=2, start_cards=2)
        assert sum(q.actions) == 3


def test_public_history(monkeypatch, tmp_path):
    game = sample()
    step = game["Steps"][0]
    a, b = game["EventsSeat2"][:2]
    a = a | dict(EventType=1, SourceCardId="secret", TargetCardId="secret", TargetSide=2, Delta6=[1.] * 6)
    hidden = [a | {"EventType": k} for k in (0, 5, 8, 10, 11, 12, 14, 15)]
    prefix = [a] * 255 + hidden
    rows = [(step, "O", prefix + [b, a]), (step, "O", prefix + [a, b])]
    decks = {"O": ((1, 1, 0, 1),)}
    monkeypatch.setattr(bench, "SIZES", (2,))
    monkeypatch.setattr(bench, "load_decks", lambda *_: decks)
    info = dict(vocab={"secret": 1}, history_mode="none", arch_version=3, use_deck_context=True, static_weights=True)
    pools = {"Steps": rows}
    legacy = bench.prepare(pools, tmp_path, info)["Steps", 2]
    assert legacy[0].payload == legacy[1].payload and legacy[0].states == 1
    info["history_mode"] = "public"
    with pytest.raises(ValueError, match="public_history"):
        bench.prepare(pools, tmp_path, info)
    for mode in ("public_counts", "recent", "turns", "decay"):
        info["public_history"] = mode
        x, y = bench.prepare(pools, tmp_path, info)["Steps", 2]
        assert x.payload[4:8] == b"\x83\0\x02\0"
        assert x.payload != y.payload and x.states == y.states == 2
        assert x.wire_widths == y.wire_widths == dict(deck=2, played=0, tok_ids=0, act_info=2, ev_meta=256, start_cards=1)
        assert len(x.payload) - len(legacy[0].payload) == 2 * 256 * 37
        reader = FrameReader(x.payload, 8)
        for tail in ([6, 1], [1, 6]):
            assert reader.count(200) == 1
            reader.array("<i4", 4)
            counts = reader.array("<i4", 32)
            assert counts[17] == 256 and counts[22] == 1 and counts.sum() == 257
            row = reader.state(128, 44, 6)
            assert row["ev_meta"][:, 0].tolist() == [1] * 254 + tail
            assert not any(row[k].any() for k in ("ev_src", "ev_tgt", "ev_delta"))
            assert not row["ev_meta"][:, 2:4].any() and (row["ev_meta"][:, 4] == 3).all()
            reader.actions(row)
        assert reader.offset == len(x.payload)


def test_batch_drift_uses_same_rows_and_checks_reference(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "SIZES", (1, 2))
    step = sample()["Steps"][0]
    items = [(step, "A", []), (dict(step, Actions=step["Actions"][:1]), "B", [])]
    pools = {"Steps": items, "EotSamples": items}
    info = dict(history_mode="none", vocab={})

    def rpc(q):
        op = q.payload[4]
        reply = b"\0" if op == 1 else struct.pack("<Bi", 0, len(q.actions))
        for n in q.actions:
            if op == 2:
                reply += struct.pack("<f", len(q.actions))
            else:
                reply += struct.pack(f"<fi{n}f", n, n, *([0., 1. if op == 1 else -1.][:n]))
        return reply

    rows, expected = bench.batch_drift(pools, tmp_path, info, rpc)
    policy, reverse, value, _ = rows
    assert policy["rows"] == 2 and policy["top1_changed"] == policy["logits_changed"] == 1
    assert 0 < policy["kl_mean"] < policy["kl_max"]
    assert reverse["top1_changed"] == reverse["value_changed"] == 0
    assert value["value_mae"] == 1 and "kl_mean" not in value
    assert bench.batch_drift(pools, tmp_path, info, rpc, expected)[0] == rows
    expected["Steps", 1, 1] = b"wrong"
    with pytest.raises(ValueError, match="对照不符"):
        bench.batch_drift(pools, tmp_path, info, rpc, expected)


def test_measure(monkeypatch):
    pair = [bench.Query(bytes([k]), [0], 0, 1, 1, {"tok_ids": k}) for k in (1, 2)]
    cases = {("EotSamples", 1): pair}
    expected = {("EotSamples", 1): [b"a", b"b"]}
    clock = iter((0, 1000000, 0, 1000000, 0, 1000, 0, 3000))
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: next(clock))
    calls = []

    def rpc(q):
        calls.append(q)
        return b"a" if q is pair[0] else b"b"

    def stats():
        return dict(batches=len(calls), rows=len(calls), graphs=1, fallback=0, ties=0)

    result, = bench.measure(cases, rpc, stats, expected, 2, 2)
    assert calls == pair * 2 and result["p50_us"] == 2 and result["rows_per_s"] == 500000
    assert result["measured"] == dict(batches=2, rows=2, graphs=0, fallback=0, ties=0)
    assert [x["p50_us"] for x in result["inputs"]] == [1, 3]
    clock = iter((0, 50000, 0, 50000, 0, 50000, 0, 3000, 0, 1000, 0, 5000))
    calls.clear()
    odd, = bench.measure(cases, rpc, stats, expected, 3, 3)
    assert calls == pair * 3
    assert [(x["wire_widths"], x["samples"], x["p50_us"]) for x in odd["inputs"]] == [
        ({"tok_ids": 1}, 1, 1), ({"tok_ids": 2}, 2, 4)]
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: 0)
    with pytest.raises(ValueError, match="对照不符"):
        bench.measure(cases, lambda _: b"a", stats, expected, 2, 2)
    with pytest.raises(ValueError, match="计数不符"):
        bench.measure(cases, lambda q: b"a" if q is pair[0] else b"b", stats, expected, 2, 2)


def test_model_metadata(tmp_path):
    policy = tmp_path / "policy.pt"
    for variants in ({}, {"token_init": "both"}, {"action_head": "flat", "resource_encoder": "mean"},
                     {"v4_size": "m"}, {"v4_size": "l", "action_head": "query"}):
        info = dict(arch_version=3, vocab={"a": 1}, **variants)
        with ZipFile(policy, "w") as package:
            package.writestr("policy/extra/vocab.json", json.dumps(info))
        meta = bench.model_metadata(policy, info)
        assert meta["prepared"] is None
        for key in ("token_init", "action_head", "resource_encoder", "v4_size"):
            assert meta[key] == variants.get(key)
        with pytest.raises(ValueError, match="与导出包不符"):
            bench.model_metadata(policy, info | {"token_init": "positions"})


def test_public_preprocess(tmp_path):
    policy = tmp_path / "policy.pt"
    info = dict(history_mode="public", public_history="turns", use_deck_context=True)
    for mode in ("deck_v1", "deck_v2"):
        with ZipFile(policy, "w") as package:
            package.writestr("policy/extra/vocab.json", json.dumps(info))
            package.writestr("policy/extra/preprocess", f"3 {mode} 32 16 0 0")
            package.writestr("policy/extra/prepared", "flat_v1 turns")
        if mode == "deck_v1":
            with pytest.raises(ValueError, match="deck_v2"):
                bench.model_metadata(policy, info)
        else:
            metadata = bench.model_metadata(policy, info)
            assert metadata["public_history"] == "turns" and metadata["prepared"] == "flat_v1 turns"


def test_reference_disables_deck_optimizations(monkeypatch):
    from types import SimpleNamespace

    env = {"HEARTHPILOT_DECK_GRAPHS": "1", "HEARTHPILOT_DECK_PREP": "1", "CUDA_VISIBLE_DEVICES": "0"}

    def reference(binary, policy, child):
        assert binary == "baseline"
        assert child == env | {"HEARTHPILOT_DECK_GRAPHS": "0", "HEARTHPILOT_DECK_PREP": "0"}
        raise RuntimeError("checked")

    monkeypatch.setattr(bench, "server", reference)
    with pytest.raises(RuntimeError, match="checked"):
        bench.bench(SimpleNamespace(reference="baseline"), "C", None, {}, env)
    assert env["HEARTHPILOT_DECK_GRAPHS"] == env["HEARTHPILOT_DECK_PREP"] == "1"

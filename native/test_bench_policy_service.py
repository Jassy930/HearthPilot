"""不启动 GPU，核对基准输入、逐帧对照和计时边界。"""

import json
import struct
from zipfile import ZipFile

import pytest
import torch

import bench_policy_service as bench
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


def test_branch_and_value():
    g = sample()
    rows = [(g["Steps"][0], "O", g["EventsSeat2"][:2])] * 8
    q = bench.query(3, rows, {}, None)
    assert q.payload[4:8] == b"\x03\0\x08\0"
    reader = struct.unpack_from
    assert reader("<5f", q.payload, 8 + 84 * 4) == (0.,) * 5
    assert reader("<ii", q.payload, 8 + 512 + 3 * 4 + 2 * 8) == (0, 2)
    assert q.states == q.remaining == 1 and q.decks == 0
    out = struct.pack("<Bi", 0, 8) + struct.pack("<fi2f", 1., 2, 2., 2.) * 8
    q.validate(out)
    for invalid in (b"", b"\1", out[:-1], out + b"x", out[:1] + b"\0" + out[2:],
                    out[:9] + b"\1" + out[10:], out[:13] + struct.pack("<f", float("nan")) + out[17:]):
        with pytest.raises(ValueError):
            q.validate(invalid)
    value = bench.query(2, rows, {}, None)
    value.validate(struct.pack("<Bi8f", 0, 8, *range(8)))
    with pytest.raises(ValueError):
        value.validate(out)


def test_measure(monkeypatch):
    pair = [bench.Query(bytes([k]), [0], 0, 1, 1) for k in (1, 2)]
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
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: 0)
    with pytest.raises(ValueError, match="对照不符"):
        bench.measure(cases, lambda _: b"a", stats, expected, 2, 2)
    with pytest.raises(ValueError, match="计数不符"):
        bench.measure(cases, lambda q: b"a" if q is pair[0] else b"b", stats, expected, 2, 2)


def test_model_metadata(tmp_path):
    policy = tmp_path / "policy.pt"
    for variants in ({}, {"token_init": "both"}, {"action_head": "flat", "resource_encoder": "mean"}):
        info = dict(arch_version=3, vocab={"a": 1}, **variants)
        with ZipFile(policy, "w") as package:
            package.writestr("policy/extra/vocab.json", json.dumps(info))
        meta = bench.model_metadata(policy, info)
        for key in ("token_init", "action_head", "resource_encoder"):
            assert meta[key] == variants.get(key)
        with pytest.raises(ValueError, match="与导出包不符"):
            bench.model_metadata(policy, info | {"token_init": "positions"})

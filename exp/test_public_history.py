from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from check_multideck_policy import request
from multideck import public_kind, public_summary
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import DECKS, inputs_for
import train_autostone as auto
import train_distill as distill


@pytest.mark.parametrize(("collector", "learner"), [
    ("counts", "recent"), ("counts", "public_counts"), ("public_counts", "counts"),
    ("turns", "counts"), ("recent", "decay"), ("public_counts", "turns")])
def test_teacher_and_student_use_their_own_counts(monkeypatch, collector, learner):
    g = game()
    g["EventsSeat1"][1]["EventType"] = 11
    g["EventsSeat1"].insert(0, event(12, 1, 0))
    g["Steps"][0]["EventCursor"] = 3
    old = tiny(5, 44, True, public_history=collector).eval()
    student = tiny(5, 42, True, public_history=learner)
    args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=DECKS, device="cpu",
                           bf16=False, gumbel_cvisit=10., gumbel_cscale=.5, q_norm="none", q_norm_eps=.01)
    inputs, targets = auto.trajectory_batch([g], VOCAB, "cpu", args, config=student.config)
    prior = inputs_for(g, old.config)[0]
    for batch, mode in ((prior, collector), (inputs[0], learner)):
        assert batch["event_counts"][0].nonzero().flatten().tolist() == ([1, 11, 28] if mode == "counts" else [1])
    rebuilt = auto.reference_trajectory_inputs(old, student.config, inputs, [g], VOCAB, args)
    torch.testing.assert_close(rebuilt[0], prior, rtol=0, atol=0)
    original = old.forward_game_trajectory

    def checked(batch, *rest):
        torch.testing.assert_close(batch, prior, rtol=0, atol=0)
        return original(batch, *rest)

    monkeypatch.setattr(old, "forward_game_trajectory", checked)
    distill.update(student, old, auto.online_optimizer(student, .0003), inputs, targets, args)
    torch.testing.assert_close(inputs[0], inputs_for(g, student.config)[0], rtol=0, atol=0)
    if learner == "recent":
        assert student.public_events.event.weight.grad.abs().sum() > 0


def test_public_counts_reuses_the_exact_c_model_without_reading_order():
    legacy = tiny(5, 42, True).eval()
    public = tiny(5, 42, True, public_history="public_counts").eval()
    torch.testing.assert_close(legacy.state_dict(), public.state_dict(), rtol=0, atol=0)
    g = branch([event(12), event(1), event(13)], 3)
    clean = branch(g["EventsSeat1"][1:], 2)
    batch = inputs_for(g, public.config)[0]
    torch.testing.assert_close(batch, inputs_for(clean, public.config)[0], rtol=0, atol=0)
    torch.testing.assert_close(public(batch), legacy(inputs_for(clean, legacy.config)[0]), rtol=0, atol=0)
    assert not torch.equal(legacy(inputs_for(g, legacy.config)[0])["policy_logits"], public(batch)["policy_logits"])


def event(kind, own=0, turn=1):
    return dict(EventType=kind, IsOwn=own, Turn=turn, TargetSide=3, TurnStep=2,
                SourceCardId="a", TargetCardId="b", Delta6=[1] * 6)


def branch(events, *cursors):
    g = game()
    g["EventsSeat1"] = events
    g["Steps"] = [dict(g["Steps"][0], EventCursor=c) for c in cursors]
    g["Turn0Samples"] = []
    return g


@pytest.mark.parametrize("mode", ["public_counts", "recent", "turns", "decay"])
@torch.no_grad()
def test_visibility_before_window_and_wire(mode):
    assert [k for k in range(16) if public_kind(k)] == [1, 2, 3, 4, 6, 7, 9, 13]
    model = tiny(5, 42, True, public_history=mode).eval()
    events = [event(13, 1), event(9)] + [event(2, 1)] * 254 + [event(6, 1)]
    g = branch(events, 0, 1, 256, 257)
    before = inputs_for(g, model.config)
    batch = before[0]
    assert batch["ev_lengths"].tolist() == [0, 1, 256, 256]
    assert batch["ev_meta"][:, 0, 0].tolist() == [0, 13, 13, 9]
    assert batch["event_counts"][-1, 29] > 0
    expected = model.forward_game_trajectory(*before)
    ignored = [event(k, 1, 61) for k in (0, 5, 8, 10, 11, 12, 14, 15)]
    changed = [dict(e, TurnStep=14, TargetSide=5, SourceCardId="s", TargetCardId="s",
                    Delta6=[-4] * 6) for e in events]
    for private in (ignored, ignored[::-1]):
        full = private + changed[:-1] + private + changed[-1:] + [event(4, 0, 62)]
        n = len(private)
        h = branch(full, n, n + 1, 256 + 2 * n, 257 + 2 * n)
        actual = inputs_for(h, model.config)
        torch.testing.assert_close(actual[0], batch, rtol=0, atol=0)
        torch.testing.assert_close(model.forward_game_trajectory(*actual), expected, rtol=0, atol=0)
        wire = []
        payload = request(3, "Steps", [h], VOCAB, model.config, DECKS, actual[0], histories=wire)
        assert payload[0] == 0x83
        raw = auto.pack_history(wire, "cpu")
        assert not any(raw[k].count_nonzero() for k in ("ev_src", "ev_tgt", "ev_delta"))
        torch.testing.assert_close(raw["ev_meta"], batch["ev_meta"], rtol=0, atol=0)
        raw["ev_meta"][..., 2:4] = torch.tensor([5, 14])
        raw["ev_src"].fill_(2)
        raw["ev_tgt"].fill_(4)
        raw["ev_delta"].fill_(123)
        torch.testing.assert_close(model(dict(batch, **raw)), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="EventCursor"):
        inputs_for(branch(events, len(events) + 1), model.config)
    with pytest.raises(ValueError, match="future"):
        inputs_for(branch([event(1, 1, 2), event(2)], 2), model.config)
    empty = inputs_for(branch([], 0), model.config)
    assert not empty[0]["ev_meta"].any() and not empty[0]["event_counts"].any()
    torch.testing.assert_close(model(empty[0]), {k: v[:1] for k, v in expected.items()})


@pytest.mark.parametrize("mode", ["public_counts", "recent", "turns", "decay"])
@torch.no_grad()
def test_order_and_independent_seats_and_forks(mode):
    model = tiny(5, 42, True, public_history=mode).eval()
    a, b, end = event(1), event(2), event(6)
    games = [branch(events, 0, 2, 4) for events in (
        [a, b, end, event(4, 1, 2)], [b, a, end, event(4, 1, 2)], [a, b, event(4, 1), event(6, 0, 2)])]
    for g in games:
        g["Steps"][-1]["State"] = dict(g["Steps"][-1]["State"], Turn=2)
        g["EventsSeat2"] = [event(13)]
        g["Steps"].append(dict(g["Steps"][0], Seat=2, EventCursor=1))
    args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=dict(DECKS, other=DECKS["mine"]))
    inputs, _ = auto.trajectory_batch(games, VOCAB, "cpu", args, config=model.config)
    batch = inputs[0]
    assert batch["ev_meta"][3::4, 0, 0].tolist() == [13] * 3
    output = model.forward_game_trajectory(*inputs)
    for i, g in enumerate(games):
        for j, sample in enumerate(g["Steps"]):
            single, _ = auto.trajectory_batch([dict(g, Steps=[sample])], VOCAB, "cpu", args, config=model.config)
            k = i * 4 + j
            torch.testing.assert_close(model(single[0]), {name: t[k:k + 1] for name, t in output.items()})
    assert torch.equal(batch["event_counts"][2], batch["event_counts"][6])
    for tensor in output.values():
        assert torch.equal(tensor[1], tensor[9]) and torch.equal(tensor[3], tensor[11])
        assert torch.equal(tensor[2], tensor[6]) == (mode != "recent")
        assert torch.equal(tensor[2], tensor[10]) == (mode == "public_counts")
    noisy = deepcopy(batch)
    noisy["event_counts"][:, [11, 12, 28]] = 999
    noisy["ev_meta"][:, 4:] = torch.tensor([1, 1, 1, 1, 56])
    torch.testing.assert_close(model(noisy), output, rtol=0, atol=0)


def test_summary_matches_incremental_reference():
    events = [event(k, t % 2, t) for t in range(1, 22) for k in (1, 4, 7, 9, 6, 13)]
    batch = auto.pack_history([auto.encode_events(events, VOCAB)], "cpu")
    meta = batch["ev_meta"]
    codes = (meta[0, :, 0] + 16 * meta[0, :, 1]).tolist()
    decay = torch.zeros(1, 32, dtype=torch.float64)
    turns = torch.zeros(1, 8, 32)
    for i, (e, code) in enumerate(zip(events, codes)):
        if e["EventType"] == 6:
            decay *= .5
        decay[0, code] += 1
        age = 21 - e["Turn"]
        if age < 8:
            turns[0, age, code] += 1
        actual = public_summary(meta, torch.tensor([i + 1]), "decay")
        torch.testing.assert_close(actual, decay.float().log1p(), rtol=0, atol=0)
    torch.testing.assert_close(public_summary(meta, batch["ev_lengths"], "turns"), turns.flatten(1).log1p())
    assert public_summary(meta, batch["ev_lengths"], "recent").tolist() == [codes[-32:]]

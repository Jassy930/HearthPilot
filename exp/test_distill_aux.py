from copy import deepcopy
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import distill_aux as aux
import distill_data
import eval_distill_aux as calibration
import export_native_policy as exporter
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
import train_autostone as auto
import train_distill as distill


DECKS = {"mine": ((3, 2, 0, 1),), "other": ((1, 2, 0, 1), (2, 1, 1, 2), (4, 1, 1, 3))}
COLUMNS = {i: i - 1 for i in VOCAB.values()}
PAIRS = {seed: ("other", "mine") for seed in (1, 2, 3, 4, 10)}


def example():
    g = game()
    step = g["Steps"][0]
    for cursor, cards in ((1, "a"), (3, "ac")):
        state = dict(step["State"], OppPlayed=[dict(Id=c, Count=1) for c in cards])
        g["Steps"].append(dict(step, State=state, EventCursor=cursor))
    g["Steps"].pop(0)
    return g


def damage_game():
    g = game()
    step = g["Steps"][0]
    event = g["EventsSeat1"][0]
    g.update(Steps=[], EotSamples=[], Turn0Samples=[], EventsSeat1=[], EventsSeat2=[], Turns=7)
    hp = {1: 30, 2: 30}
    for seat in (1, 2):
        g["Turn0Samples"].append(dict(Seat=seat, State=dict(step["State"], Turn=0)))
    for t, (seat, loss) in enumerate(((1, 1), (1, 0), (2, 5), (2, -2), (1, 10), (2, 10), (1, 9)), 1):
        cursor = len(g["EventsSeat1"])
        g["Steps"].append(dict(step, Seat=seat, Turn=t, EventCursor=cursor, State=dict(step["State"], Turn=t),
                               OwnHp=hp[seat], OppHp=hp[3 - seat]))
        for side in (1, 2):
            stream = g[f"EventsSeat{side}"]
            stream.append(dict(event, EventType=6, Turn=t, IsOwn=seat == side))
            if t == 3:
                stream.append(dict(event, EventType=13, Turn=t, IsOwn=seat != side))
        if t != 7:
            hp[3 - seat] -= loss
            g["EotSamples"].append(dict(Seat=seat, Turn=t + 1, EventCursor=len(g["EventsSeat1"]),
                                        State=dict(step["State"], Turn=t + 1), OwnHp=hp[seat], OppHp=hp[3 - seat]))
    return g


def clear_game():
    g = damage_game()
    # 第 5 回合结束后发生爆牌，两座游标同时推进。
    for seat in (1, 2):
        history = g[f"EventsSeat{seat}"]
        history.insert(6, dict(history[5], EventType=13))
    for sample in g["Steps"] + g["EotSamples"]:
        if sample["EventCursor"] >= 6:
            sample["EventCursor"] += 1
    for sample, zone, count in ((g["EotSamples"][3], 4, 2), (g["Steps"][5], 5, 1),
                                (g["EotSamples"][4], 4, 3), (g["Steps"][6], 4, 1)):
        state = sample["State"]
        state["Tokens"] = state["Tokens"] + [dict(state["Tokens"][0], Zone=zone, Slot=i) for i in range(count)]
    return g


def record_for(task):
    return {"damage": damage_game, "board-clear": clear_game}.get(task, example)()


def options(task):
    return SimpleNamespace(training_aux=task, columns=COLUMNS, pairs=PAIRS, decks=DECKS,
                           in_turn_vf_weight=.25, turn0_weight=1.5, device="cpu", bf16=False,
                           gumbel_cvisit=10., gumbel_cscale=.5, q_norm="none", q_norm_eps=.01)


def pack(g, model, args):
    return auto.trajectory_batch([g], VOCAB, "cpu", args, config=model.config)


@pytest.mark.parametrize("task", ["opponent-public", "opponent-privileged"])
def test_labels_only_use_the_designated_source_and_seat(task):
    g = example()
    args = options(task)
    model = tiny(5, 42, True, aux_task=task).eval()
    inputs, targets = pack(g, model, args)
    normal, base = pack(g, model, options(None))
    torch.testing.assert_close(inputs, normal, rtol=0, atol=0)
    assert targets.keys() - base.keys() == {"aux_labels", "aux_rows"}
    assert not any("aux" in key or "priv" in key for key in inputs[0])
    public = task == "opponent-public"
    assert targets["aux_rows"] == (2 if public else 3)
    assert targets["aux_labels"].tolist() == (
        [[-1, 0, 1, 0], [-1] * 4, [1, 0, 1, 0]] if public else
        [[-1, 1, 0, 0], [-1, 1, -1, 0], [1, 1, 0, 0]])
    changed = deepcopy(g)
    changed["Steps"][0].update(OppHandIds=["b"], OppDeckCounts=[dict(Id="s", Count=8)])
    changed["EventsSeat1"][1]["SourceCardId"] = "s"
    changed["Steps"][1]["State"]["OppPlayed"][-1]["Id"] = "b"
    changed["Winner"] = 2
    new_inputs, modified = pack(changed, model, args)
    assert torch.equal(targets["aux_labels"][0], modified["aux_labels"][0]) == (not public)
    a, b = (model.forward_game_trajectory(*x) for x in (inputs, new_inputs))
    for k in a:
        torch.testing.assert_close(a[k][[0, 2]], b[k][[0, 2]], rtol=0, atol=0)
    args.decks = dict(DECKS, other=((4, 2, 0, 1),))
    renamed, modified = pack(g, model, args)
    torch.testing.assert_close(inputs, renamed, rtol=0, atol=0)
    assert torch.equal(targets["aux_labels"], modified["aux_labels"]) == public
    if public:
        del args.pairs
        args.decks = {"mine": DECKS["mine"]}
        torch.testing.assert_close(targets, pack(g, model, args)[1])
    else:
        g["EventsSeat2"] = g["EventsSeat1"]
        g["Steps"].append(dict(g["Steps"][0], Seat=2))
        assert pack(g, model, args)[1]["aux_labels"][2].tolist() == [-1, 0, 1, 0]
        with pytest.raises(ValueError, match="recorded pair"):
            pack(dict(g, Seed=99), model, args)


@pytest.mark.parametrize("task", ["opponent-public", "resources", "damage", "board-clear"])
def test_no_later_observation_skips_the_head_and_weight_decay(task):
    student = tiny(5, 42, True, aux_task=task)
    teacher = tiny(5, 1)
    args = options(task)
    before = deepcopy(student.aux_head.state_dict())
    optimizer = auto.online_optimizer(student, 3e-4)
    inputs, targets = pack(dict(game(), Turn0Samples=[]), student, args)
    assert targets["aux_rows"] == 0 and (targets["aux_labels"] == -1).all()
    distill.update(student, teacher, optimizer, inputs, targets, args)
    torch.testing.assert_close(student.aux_head.state_dict(), before, rtol=0, atol=0)
    assert all(p.grad is None for p in student.aux_head.parameters())
    g = record_for(task)
    distill.update(student, teacher, optimizer, *pack(g, student, args), args)
    assert all(p.grad.abs().sum() > 0 for p in student.aux_head.parameters())


@pytest.mark.parametrize("task", aux.TASKS)
def test_prefetch_pack_keeps_label_order_and_out_of_model_inputs(task):
    model = tiny(5, 42, True, aux_task=task, public_history="turns")
    args = options(task)
    group = [record_for(task), dict(game(), Seed=2, Turn0Samples=[])]
    expected = auto.trajectory_batch(group, VOCAB, "cpu", args, config=model.config)
    with patch.object(auto, "load_indexed_games", return_value=group):
        _, (inputs, targets) = distill_data._pack_cpu([], args=args, vocab=VOCAB, config=model.config)
    inputs[0]["event_counts"] = inputs[0]["event_counts"].log1p()
    torch.testing.assert_close((inputs, targets), expected, atol=0, rtol=0)
    assert targets["aux_labels"].dtype == torch.int8


def test_missing_full_epoch_and_invalid_weight_fail_explicitly(tmp_path, monkeypatch):
    monkeypatch.setattr(aux, "card_columns", lambda _: COLUMNS)
    monkeypatch.setattr("multideck.load_decks", lambda *_: DECKS)
    monkeypatch.setattr(distill, "random_model", tiny)
    auto.save_checkpoint(tmp_path / "teacher.pt", tiny(5, 1), VOCAB)
    path = tmp_path / "rollout-0.jsonl"
    path.write_text("".join(json.dumps(dict(game(), Seed=i, Turn0Samples=[])) + "\n" for i in (1, 10)))
    argv = ["train_distill.py", "--student", "multideck", "--collector", str(tmp_path / "teacher.pt"),
            "--offline-dirs", str(tmp_path), "--aux-task", "opponent-public", "--out", str(tmp_path / "run")]
    with patch.object(sys, "argv", argv + ["--aux-weight", "0"]), pytest.raises(ValueError, match="positive"):
        distill.main()
    with patch.object(sys, "argv", argv), pytest.raises(ValueError, match="No labeled rows"):
        distill.main()
    assert not (tmp_path / "run/final.pt").exists()


def test_calibration_ignores_missing_and_accumulates_without_batch_bias():
    scores = calibration.Calibration("cpu")
    scores.add(torch.logit(torch.tensor([.9])), torch.tensor([-1]))
    assert scores.metrics()["brier"] is None
    scores.add(torch.logit(torch.tensor([.25, .75])), torch.tensor([0, 1]))
    scores.add(torch.logit(torch.tensor([.25])), torch.tensor([1]))
    result = scores.metrics()
    assert result["count"] == 3 and result["positives"] == 2
    assert result["brier"] == pytest.approx((.25 ** 2 * 2 + .75 ** 2) / 3)
    assert result["ece10"] == pytest.approx(.25)


def test_damage_uses_actual_opposing_turns_and_masks_incomplete_windows():
    model = tiny(5, 42, True, aux_task="damage", public_history="public_counts")
    args = options("damage")
    g = damage_game()
    y = pack(g, model, args)[1]["aux_labels"]
    first = [1, 1, 0, 0, 0, 0, 1, 1, 1]
    assert y[0].tolist() == y[1].tolist() == y[8].tolist() == y[13].tolist() == first
    assert y[14].tolist() == [1, 0, 0, 0, 0, 0, 1, 1, 1]
    assert y[2].tolist() == [1, 1, 1] + [-1] * 6
    assert y[4].tolist() == y[11].tolist() == [1, 1, 1] + [-1] * 6
    assert (y[5:7] == -1).all() and (y[12] == -1).all()
    for change in ("no_hp", "no_end", "wrong_seat", "wrong_cursor", "truncated"):
        changed = deepcopy(g)
        end = changed["EotSamples"][2]
        if change == "no_hp":
            del end["OppHp"]
        elif change == "no_end":
            changed["EotSamples"].pop(2)
        elif change == "wrong_seat":
            end["Seat"] = 1
        elif change == "wrong_cursor":
            end["EventCursor"] -= 1
        else:
            changed["Steps"].pop(3)
        target = pack(changed, model, args)[1]["aux_labels"][0].tolist()
        assert target == ([-1] * 9 if change == "truncated" else [-1] * 3 + first[3:])


def test_damage_is_training_only_and_probabilities_are_ordered():
    g = damage_game()
    model = tiny(5, 42, True, action_head="flat", public_history="public_counts", aux_task="damage").eval()
    args = options("damage")
    inputs, targets = pack(g, model, args)
    torch.testing.assert_close(inputs, pack(g, model, options(None))[0], rtol=0, atol=0)
    g.update(Winner=0)
    for step in g["Steps"]:
        step.update(OppHandIds=["c"], OppDeckCounts=[{"Id": "a", "Count": 5}])
    for side in (1, 2):
        for event in g[f"EventsSeat{side}"]:
            event.update(Delta6=[-5] * 6, SourceCardId="s", TargetCardId="b")
    assert torch.equal(targets["aux_labels"], pack(g, model, args)[1]["aux_labels"])
    g["EotSamples"][2]["OppHp"] = 30
    changed, later = pack(g, model, args)
    assert not torch.equal(targets["aux_labels"][0], later["aux_labels"][0])
    torch.testing.assert_close(model.forward_game_trajectory(*inputs), model.forward_game_trajectory(*changed),
                               rtol=0, atol=0)
    output = model(inputs[0], return_rep=True)
    logits = aux.logits(model, output, args)
    logits.retain_grad()
    p = logits.sigmoid().reshape(-1, 3, 3)
    assert (p[:, :, :-1] >= p[:, :, 1:]).all()
    aux.loss(logits, targets["aux_labels"], "damage").backward()
    assert torch.equal(logits.grad != 0, targets["aux_labels"] >= 0)
    assert all(torch.isfinite(t.grad).all() for t in model.aux_head.parameters())


def test_clear_requires_own_views_and_exactly_one_observed_opponent_turn():
    g = clear_game()
    args = options("board-clear")
    model = tiny(5, 42, True, aux_task="board-clear", public_history="public_counts").eval()
    inputs, targets = pack(g, model, args)
    y = targets["aux_labels"]
    assert y[:, 0].tolist() == [-1] * 10 + [1, 0] + [-1] * 3
    torch.testing.assert_close(inputs, pack(g, model, options(None))[0], rtol=0, atol=0)
    logits = aux.logits(model, model(inputs[0], return_rep=True), args)
    logits.retain_grad()
    aux.loss(logits, y, "board-clear").backward()
    assert torch.equal(logits.grad != 0, y >= 0)

    for sample in g["Steps"]:
        sample.update(OppHandIds=["x"], OppDeckCounts=[])
    g["Steps"][4]["State"] = dict(g["Steps"][4]["State"], Tokens=g["Steps"][6]["State"]["Tokens"])
    for event in g["EventsSeat2"]:
        event.update(SourceCardId="b", TargetCardId="c", Delta6=[5] * 6)
    assert torch.equal(y, pack(g, model, args)[1]["aux_labels"])
    g["Steps"][5]["State"]["Tokens"][-1]["Zone"] = 4
    changed, later = pack(g, model, args)
    assert later["aux_labels"][10, 0] == 0
    a, b = (model.forward_game_trajectory(*p) for p in (inputs, changed))
    for key in a:
        torch.testing.assert_close(a[key][10], b[key][10], rtol=0, atol=0)
    for field in ("small", "truncated", "no_end", "extra_turn", "wrong_cursor"):
        altered = deepcopy(g)
        if field == "small":
            altered["EotSamples"][3]["State"]["Tokens"].pop()
        elif field == "truncated":
            altered["Steps"] = altered["Steps"][:5]
        elif field == "no_end":
            altered["EventsSeat2"][5]["EventType"] = 1
        elif field == "extra_turn":
            altered["Steps"][5]["Seat"] = 1
        else:
            altered["EotSamples"][3]["EventCursor"] -= 1
        assert (pack(altered, model, args)[1]["aux_labels"][-5] == -1).all()


def test_horizon_turns_and_censored_results_never_affect_decisions():
    model = tiny(5, 42, True, aux_task="horizon").eval()
    g = game()
    step = g["Steps"][0]
    g["EventsSeat2"] = g["EventsSeat1"]
    g["Steps"] = [dict(step, Turn=t, Seat=s, State=dict(step["State"], Turn=t))
                  for t, s in ((1, 1), (2, 2), (3, 1), (3, 2))]
    g["EotSamples"] = [dict(Seat=1, EventCursor=2, State=dict(step["State"], Turn=2))]
    g["Turn0Samples"] = [dict(Seat=1, State=dict(step["State"], Turn=0))]
    args = options("horizon")
    inputs, targets = pack(g, model, args)
    assert targets["aux_labels"].tolist() == [
        [0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0], [1] * 6, [0] * 6, [0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]]
    changed, censored = pack(dict(g, Winner=0), model, args)
    assert censored["aux_labels"].tolist()[:3] == [
        [0, 0, -1, 1, 1, -1], [0, -1, -1, 1, -1, -1], [-1] * 6]
    assert censored["aux_rows"] == 4
    torch.testing.assert_close(inputs, changed, rtol=0, atol=0)
    later, extended = pack(dict(g, Winner=2, Turns=8), model, args)
    assert extended["aux_labels"].tolist() == [[0, 0, 0, 1, 1, 1]] * 6
    torch.testing.assert_close(model.forward_game_trajectory(*inputs), model.forward_game_trajectory(*later),
                               rtol=0, atol=0)
    with pytest.raises(ValueError, match="later than"):
        pack(dict(g, Turns=2), model, args)


def test_horizon_odds_are_consistent_and_gradients_ignore_censored_windows():
    scores = torch.tensor([[0.] * 7, [1e3, -2., 0., -4., 10., -1e3, 3.]], requires_grad=True)
    logits = aux.horizon_logits(scores)
    assert torch.isfinite(logits).all()
    p = logits.sigmoid()
    torch.testing.assert_close(p[0], torch.tensor([1, 2, 3, 6, 5, 4]) / 7)
    assert (p[:, :2] <= p[:, 1:3]).all() and (p[:, 3:5] >= p[:, 4:]).all()
    assert (p[:, :3] <= p[:, 3:]).all()
    labels = torch.tensor([[0, -1, -1, 1, -1, -1], [-1] * 6])
    loss = aux.loss(logits, labels, "horizon")
    torch.testing.assert_close(loss, -torch.tensor(6 / 7).log())
    loss.backward()
    assert scores.grad[0].abs().sum() > 0 and not scores.grad[1].any()


def test_next_playable_resource_is_per_seat_source_and_attached_owner():
    args = options("resources")
    args.decks = dict(DECKS, mine=((1, 2, 0, 1), (2, 1, 1, 2), (3, 1, 2, 3), (4, 1, 1, 3)))
    model = tiny(5, 42, True, aux_task="resources", public_history="public_counts").eval()
    g = game()
    step = g["Steps"][0]
    g["EventsSeat1"] *= 2
    g["EventsSeat2"] = g["EventsSeat1"]
    g["EotSamples"] = [dict(Seat=1, EventCursor=3, State=dict(step["State"], Turn=2))]
    play, end = step["Actions"]
    token = dict(step["State"]["Tokens"][0], CompIds=["c", "s"], CompRoles=[2, 1])
    future = dict(step, Turn=3, EventCursor=5, State=dict(step["State"], Turn=3, Tokens=[token]))
    end_only = dict(Actions=[end], ChosenIdx=0, SearchQ=None, SearchVisits=None)
    g["Steps"] += [dict(step, Seat=2, Turn=2, State=dict(step["State"], Turn=2)),
                   dict(future, EventCursor=4, Actions=[dict(play, ActionType=4)] * 2),
                   future, dict(future, EventCursor=6, **end_only)]
    inputs, labels = pack(g, model, args)
    assert labels["aux_labels"].tolist() == [
        [0, 1, 1, 0], *([[-1] * 4] * 4), [0, 1, 1, 0], [0, 1, 0, 0]]
    changed = deepcopy(g)
    changed["Steps"][3].update(ChosenIdx=2, OppHandIds=["b"], OppDeckCounts=[],
                               Actions=[end, dict(play, TargetTokenIdx=1), play],
                               SearchQ=None, SearchVisits=None)
    torch.testing.assert_close(labels["aux_labels"], pack(changed, model, args)[1]["aux_labels"])
    changed["Steps"][3]["State"]["Tokens"][0].update(CardId="a", CompRoles=[4, 4])
    modified, truth = pack(changed, model, args)
    assert truth["aux_labels"][0].tolist() == [1, 0, 0, 0]
    a, b = (model.forward_game_trajectory(*x) for x in (inputs, modified))
    for k in a:
        torch.testing.assert_close(a[k][0], b[k][0, :2] if k == "policy_logits" else b[k][0], atol=0, rtol=0)
    # 同座位额外回合。首个常规决策如果没有更晚的观测，不借用随后其他决策。
    g["EotSamples"][0]["State"]["Turn"] = 3
    assert pack(g, model, args)[1]["aux_labels"][-2].tolist() == [0, 1, 1, 0]
    g["EotSamples"][0]["EventCursor"] = 5
    assert pack(g, model, args)[1]["aux_labels"][-2].tolist() == [-1] * 4
    for action in (dict(play, SourceTokenIdx=0), dict(play, SourceTokenIdx=2), dict(play, SourceCardId="a")):
        future["Actions"] = [action, end]
        assert pack(g, model, args)[1]["aux_labels"][0].tolist() == [-1] * 4
    future.update(end_only)
    assert pack(g, model, args)[1]["aux_labels"][0].tolist() == [0] * 4


def test_resource_batch_uses_own_deck_width_and_ignores_padding():
    args = options("resources")
    model = tiny(5, 42, True, aux_task="resources").eval()
    a, b = game(), dict(game(), Seat=1)
    inputs, targets = auto.trajectory_batch([a, b], VOCAB, "cpu", args, config=model.config)
    y = targets["aux_labels"]
    assert y.tolist() == [[-1] * 3, [0, -1, -1], [-1] * 3, [0, 1, 0]]
    output = model(inputs[0], return_rep=True)
    logits = aux.logits(model, output, args)
    logits.retain_grad()
    assert logits.shape == y.shape
    aux.loss(logits, y, "resources").backward()
    assert torch.equal(logits.grad != 0, y >= 0)
    reordered = options("resources")
    reordered.decks = dict(DECKS, other=DECKS["other"][::-1])
    inputs, t = pack(b, model, reordered)
    scores = aux.logits(model, model(inputs[0], return_rep=True), reordered)
    torch.testing.assert_close(logits[2:].flip(1), scores)
    torch.testing.assert_close(y[2:].flip(1), t["aux_labels"])


@pytest.mark.parametrize("task", aux.TASKS)
def test_training_identity_and_isolated_inference(tmp_path, monkeypatch, capsys, task):
    monkeypatch.setattr(aux, "card_columns", lambda _: COLUMNS)
    monkeypatch.setattr(aux, "read_plans", lambda *_: PAIRS)
    monkeypatch.setattr("multideck.load_decks", lambda *_: DECKS)
    monkeypatch.setattr(calibration, "load_decks", lambda *_: DECKS)
    monkeypatch.setattr(exporter, "load_decks", lambda *_: DECKS)
    monkeypatch.setattr(distill, "random_model", tiny)
    teacher = tmp_path / "collector.pt"
    auto.save_checkpoint(teacher, tiny(5, 1), VOCAB)
    shard = tmp_path / "rollout-0.jsonl"
    record = record_for(task)
    states = sum(len(record.get(k, ())) for k in ("Steps", "EotSamples", "Turn0Samples"))
    shard.write_text("".join(json.dumps(dict(record, Seed=i)) + "\n" for i in PAIRS))
    held = tmp_path / "held.json"
    held.write_text("[3,4]")
    baseline = tiny(5, 42, True)
    rng = torch.get_rng_state()
    random = tiny(5, 42, True, aux_task=task)
    assert torch.equal(rng, torch.get_rng_state())
    for name, value in baseline.state_dict().items():
        assert torch.equal(value, random.state_dict()[name]), name

    def run(*more):
        argv = ["train_distill.py", "--collector", str(teacher), "--offline-dirs", str(tmp_path),
                "--batch-games", "1", "--holdout-seeds", str(held), *more]
        with patch.object(sys, "argv", argv):
            distill.main()

    def fit(folder, *more):
        run("--student", "multideck", "--out", str(tmp_path / folder), *more)
        return tmp_path / folder / "final.pt"

    options = ["--aux-task", task, "--aux-weight", ".2", "--token-init", "both", "--public-history", "public_counts"]
    fit("part", *options, "--max-updates", "1")
    with pytest.raises(ValueError, match="Resume requires"):
        fit("part", *options, "--aux-weight", ".3", "--resume")
    final = fit("part", *options, "--resume")
    full = fit("full", *options)
    model, _ = auto.load_checkpoint(final, "cpu")
    trained, _ = auto.load_checkpoint(full, "cpu")
    torch.testing.assert_close(model.state_dict(), trained.state_dict(), rtol=0, atol=0)
    assert not torch.equal(model.aux_head[-1].weight, random.aux_head[-1].weight)
    metrics = json.loads((final.parent / "metrics.jsonl").read_text().splitlines()[-1])
    assert 0 < metrics["aux_rows"] <= metrics["aux_states"] == 2 * states
    assert metrics["privileged_supervision"] == (task == "opponent-privileged")
    with pytest.raises(ValueError, match="aux_weight"):
        run("--evaluate", str(final), "--aux-task", task, "--aux-weight", ".1")
    with (patch.object(aux, "labels", side_effect=AssertionError("unexpected labels")),
          patch.object(aux, "logits", side_effect=AssertionError("unexpected head")),
          patch.object(aux, "read_plans", side_effect=AssertionError("unexpected schedule"))):
        run("--evaluate", str(final), "--aux-task", task)
        with pytest.raises(ValueError, match="auxiliary task"):
            exporter.export(final, shard, tmp_path, device="cpu", expect_aux_task="none")
        example_batch = example()
        example_batch["Steps"] *= 4
        trace_shard = tmp_path / "trace.jsonl"
        trace_shard.write_text(json.dumps(example_batch))
        serve = exporter._serving_model

        def check_stripped(net, device):
            assert not hasattr(net, "aux_head")
            return serve(net, device)

        with patch.object(exporter, "_serving_model", check_stripped):
            exporter.export(final, trace_shard, tmp_path, device="cpu", expect_aux_task=task)
        metadata = {"vocab.json": ""}
        traced = torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=metadata)
        assert model.config.variants().items() <= json.loads(metadata["vocab.json"]).items()
        assert "aux_head" not in str(traced.inlined_graph)
        assert "aux_labels" not in torch.load(tmp_path / "batch-8.pt", weights_only=True)
    capsys.readouterr()
    argv = ["eval_distill_aux.py", "--checkpoint", str(final), "--offline-dirs", str(tmp_path),
            "--holdout-seeds", str(held)]
    with patch.object(sys, "argv", argv):
        calibration.main()
    report = json.loads(capsys.readouterr().out)
    assert report["games"] == 1 and report["states"] == states and report["labeled"] == metrics["aux_rows"] // 2
    if task == "horizon":
        assert report["win_3"]["positives"] == report["survival_1"]["count"] == 3
        assert report["win_1"]["positives"] == 0
    elif task == "damage":
        assert report["damage_1_ge_1"]["count"] == report["labeled"]
        assert 0 < report["damage_3_ge_10"]["positives"] < report["labeled"]
    elif task == "board-clear":
        assert report["empty_from_2"]["count"] == report["labeled"] == 2
        assert report["empty_from_2"]["positives"] == 1
    else:
        assert report["top_card"]["count"] == report["labeled"]
        if task == "resources":
            assert report["main"]["count"] == report["all_cards"]["count"] == 1
            assert report["companion"]["brier"] is report["sideboard"]["nll"] is None
    with patch.object(sys, "argv", argv + ["--split", "holdout"]):
        calibration.main()
        held.write_text("[1,2]")
        with pytest.raises(ValueError, match="holdout seeds"):
            calibration.main()
        held.write_text("[3,4]")
    assert json.loads(capsys.readouterr().out)["games"] == 2
    auto.save_checkpoint(teacher, model, VOCAB)
    updated, _ = auto.load_checkpoint(fit("self", "--from-collector"), "cpu")
    assert updated.config == model.config
    assert not torch.equal(updated.aux_head[-1].weight, model.aux_head[-1].weight)

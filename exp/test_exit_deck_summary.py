"""缩宽 A′ 的牌表汇总分支与原始离线 ExIt 配对。"""

from copy import copy
from dataclasses import replace
import json
import sys

import pytest
import torch

from check_multideck_policy import check, value_is_eot
from distill_probe import parameter_counts
from export_native_policy import export
from multideck import public_kind
from test_distill_resume import tiny
from test_duel_external import deck
from test_train_distill import VOCAB
from test_train_hand_age import sample
from test_v4 import inputs_for
import train_autostone as auto
from transfer_v4 import public_student


def game():
    g = sample(.75)
    step = g["Steps"][0]
    step.update(Actions=[*step["Actions"], step["Actions"][0]], SearchQ=[0., 1., 0.], SearchVisits=[1, 2, 0])
    events = g["EventsSeat1"]
    events.append(dict(events[-1], EventType=13))
    g["EotSamples"][0]["EventCursor"] = len(events)
    return g


@pytest.mark.parametrize("bf16", [False, True])
def test_summary_keeps_original_policy_value_and_learns_both_inputs(bf16):
    old = tiny(5, 41, mask_hand_age=True).eval()
    old.unknown_card_id_start = 4
    model = public_student(old, True, action_head="v3", public_history="public_counts", deck_summary=True).eval()
    g = game()
    events = g["EventsSeat1"]
    assert value_is_eot(events, 256) and value_is_eot([e for e in events if public_kind(e["EventType"])], 256)
    inputs = inputs_for(g, model.config)
    batch = inputs[0]
    assert batch["act_mask"][0].all() and not batch["act_mask"][1, -1]
    assert batch["event_counts"][0].nonzero().flatten().tolist() == [1]
    with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
        expected = old.forward_game_trajectory(*inputs_for(g, old.config))
        actual = model.forward_game_trajectory(*inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    c = model.config
    with pytest.raises(ValueError, match="Deck summary"):
        replace(c, action_head="flat")
    with pytest.raises(ValueError, match="widths"):
        replace(c, policy_hidden=11)
    active = parameter_counts(model, batch)["active"] - parameter_counts(old, batch)["active"]
    assert active == (c.emb_dim + 32) * c.d_model + 6 * c.emb_dim
    pg = -actual["policy_logits"][0].log_softmax(0)[0]
    vf = actual["value_logit"].sum()
    for loss in (pg, vf):
        grads = torch.autograd.grad(loss, (model.hist_proj.weight, model.event_counts.weight), retain_graph=loss is pg)
        assert all(w.isfinite().all() and w.count_nonzero() for w in grads)
    opt = auto.online_optimizer(model, 3e-5)
    for _ in range(8):
        with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
            output = model(batch)
        loss = output["value_logit"].sum() - output["policy_logits"][0].log_softmax(0)[0]
        auto.optimize(model, opt, loss)
    assert model.state_blocks[0].cross.out.weight.grad is None and model.history_blocks[0].attn.out.weight.grad is None
    cards = batch["start_cards"]
    memory, mask = model.encode_starting_decks(cards)
    assert memory.shape == (1, 1, c.d_model) and mask.tolist() == [[True]]
    padded = torch.cat((cards.flip(1), cards.new_tensor([[[4, 2, 1, 3], [0, 0, 0, 0]]])), 1)
    torch.testing.assert_close(model.encode_starting_decks(padded), (memory, mask))
    pairs = cards.new_tensor([[[2, 1, 1, 2], [3, 1, 1, 3]], [[2, 1, 1, 3], [3, 1, 1, 2]]])
    paired, _ = model.encode_starting_decks(pairs)
    assert not torch.equal(paired[0], paired[1])
    full = model(batch)
    torch.testing.assert_close(full, model(dict(batch, start_memory=memory, start_mask=mask)), rtol=0, atol=0)
    assert full["policy_logits"][0, 0] == full["policy_logits"][0, 2]
    assert full["policy_logits"][1, 2].isneginf()
    g["Steps"][0]["OppHandIds"] = ["b"]
    g["EventsSeat1"][1]["EventType"] = 12
    g["EventsSeat1"].append(dict(events[0], EventType=2))
    torch.testing.assert_close(model(inputs_for(g, c)[0]), full, rtol=0, atol=0)
    swapped = cards.clone()
    swapped[0, 0, 0] = 3
    trunk = copy(model)
    trunk.config = replace(c, use_deck_context=False, deck_summary=False, public_history="counts")
    empty = dict(batch, start_cards=torch.zeros_like(cards), event_counts=torch.zeros_like(batch["event_counts"]))
    torch.testing.assert_close(model(empty), trunk(batch), rtol=0, atol=0)
    for change in (dict(start_cards=swapped), dict(event_counts=torch.zeros_like(batch["event_counts"]))):
        other = model(dict(batch, **change))
        assert full["value_logit"][0] != other["value_logit"][0]
        assert not torch.equal(full["policy_logits"][0].double().softmax(0),
                               other["policy_logits"][0].double().softmax(0))


def test_summary_exit_resume_and_prepared_export(tmp_path, monkeypatch):
    monkeypatch.setattr("multideck.decode_deck", deck)
    old = auto.AutoStoneNet(5, replace(tiny(5, 41).config, use_omniscient_critic=True, use_delta_head=True))
    old.dense_mean.fill_(.3)
    old.sem_emb[1:].normal_()
    prior = tmp_path / "collector.pt"
    auto.save_checkpoint(prior, old, VOCAB)
    plan = dict(Decks=[dict(Label="mine", Code="abb"), dict(Label="other", Code="c")])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    shard = tmp_path / "rollout-0.jsonl"
    shard.write_text("".join(json.dumps(dict(game(), Seed=i)) + "\n" for i in (1, 2, 3, 10)))

    def fit(name, *flags):
        out = tmp_path / name
        argv = ["auto", "exit", "--init", str(prior), "--device", "cpu", "--bf16", "--lr", "3e-6",
                "--offline-dirs", str(tmp_path), "--no-omniscient-critic", "--mask-hand-age", "--seed", "42",
                "--update-epochs", "1", "--batch-games", "2", "--save-every", "1", "--skip-epoch-copies"]
        monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out), *flags])
        auto.main()
        return torch.load(out / "resume.pt", weights_only=True)

    flag = "--deck-summary-lr-scale"
    with pytest.raises(SystemExit):
        fit("bad", flag, "10", "--flat-lr-scale", "10")
    base = fit("base")
    assert "deck_summary" not in base["config"]
    full = fit("full", flag, "10")
    assert base["ids"] == full["ids"] and torch.equal(base["rng"], full["rng"])
    assert full["pre"] == base["pre"] and full["updates"][0] == base["updates"][0]
    assert [row["policy_steps"] for row in full["updates"]] == [2, 1]
    groups = full["optimizer"]["param_groups"]
    assert [g["lr"] for g in groups] == pytest.approx([3e-6, 3e-6, 3e-5])
    fit("split", flag, "10", "--max-updates", "1")
    with pytest.raises(ValueError, match="Resume"):
        fit("split", flag, "1", "--resume")
    part = fit("split", flag, "10", "--resume")
    for key in ("state_dict", "optimizer", "updates", "rng"):
        torch.testing.assert_close(full[key], part[key], rtol=0, atol=0)
    final = tmp_path / "split/final.pt"
    student, _ = auto.load_checkpoint(final, "cpu")
    assert student.config.deck_summary and student.hist_proj.weight.count_nonzero()
    assert student.event_counts.weight.count_nonzero() and torch.equal(student.dense_mean, old.dense_mean)
    with pytest.raises(ValueError, match="deck_summary"):
        export(final, shard, tmp_path, device="cpu", expect_deck_summary=False)
    export(final, shard, tmp_path, device="cpu", expect_student="multideck", expect_deck_summary=True,
           expect_action_head="v3", expect_public_history="public_counts", prepared=True)
    policy = tmp_path / "policy.pt"
    extra = {"prepared": "", "vocab.json": ""}
    torch.jit.load(str(policy), _extra_files=extra)
    assert extra["prepared"] == b"flat_v1 public_counts"
    check(final, policy, shard, tmp_path / "check", "cpu", None)
    wrong = json.loads(extra["vocab.json"])
    assert wrong.pop("deck_summary")
    monkeypatch.setattr("check_multideck_policy.control_rpc", lambda *args, **kw: wrong)
    with pytest.raises(AssertionError, match="Server deck_summary"):
        check(final, policy, shard, tmp_path / "check", "cpu", 1)

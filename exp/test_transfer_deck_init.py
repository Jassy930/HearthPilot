from copy import deepcopy
import json
import sys

import pytest
import torch

from decision_probe_modules import initial_model
from distill_curve import curves, read_run
from export_native_policy import export
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import DECKS, inputs_for
import train_autostone as auto
import train_distill
from transfer_deck_init import initialize_deck_readout


def fresh():
    model = tiny(5, 42, True, action_head="flat", public_history="recent").eval()
    with torch.no_grad():
        for layer in (model.history_norm, model.event_counts, model.public_events.output[-1],
                      model.pol_interaction):
            layer.weight.zero_()
            if layer.bias is not None:
                layer.bias.zero_()
        for block in model.state_blocks:
            block.cross.kv.bias.zero_()
            block.cross.out.bias.zero_()
    return model


def train_one(model, opt, batch, bf16=False):
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        out = model(batch)
    loss = out["value_logit"].sum() - out["policy_logits"][0].log_softmax(0)[0]
    auto.optimize(model, opt, loss)


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("center", [False, True])
def test_readout_keeps_initial_outputs_and_exposes_first_step_gradients(bf16, center):
    base = fresh()
    model = deepcopy(base)
    rng = torch.get_rng_state()
    initialize_deck_readout(model, center_main_role=center)
    assert torch.equal(rng, torch.get_rng_state())
    batch = inputs_for(game(), model.config)[0]
    batch["start_cards"] = torch.tensor([[[1, 1, 0, 1], [0, 0, 0, 0]], [[2, 2, 0, 1], [3, 1, 2, 2]]])
    batch["start_rows"] = torch.tensor([0, 1])
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        memory, mask = model.encode_starting_decks(batch["start_cards"])
        assert not memory[:, 0].count_nonzero() and memory[:, 1:][mask[:, 1:]].count_nonzero()
        torch.testing.assert_close(base(batch), model(batch), rtol=0, atol=0)
        cached = dict(batch, start_memory=memory, start_mask=mask)
        torch.testing.assert_close(base(batch), model(cached), rtol=0, atol=0)
    for net in (base, model):
        opt = auto.online_optimizer(net, 3e-5)
        train_one(net, opt, batch, bf16)
        for layer in (net.history_blocks[0].attn.out, net.state_blocks[0].cross.out):
            assert bool(layer.weight.grad.count_nonzero()) == (net is model)
        if net is model:
            assert net.history_norm.weight.grad.count_nonzero()
            assert not net.deck_role.weight.grad.count_nonzero()
            assert not torch.equal(net(batch)["policy_logits"],
                                   net(dict(batch, start_rows=batch["start_rows"].flip(0)))["policy_logits"])
            train_one(net, opt, batch, bf16)
            for layer in (net.hist_proj, net.deck_count, net.deck_role, net.state_blocks[0].cross.kv):
                assert layer.weight.grad.isfinite().all() and layer.weight.grad.count_nonzero()


@pytest.mark.parametrize("objective", ["policy", "value"])
def test_only_main_role_is_centered_and_card_identity_reaches_first_update(objective):
    old, model = fresh(), fresh()
    initialize_deck_readout(old)
    initialize_deck_readout(model, center_main_role=True)
    changed = deepcopy(old.state_dict())
    assert not torch.equal(changed["deck_role.weight"][1], model.deck_role.weight[1])
    changed["deck_role.weight"][1] = model.deck_role.weight[1].detach()
    torch.testing.assert_close(model.state_dict(), changed, rtol=0, atol=0)
    offsets = model.deck_role.weight[1] + model.deck_count(torch.tensor([[1.], [2.]]))
    torch.testing.assert_close(offsets[0], -offsets[1])
    torch.testing.assert_close(offsets[1] - offsets[0], model.deck_count.weight[:, 0])

    # 保持局面、余量、数量及角色不变，只有第一张普通主牌身份不同。
    batch = inputs_for(game(), model.config)[0]
    grads = []
    for card in (1, 3):
        batch["start_cards"][0, 0, 0] = card
        out = model(batch)
        torch.testing.assert_close(out, old(batch), atol=0, rtol=0)
        params = (model.history_blocks[0].attn.out.weight, model.state_blocks[0].cross.out.weight)
        loss = -out["policy_logits"][0].log_softmax(0)[0] if objective == "policy" else out["value_logit"].sum()
        grads.append(torch.autograd.grad(loss, params))
    for left, right in zip(*grads, strict=True):
        assert torch.isfinite(left - right).all() and not torch.equal(left, right)


def test_centered_readquery_training_resume_and_cached_export(tmp_path, monkeypatch):
    initial, prior = tmp_path / "init.pt", tmp_path / "prior.pt"
    auto.save_checkpoint(initial, tiny(5, 41), VOCAB)
    auto.save_checkpoint(prior, tiny(5, 43), VOCAB)
    shard = tmp_path / "rollout-0.jsonl"
    g = game()
    g["Steps"] *= 4
    sample = tmp_path / "sample.jsonl"
    sample.write_text("".join(json.dumps(dict(g, Seed=s)) + "\n" for s in (1, 2)))
    shard.write_text(sample.read_text() + json.dumps(dict(g, Seed=10)) + "\n")
    monkeypatch.setattr("multideck.load_decks", lambda *_: DECKS)
    monkeypatch.setattr("export_native_policy.load_decks", lambda *_: DECKS)

    def fit(name, *flags):
        argv = ["train", "--student", "multideck", "--init-v3", str(initial), "--collector", str(prior),
                "--offline-dirs", str(tmp_path), "--out", str(tmp_path / name), "--public-history", "recent",
                "--action-head", "query", "--branch-lr-scale", "10", "--no-dropout", "--mask-hand-age",
                "--batch-games", "1", "--save-every", "1", *flags]
        monkeypatch.setattr(sys, "argv", argv)
        train_distill.main()

    read, center = "--deck-readout-init", "--center-main-role"
    with pytest.raises(SystemExit):
        fit("bad", center)
    fit("control", read)
    fit("full", read, center)
    fit("part", read, center, "--max-updates", "1")
    with pytest.raises(ValueError, match="Resume"):
        fit("part", read, "--resume")
    fit("part", read, center, "--resume")
    full, part = (torch.load(tmp_path / name / "resume.pt", weights_only=True) for name in ("full", "part"))
    for key in ("state_dict", "optimizer", "rng"):
        torch.testing.assert_close(full[key], part[key], rtol=0, atol=0)
    runs = {name: read_run(tmp_path / name, final_key="deck_readout_init") for name in ("control", "part")}
    assert curves(runs, only_change="center_main_role")["points"][-1]["step"] == 2
    assert all(row["center_main_role"] for row in part["history"])
    assert runs["control"][1][0]["val_policy_kl"] == part["history"][0]["val_policy_kl"]
    assert runs["control"][1][1]["train_policy_kl"] == part["history"][1]["train_policy_kl"]
    final = tmp_path / "part/final.pt"
    trained, ids = auto.load_checkpoint(final, "cpu")
    start = initial_model(initial, 42, trained, ids, center_main_role=True)
    offset = start.deck_role.weight[1] + start.deck_count(torch.tensor([1.5]))
    torch.testing.assert_close(offset, torch.zeros_like(offset))
    control, _ = auto.load_checkpoint(tmp_path / "control/final.pt", "cpu")
    assert not torch.equal(control.deck_role.weight[1], trained.deck_role.weight[1])
    export(final, sample, tmp_path, device="cpu", expect_student="multideck", expect_action_head="query",
           expect_public_history="recent", prepared=True)
    extra = {"preprocess": "", "prepared": ""}
    trace = torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=extra)
    assert extra["preprocess"].split()[1] == b"deck_v2" and extra["prepared"] == b"flat_v1 recent"
    batch = torch.load(tmp_path / "batch-8.pt", weights_only=True)
    expected = batch.pop("expected")
    with torch.jit.optimized_execution(False):
        assert torch.equal(trace(batch), expected) and torch.equal(trace.values(batch), expected[:, :1])
    wrong = torch.load(final, weights_only=True)
    del wrong["center_main_role"]
    torch.save(wrong, final)
    with pytest.raises(ValueError, match="center_main_role"):
        read_run(tmp_path / "part", final_key="deck_readout_init")


def test_readout_rejects_non_transfer_and_resumes_exactly(tmp_path):
    for model in (tiny(5, 1), tiny(5, 1, True)):
        with pytest.raises(ValueError, match="fresh"):
            initialize_deck_readout(model)
    model = fresh()
    initialize_deck_readout(model)
    with pytest.raises(ValueError, match="fresh"):
        initialize_deck_readout(model)
    batch = inputs_for(game(), model.config)[0]
    opt = auto.online_optimizer(model, 3e-5)
    train_one(model, opt, batch)
    path = tmp_path / "resume.pt"
    auto.save_checkpoint(path, model, VOCAB, optimizer=opt.state_dict(), deck_readout_init=True)
    resumed, vocab = auto.load_checkpoint(path, "cpu")
    resumed.eval()
    saved = torch.load(path, weights_only=True)
    assert saved["deck_readout_init"] and vocab == VOCAB and resumed.config == model.config
    other = auto.online_optimizer(resumed, 3e-5)
    other.load_state_dict(saved["optimizer"])
    torch.testing.assert_close(model(batch), resumed(batch), rtol=0, atol=0)
    train_one(model, opt, batch)
    train_one(resumed, other, batch)
    torch.testing.assert_close(model.state_dict(), resumed.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict(), other.state_dict(), rtol=0, atol=0)

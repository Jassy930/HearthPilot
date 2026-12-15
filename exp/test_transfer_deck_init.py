from copy import deepcopy

import pytest
import torch

from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import inputs_for
import train_autostone as auto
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
def test_readout_keeps_initial_outputs_and_exposes_first_step_gradients(bf16):
    base = fresh()
    model = deepcopy(base)
    rng = torch.get_rng_state()
    initialize_deck_readout(model)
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
            assert not torch.equal(net(batch)["policy_logits"],
                                   net(dict(batch, start_rows=batch["start_rows"].flip(0)))["policy_logits"])
            train_one(net, opt, batch, bf16)
            for layer in (net.hist_proj, net.deck_count, net.deck_role, net.state_blocks[0].cross.kv):
                assert layer.weight.grad.isfinite().all() and layer.weight.grad.count_nonzero()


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

"""主干规格、同初值、恢复及原生包身份。训练和导出仅使用缩宽夹具。"""

from functools import partial
import json
import sys

import pytest
import torch

from distill_curve import curves, read_run
from distill_probe import parameter_counts
from export_native_policy import export
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import DECKS, inputs_for
import train_autostone as auto
import train_distill as distill


@pytest.mark.parametrize("size,width,heads,layers,decks,total", [
    ("s", 256, 8, 3, 1, 8165898), ("m", 256, 8, 6, 2, 12115978), ("l", 384, 12, 8, 3, 29019786)])
def test_actual_shapes_without_allocating_weights(size, width, heads, layers, decks, total):
    with torch.device("meta"):
        model = distill.random_model(11085, 42, True, v4_size=size, action_head="flat", public_history="public_counts")
    assert model.config.v4_size == size
    assert len(model.state_blocks) == layers and len(model.history_blocks) == decks
    for block in [*model.state_blocks, *model.history_blocks]:
        assert block.attn.heads == heads
        assert block.ffn[0].weight.shape == (4 * width, width)
    assert model.sem_emb.is_meta and model.sem_emb.shape == (11085, 256)
    assert model.pol_interaction.weight.shape == (256, 3 * width)
    x = {k: t.to("meta") for k, t in inputs_for(game(), model.config)[0].items()}
    out = model.eval()(x)
    params = list(model.parameters())
    grads = torch.autograd.grad(out["policy_logits"].sum() + out["value_logit"].sum(), params, allow_unused=True)
    assert sum(p.numel() for p in params) == total
    assert sum(p.numel() for p, g in zip(params, grads, strict=True) if g is not None) == total - 161798


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(auto, "AutoConfig", partial(auto.AutoConfig, sem_dim=8, emb_dim=8,
                        d_model=16, n_heads=2, ffn_dim=32, state_layers=1, policy_hidden=16, value_hidden=16))
    for size, width, heads, layers in (("s", 16, 2, 1), ("m", 16, 2, 2), ("l", 24, 3, 3)):
        monkeypatch.setitem(auto.V4_SIZES, size, dict(d_model=width, n_heads=heads, ffn_dim=2 * width,
                                                    state_layers=layers, history_layers=layers))


def test_shared_initial_values_and_old_default(small):
    def start(size=None):
        return distill.random_model(5, 42, True, v4_size=size, action_head="flat", public_history="recent")

    old = start()
    rng = torch.get_rng_state()
    assert "v4_size" not in old.config.variants()
    torch.testing.assert_close(start("s").state_dict(), old.state_dict(), atol=0, rtol=0)
    for size in ("m", "l"):
        model = start(size)
        assert torch.equal(rng, torch.get_rng_state())
        state = model.state_dict()
        for key, value in old.state_dict().items():
            if state[key].shape == value.shape:
                assert torch.equal(state[key], value), key
        assert not torch.equal(state["state_blocks.0.attn.qkv.weight"], state["state_blocks.1.attn.qkv.weight"])
    with pytest.raises(ValueError, match="multideck"):
        distill.random_model(5, 42, False, v4_size="m")


@pytest.mark.parametrize("size", ["m", "l"])
def test_size_training_resume_cost_and_export(tmp_path, monkeypatch, small, size):
    teacher = tmp_path / "teacher.pt"
    auto.save_checkpoint(teacher, tiny(5, 43), VOCAB)
    shard = tmp_path / "rollout-0.jsonl"
    g = game()
    g["Steps"] *= 3
    shard.write_text("".join(json.dumps(dict(g, Seed=s)) + "\n" for s in (1, 2, 10)))
    monkeypatch.setattr("multideck.load_decks", lambda *_: DECKS)
    monkeypatch.setattr("export_native_policy.load_decks", lambda *_: DECKS)

    def run(*args, collector=teacher):
        argv = ["train_distill.py", "--collector", str(collector), "--offline-dirs", str(tmp_path),
                "--data-index", str(tmp_path / "data.pt"), "--mask-hand-age", "--batch-games", "1"]
        monkeypatch.setattr(sys, "argv", argv + list(map(str, args)))
        distill.main()

    def fit(folder, *options):
        run("--student", "multideck", "--out", tmp_path / folder, "--action-head", "flat",
            "--public-history", "public_counts", "--token-init", "both", *options)

    with pytest.raises(SystemExit):
        run("--student", "base", "--out", tmp_path / "bad", "--v4-size", size)
    fit("s", "--max-updates", 1)
    fit("s", "--resume", "--v4-size", "s")
    fit("part", "--v4-size", size, "--max-updates", 1)
    with pytest.raises(ValueError, match="Resume requires"):
        fit("part", "--resume")
    fit("part", "--v4-size", size, "--resume")
    fit("full", "--v4-size", size)
    model, _ = auto.load_checkpoint(tmp_path / "part/final.pt", "cpu")
    final = tmp_path / "full/final.pt"
    full, _ = auto.load_checkpoint(final, "cpu")
    torch.testing.assert_close(model.state_dict(), full.state_dict(), rtol=0, atol=0)
    assert model.config.v4_size == full.config.v4_size == size
    runs = {k: read_run(tmp_path / k, final_key="v4_size") for k in ("s", "part")}
    report = curves(runs, only_change="v4_size")
    assert report["models"]["part"]["v4_size"] == size and "v4_size" not in report["models"]["s"]
    assert all(row["v4_size"] == size and row["seconds"] > 0 for row in runs["part"][1])
    counted = parameter_counts(full.eval(), inputs_for(game(), full.config)[0])
    assert 0 < counted["active"] < counted["total"] == report["models"]["part"]["params"]
    unused = ("ev_", "actor_emb.", "tgt_side_emb.", "turn_step_emb.", "turn_emb.", "delta_head.")
    assert counted["active"] == sum(p.numel() for k, p in full.named_parameters() if not k.startswith(unused))
    with pytest.raises(ValueError, match="v4_size"):
        run("--evaluate", final, "--v4-size", "s")
    run("--evaluate", final, "--v4-size", size)
    with pytest.raises(ValueError, match="v4_size"):
        export(final, shard, tmp_path, device="cpu", expect_v4_size="s")
    export(final, shard, tmp_path, device="cpu", expect_v4_size=size, prepared=True)
    extra = {"vocab.json": ""}
    torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=extra)
    assert json.loads(extra["vocab.json"])["v4_size"] == size
    recorded = tmp_path / "collector.pt"
    recorded.hardlink_to(final)
    with pytest.raises(ValueError, match="v4_size"):
        run("--from-collector", "--student", "multideck", "--out", tmp_path / "bad",
            "--v4-size", "s", collector=recorded)
    run("--from-collector", "--student", "multideck", "--out", tmp_path / "self", collector=recorded)
    assert auto.load_checkpoint(tmp_path / "self/final.pt", "cpu")[0].config == full.config

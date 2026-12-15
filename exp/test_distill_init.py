import json
import os
import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from export_native_policy import export
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
import train_autostone as auto
import train_distill as distill


@pytest.mark.parametrize("mode", [None, "attributes", "positions", "both"])
def test_only_scale_selected_student_weights_before_first_update(tmp_path, mode):
    deck = mode in ("attributes", "both")
    teacher = tiny(5, 31)
    auto.save_checkpoint(tmp_path / "teacher.pt", teacher, VOCAB)
    games = [dict(game(), Seed=i) for i in (1, 2, 10)]
    (tmp_path / "rollout-0.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    expected = tiny(5, 42, deck)
    auto.set_dense_stats(expected, games[:2])
    weights = expected.state_dict()
    if mode in ("attributes", "both"):
        weights["zone_attr_proj.weight"] *= 4
    if mode in ("positions", "both"):
        weights["slot_emb.weight"] *= .25
    update = distill.update

    def first(model, collector, *args):
        torch.testing.assert_close(model.state_dict(), weights, atol=0, rtol=0)
        torch.testing.assert_close(collector.state_dict(), teacher.state_dict(), atol=0, rtol=0)
        result = update(model, collector, *args)
        assert not torch.equal(model.pol_head2.weight, weights["pol_head2.weight"])
        assert all(p.grad is None for p in collector.parameters())
        return result

    def fit(out, variant, *options):
        argv = ["train_distill.py", "--student", "multideck" if deck else "base", "--mask-hand-age",
                "--collector", str(tmp_path / "teacher.pt"), "--batch-games", "1", "--offline-dirs", str(tmp_path),
                "--out", str(tmp_path / out), *options]
        if variant:
            argv.extend(("--token-init", variant))
        with (patch.object(sys, "argv", argv), patch.object(distill, "random_model", tiny),
              patch("multideck.load_decks", return_value={"mine": ((1, 1, 0, 1),)})):
            distill.main()

    with patch.object(distill, "update", first):
        fit("part", mode, "--max-updates", "1")
    with pytest.raises(ValueError, match="Resume requires"):
        fit("part", None if mode else "both", "--resume")
    fit("part", mode, "--resume")
    fit("full", mode)
    full, resumed = [torch.load(tmp_path / folder / "final.pt", weights_only=True) for folder in ("full", "part")]
    assert full.get("token_init") == resumed.get("token_init") == mode
    torch.testing.assert_close(resumed["state_dict"], full["state_dict"], atol=0, rtol=0)
    assert all(json.loads(row).get("token_init") == mode
               for row in (tmp_path / "part/metrics.jsonl").read_text().splitlines())


@pytest.mark.parametrize("options", [["--evaluate", "old"], ["--from-collector", "--student", "multideck"]])
def test_init_rejects_existing_weights(options):
    argv = ["train_distill.py", "--collector", "old", "--offline-dirs", ".", "--out", "out",
            "--token-init", "both", *options]
    with patch.object(sys, "argv", argv), pytest.raises(SystemExit, match="2"):
        distill.main()


def test_match_c_init_preserves_base_graph_and_all_shared_weights():
    args = SimpleNamespace(decks={"mine": ((1, 1, 0, 1),)}, in_turn_vf_weight=.25, turn0_weight=1.5)
    original = distill.random_model(5, 42)
    base = distill.random_model(5, 42, match_c_init=True)
    rng = torch.get_rng_state()
    deck = distill.random_model(5, 42, True)
    assert torch.equal(rng, torch.get_rng_state())
    assert not torch.equal(original.sem_emb, deck.sem_emb)
    assert torch.equal(base.sem_emb, deck.sem_emb)
    assert base.config.match_c_init and not base.config.use_deck_context
    assert base.state_dict().keys() == original.state_dict().keys()
    shared, old = deck.state_dict(), original.state_dict()
    for name, weight in base.state_dict().items():
        if name not in shared:
            assert name.startswith(("history_blocks.1.", "history_blocks.2."))
            assert torch.equal(weight, old[name])
        else:
            assert torch.equal(weight, shared[name]), name

    def active(model):
        inputs, _ = auto.trajectory_batch([game()], VOCAB, "cpu", args, config=model.config)
        out = model.forward_game_trajectory(*inputs)
        (out["value_logit"].sum() + out["policy_logits"][0, 0]).backward()
        return {k for k, p in model.named_parameters() if p.grad is not None}

    assert active(base) == active(original) < active(deck)
    with pytest.raises(ValueError, match="base V3"):
        distill.random_model(5, 42, True, match_c_init=True)


@pytest.mark.skipif(os.environ.get("HEARTHPILOT_TEST_CUDA") != "1", reason="仅在已分配的 CUDA 设备上单独执行")
def test_match_c_init_cuda_rng_after_device_transfer():
    def start(deck):
        torch.rand(13, device="cuda")
        model = distill.random_model(11085, 42, deck, match_c_init=not deck)
        before = torch.cuda.get_rng_state()
        model.to("cuda")
        assert torch.equal(before, torch.cuda.get_rng_state())
        return torch.get_rng_state(), before, torch.rand(32, device="cuda")

    torch.testing.assert_close(start(False), start(True), rtol=0, atol=0)


def test_match_c_init_resume_and_export(tmp_path, monkeypatch):
    # 缩小宽度但保留 B 的三个历史层和 C 的一个历史层。
    monkeypatch.setattr(auto, "AutoConfig", partial(auto.AutoConfig, sem_dim=8, emb_dim=8, d_model=16,
                        n_heads=2, ffn_dim=32, state_layers=1, policy_hidden=16, value_hidden=16))
    teacher = tmp_path / "teacher.pt"
    auto.save_checkpoint(teacher, tiny(5, 31), VOCAB)
    assert "match_c_init" not in torch.load(teacher, weights_only=True)["config"]
    shard = tmp_path / "rollout-0.jsonl"
    g = game()
    g["Steps"] *= 3
    shard.write_text("".join(json.dumps(dict(g, Seed=i)) + "\n" for i in (1, 2, 10)))

    def run(*options):
        argv = ["train_distill.py", "--collector", str(teacher), "--batch-games", "1",
                "--offline-dirs", str(tmp_path), *map(str, options)]
        with patch.object(sys, "argv", argv):
            distill.main()

    base = ("--student", "base", "--out", tmp_path / "part")
    variant = ("--match-c-init", "--token-init", "both")
    run(*base, *variant, "--max-updates", 1)
    saved = torch.load(tmp_path / "part/resume.pt", weights_only=True)
    assert saved["settings"]["match_c_init"] and saved["config"]["match_c_init"]
    with pytest.raises(ValueError, match="Resume requires"):
        run(*base, "--token-init", "both", "--resume")
    run(*base, *variant, "--resume")
    run("--student", "base", "--out", tmp_path / "full", *variant)
    full = tmp_path / "full/final.pt"
    resumed = torch.load(tmp_path / "part/final.pt", weights_only=True)
    assert resumed["match_c_init"] and resumed["student"] == "base"
    torch.testing.assert_close(resumed["state_dict"], torch.load(full, weights_only=True)["state_dict"], rtol=0, atol=0)
    assert all(json.loads(row)["match_c_init"] for row in (tmp_path / "part/metrics.jsonl").read_text().splitlines())
    run("--evaluate", full, "--match-c-init")
    with pytest.raises(ValueError, match="match_c_init"):
        run("--evaluate", teacher, "--match-c-init")
    with pytest.raises(SystemExit, match="2"):
        run("--student", "multideck", "--out", tmp_path / "bad", "--match-c-init")
    export(full, shard, tmp_path, device="cpu", expect_student="base")
    files = {"vocab.json": ""}
    torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=files)
    assert json.loads(files["vocab.json"])["match_c_init"]

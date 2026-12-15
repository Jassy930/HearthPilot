from dataclasses import replace
import json
import sys

import pytest
import torch

import train_autostone as auto
import train_distill
from distill_curve import curves, read_run
from export_native_policy import export
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import DECKS, inputs_for
from transfer_v4 import initialize


@pytest.mark.parametrize("mode,head", [(None, "v3"), ("public_counts", "flat"), ("public_counts", "query"),
                                       ("recent", "flat"), ("turns", "flat"), ("decay", "flat")])
def test_transfer_preserves_public_policy_and_value_and_trains_new_branches(tmp_path, mode, head):
    old = auto.AutoStoneNet(5, replace(tiny(5, 13).config, use_omniscient_critic=True, mask_hand_age=True)).eval()
    old.sem_emb[1:].normal_()
    old.dense_mean.fill_(.3)
    path = tmp_path / "init.pt"
    auto.save_checkpoint(path, old, VOCAB)
    options = dict(public_history=mode, action_head=head) if mode else {}
    student = initialize(path, VOCAB, 42, bool(mode), **options).eval()
    assert student.priv_critic is None and student.config.mask_hand_age
    inputs = inputs_for(game(), student.config)
    actual = student.forward_game_trajectory(*inputs)
    expected = old.forward_game_trajectory(*inputs_for(game(), old.config))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if mode:
        (actual["value_logit"].sum() + actual["policy_logits"][0, 0]).backward()
        assert student.history_norm.weight.grad.abs().sum() > 0
        assert student.event_counts.weight.grad.abs().sum() > 0
        assert student.pol_interaction.weight.grad.abs().sum() > 0
        if head == "query":
            assert student.pol_query.out.weight.grad.abs().sum() > 0
        if mode == "recent":
            assert student.public_events.output[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("disable_dropout,scale,readout", [(False, 1, False), (True, 1, False),
                                                           (True, 30, False), (True, 10, True)])
def test_transfer_separates_prior_preserves_stats_and_checks_resume(tmp_path, monkeypatch, disable_dropout, scale, readout):
    path, teacher, out = [tmp_path / p for p in ("init.pt", "teacher.pt", "out")]
    base = tiny(5, 2)
    base.dense_mean.fill_(.7)
    auto.save_checkpoint(path, base, VOCAB)
    auto.save_checkpoint(teacher, tiny(5, 3), VOCAB)
    with pytest.raises(ValueError, match="vocabulary"):
        initialize(path, {}, 42, True)
    (tmp_path / "rollout-0.jsonl").write_text("".join(json.dumps(dict(game(), Seed=i)) + "\n" for i in (1, 2, 10)))
    monkeypatch.setattr("multideck.load_decks", lambda *_: DECKS)
    argv = ["train_distill.py", "--collector", str(teacher), "--offline-dirs", str(tmp_path), "--out", str(out),
            "--student", "multideck", "--public-history", "public_counts", "--batch-games", "1", "--init-v3"]
    step = train_distill.update

    def checked_update(model, collector, optimizer, *args):
        assert model.training != disable_dropout and not collector.training
        assert torch.is_grad_enabled()
        groups = {p: g for g in optimizer.param_groups for p in g["params"]}
        assert len(groups) == sum(p.requires_grad for p in model.parameters())
        lr = groups[model.pol_head2.weight]["lr"]
        for p in (model.deck_role.weight, model.history_norm.weight, model.event_counts.weight,
                  model.state_blocks[0].cross.kv.weight, model.state_blocks[0].cross_norm.weight):
            assert groups[p]["lr"] == scale * lr
            assert groups[p]["weight_decay"] == .01
        assert groups[model.card_delta.weight]["lr"] == lr
        assert groups[model.card_delta.weight]["weight_decay"] == .05
        return step(model, collector, optimizer, *args)

    monkeypatch.setattr(train_distill, "update", checked_update)
    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", argv + [str(path), "--card-init", "lexical"])
        train_distill.main()
    flags = ["--no-dropout"] if disable_dropout else []
    if scale != 1:
        flags += ["--branch-lr-scale", str(scale)]
    if readout:
        flags.append("--deck-readout-init")
    monkeypatch.setattr(sys, "argv", argv + [str(path), "--max-updates", "1", *flags])
    train_distill.main()
    saved = torch.load(out / "resume.pt", weights_only=True)
    assert saved["settings"]["lr"] == 3e-6 and saved["settings"]["from_v3"]
    assert saved["settings"]["collector"] != saved["settings"]["initial_weights"]
    assert saved["settings"].get("no_dropout", False) == disable_dropout
    assert saved["settings"].get("branch_lr_scale", 1) == scale
    assert saved["settings"].get("deck_readout_init", False) == readout
    changed = flags[:-1] if readout else flags + ["--deck-readout-init"]
    monkeypatch.setattr(sys, "argv", argv + [str(path), "--resume", *changed])
    with pytest.raises(ValueError, match="Resume"):
        train_distill.main()
    monkeypatch.setattr(sys, "argv", argv + [str(path), "--resume", *flags, "--branch-lr-scale", "20"])
    with pytest.raises(ValueError, match="Resume"):
        train_distill.main()
    monkeypatch.setattr(sys, "argv", argv + [str(teacher), "--resume", *flags])
    with pytest.raises(ValueError, match="Resume"):
        train_distill.main()
    monkeypatch.setattr(sys, "argv", argv + [str(path), "--resume"] + ([] if disable_dropout else ["--no-dropout"]))
    with pytest.raises(ValueError, match="Resume"):
        train_distill.main()
    monkeypatch.setattr(sys, "argv", argv + [str(path), "--resume", *flags])
    train_distill.main()
    model, _ = auto.load_checkpoint(out / "final.pt", "cpu")
    assert torch.load(out / "final.pt", weights_only=True).get("deck_readout_init", False) == readout
    torch.testing.assert_close(model.dense_mean, base.dense_mean, atol=0, rtol=0)
    assert model.priv_critic is None and not torch.equal(model.pol_head2.weight, base.pol_head2.weight)


@pytest.mark.parametrize("flags", [[], ["--init-v3", "init", "--student", "base"],
                                   ["--init-v3", "init", "--branch-lr-scale", "nan"]])
def test_branch_scale_requires_deck_transfer(monkeypatch, flags):
    argv = ["train_distill.py", "--collector", "teacher", "--student", "multideck", "--out", "out",
            "--offline-dirs", "data", "--branch-lr-scale", "10"]
    monkeypatch.setattr(sys, "argv", argv + flags)
    with pytest.raises(SystemExit):
        train_distill.main()


@pytest.mark.parametrize("flags", [["--student", "multideck"], ["--init-v3", "init", "--student", "base"]])
def test_readout_requires_deck_transfer(monkeypatch, flags):
    argv = ["train_distill.py", "--collector", "teacher", "--offline-dirs", "data", "--out", "out",
            "--deck-readout-init"]
    monkeypatch.setattr(sys, "argv", argv + flags)
    with pytest.raises(SystemExit):
        train_distill.main()


@pytest.mark.parametrize("flags", [
    ["--student", "multideck", "--public-history", "public_counts"],
    ["--student", "base", "--init-v3", "init"],
    ["--student", "multideck", "--init-v3", "init", "--public-history", "counts"],
    ["--student", "multideck", "--init-v3", "init", "--public-history", "recent"],
    ["--evaluate", "final", "--public-history", "public_counts"],
])
def test_frozen_counts_require_public_counts_transfer(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["train", "--collector", "prior", "--offline-dirs", "data",
                                      "--out", "out", "--freeze-count-weights", *flags])
    with pytest.raises(SystemExit):
        train_distill.main()


def test_static_transfer_is_blind_to_counts_after_resume_and_export(tmp_path, monkeypatch):
    initial, prior = tmp_path / "init.pt", tmp_path / "prior.pt"
    auto.save_checkpoint(initial, tiny(5, 41), VOCAB)
    auto.save_checkpoint(prior, tiny(5, 43), VOCAB)
    g = game()
    g["Steps"] *= 4
    sample = tmp_path / "sample.jsonl"
    sample.write_text("".join(json.dumps(dict(g, Seed=s)) + "\n" for s in (1, 2)))
    (tmp_path / "rollout-0.jsonl").write_text(sample.read_text() + json.dumps(dict(g, Seed=10)) + "\n")
    monkeypatch.setattr("multideck.load_decks", lambda *_: DECKS)
    monkeypatch.setattr("export_native_policy.load_decks", lambda *_: DECKS)

    def fit(name, *flags):
        argv = ["train", "--student", "multideck", "--init-v3", str(initial), "--collector", str(prior),
                "--offline-dirs", str(tmp_path), "--out", str(tmp_path / name), "--public-history", "public_counts",
                "--action-head", "v3", "--deck-readout-init", "--branch-lr-scale", "10", "--no-dropout",
                "--mask-hand-age", "--batch-games", "1", "--save-every", "1", *flags]
        monkeypatch.setattr(sys, "argv", argv)
        train_distill.main()

    flag = "--freeze-count-weights"
    fit("counts")
    fit("static", flag)
    fit("part", flag, "--max-updates", "1")
    with pytest.raises(ValueError, match="Resume"):
        fit("part", "--resume")
    fit("part", flag, "--resume")
    full, part = (torch.load(tmp_path / name / "resume.pt", weights_only=True) for name in ("static", "part"))
    for key in ("state_dict", "optimizer", "rng"):
        torch.testing.assert_close(full[key], part[key], rtol=0, atol=0)
    runs = {k: read_run(tmp_path / k, final_key="freeze_count_weights") for k in ("part", "counts")}
    assert curves(runs, only_change="freeze_count_weights")["points"][-1]["step"] == 2
    assert runs["counts"][1][0]["val_policy_kl"] == part["history"][0]["val_policy_kl"]
    assert runs["counts"][1][1]["train_policy_kl"] == part["history"][1]["train_policy_kl"]
    assert all(row["freeze_count_weights"] for row in part["history"])

    final = tmp_path / "part/final.pt"
    static, _ = auto.load_checkpoint(final, "cpu")
    counts, _ = auto.load_checkpoint(tmp_path / "counts/final.pt", "cpu")
    static.eval()
    counts.eval()
    optimized = sum(len(group["params"]) for group in part["optimizer"]["param_groups"])
    assert optimized == len(list(static.parameters())) - 1
    assert not static.event_counts.weight.count_nonzero() and static.event_counts.bias.count_nonzero()
    assert counts.event_counts.weight[:, 1].count_nonzero()
    batch = inputs_for(game(), static.config)[0]
    empty = dict(batch, event_counts=torch.zeros_like(batch["event_counts"]))
    expected = static(batch)
    torch.testing.assert_close(static(empty), expected, rtol=0, atol=0)
    assert not torch.equal(counts(batch)["value_logit"], counts(empty)["value_logit"])
    cards = batch["start_cards"].clone()
    cards[0, 0, 0] = 3
    assert not torch.equal(static(dict(batch, start_cards=cards))["value_logit"], expected["value_logit"])

    export(final, sample, tmp_path, device="cpu", expect_student="multideck", expect_action_head="v3",
           expect_public_history="public_counts")
    trace = torch.jit.load(str(tmp_path / "policy.pt"))
    cached = torch.load(tmp_path / "batch-8.pt", weights_only=True)
    expected = cached.pop("expected")
    assert cached["event_counts"].count_nonzero()
    cached["event_counts"].zero_()
    with torch.jit.optimized_execution(False):
        assert torch.equal(trace(cached), expected) and torch.equal(trace.values(cached), expected[:, :1])

    # 即使断点和成品权重完全一致，也不能让带有计数信号的模型冒充静态对照。
    part["state_dict"]["event_counts.weight"][0, 1] = 1
    torch.save(part, tmp_path / "part/resume.pt")
    torch.save(dict(torch.load(final, weights_only=True), state_dict=part["state_dict"]), final)
    with pytest.raises(ValueError, match="zero event count weights"):
        read_run(tmp_path / "part", final_key="freeze_count_weights")

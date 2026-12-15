"""t-base 只增加 D2 扁平交互，不接入静态牌表、计数或事件。"""

from dataclasses import replace
import json
import sys

import pytest
import torch

from decision_probe_modules import ModuleProbe
from distill_curve import curves, read_run
from distill_probe import parameter_counts
from export_native_policy import Policy, export
from test_decision_probe_modules import models
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import action_game, inputs_for
import train_autostone as auto
import train_distill
from transfer_v4 import initialize


def test_flat_transfer_adds_only_one_zero_projection_and_splits_visible_duplicates(tmp_path):
    path = tmp_path / "initial.pt"
    old = tiny(5, 41)
    old.dense_mean.fill_(.3)
    old.unknown_card_id_start = 4
    auto.save_checkpoint(path, old, VOCAB)
    base = initialize(path, VOCAB, 42, False).eval()
    state = torch.get_rng_state()
    flat = initialize(path, VOCAB, 42, False, action_head="flat").eval()
    assert torch.equal(state, torch.get_rng_state())
    assert flat.config == replace(base.config, action_head="flat")
    for change in (dict(mask_hand_age=False), dict(history_mode="full"), dict(eot_mask_version=2)):
        with pytest.raises(ValueError, match="action head"):
            replace(flat.config, **change)
    assert flat.unknown_card_id_start == 4 and not flat.pol_interaction.weight.count_nonzero()
    added = flat.state_dict()
    assert added.keys() - base.state_dict().keys() == {"pol_interaction.weight"}
    for key, tensor in base.state_dict().items():
        assert torch.equal(added[key], tensor), key

    inputs = inputs_for(action_game(), flat.config)
    batch = inputs[0]
    assert not any(k.startswith(("start_", "ev_", "priv_", "event_")) for k in batch)
    expected = base(batch)
    actual = flat.forward_game_trajectory(*inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(flat(batch), actual, rtol=0, atol=0)
    assert actual["policy_logits"][1].isneginf().all()
    # 无目标出牌仍有来源 × 局面。结束回合既无来源也无目标。
    actual["policy_logits"][0, 0].backward()
    pair, source, target = flat.pol_interaction.weight.grad.chunk(3, dim=1)
    assert not pair.count_nonzero() and source.count_nonzero() and not target.count_nonzero()
    sizes = [parameter_counts(net, batch) for net in (base, flat)]
    for key in ("total", "active"):
        assert sizes[1][key] - sizes[0][key] == 3 * flat.config.d_model * flat.config.policy_hidden

    order = [3, 0, 5, 1, 2, 4, 0, 1]
    for key in ("act_info", "act_ids", "act_flags", "act_mask"):
        batch[key] = batch[key][:, order]
    batch["act_mask"][0, -1] = False
    logits = flat(batch)["policy_logits"][0]
    assert logits[1] == logits[6] and logits[-1].isneginf()
    probs = torch.zeros(6).scatter_add_(0, torch.tensor(order), logits.softmax(0))
    torch.testing.assert_close(probs, expected["policy_logits"][0].softmax(0))
    with torch.no_grad():
        flat.pol_interaction.weight.normal_()
    assert flat(batch)["policy_logits"][0, 3] == base(batch)["policy_logits"][0, 3]
    spec = models()
    full = spec["full"][0]
    full.unknown_card_id_start = flat.unknown_card_id_start
    full.sem_emb.copy_(flat.sem_emb)
    full.dense_mean.copy_(flat.dense_mean)
    with pytest.raises(ValueError, match="t-base"):
        ModuleProbe(dict(spec, base=(flat, VOCAB, {})))
    auto.save_checkpoint(path, flat, VOCAB)
    with pytest.raises(ValueError, match="V3 source"):
        initialize(path, VOCAB, 42, False)


@pytest.mark.parametrize("flags", [
    ["--action-head", "flat"], ["--init-v3", "old", "--action-head", "query"],
    ["--init-v3", "old", "--action-head", "flat", "--public-history", "public_counts"],
    ["--init-v3", "old", "--action-head", "flat", "--deck-readout-init"],
    ["--init-v3", "old", "--action-head", "flat", "--combat-bias"],
])
def test_base_flat_is_an_isolated_transfer_option(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["train", "--collector", "prior", "--offline-dirs", "data",
                                      "--student", "base", "--out", "out", *flags])
    with pytest.raises(SystemExit):
        train_distill.main()


@pytest.mark.parametrize("lam", [1., .8])
def test_flat_eot_only_uses_frozen_values_and_preserves_policy(tmp_path, monkeypatch, lam):
    model = tiny(5, 42, action_head="flat", mask_hand_age=True)
    initial, out = tmp_path / "initial.pt", tmp_path / "ft"
    auto.save_checkpoint(initial, model, VOCAB)
    g = game()
    g["EventsSeat1"].append(dict(g["EventsSeat1"][-1], Turn=3))
    g["EotSamples"] = [dict(Seat=1, State=dict(g["Steps"][0]["State"], Turn=t), Turn=t, EventCursor=i)
                       for t, i in ((1, 3), (3, 4))]
    shard = tmp_path / "rollout-0.jsonl"
    shard.write_text("".join(json.dumps(dict(g, Seed=s)) + "\n" for s in (1, 10)))
    original = auto.value_ft_targets

    def check(games, targets, logits, args):
        assert logits is not None and not logits.requires_grad
        eot = targets["kind"] == 1
        assert torch.equal(targets["weights"] > 0, eot)
        y = original(games, targets, logits, args)
        # 同座两次回合末，终局胜。λ=1 严格还原胜负，λ=.8 时首行混入第二行的 10%。
        if lam == 1:
            assert torch.equal(y[eot], targets["outcome"][eot])
        else:
            expected = .9 + .1 * logits[eot][1].float().sigmoid().item()
            torch.testing.assert_close(y[eot], torch.tensor([expected, 1.]))
        return y

    monkeypatch.setattr(auto, "value_ft_targets", check)
    argv = ["train", "value-ft", "--init", str(initial), "--data-dirs", str(shard), "--out", str(out),
            "--device", "cpu", "--seed", "42", "--batch-games", "4", "--epochs", "1", "--lr", "3e-6",
            "--freeze-trunk", "--no-omniscient-critic", "--aux-weight", "0", "--policy-kl-weight", "0",
            "--turn0-weight", "0", "--in-turn-vf-weight", "0", "--td-weight", ".5", "--lam-turn", str(lam)]
    monkeypatch.setattr(sys, "argv", argv)
    auto.main()
    fitted, vocab = auto.load_checkpoint(out / "final.pt", "cpu")
    assert fitted.config == model.config and vocab == VOCAB
    before = model.state_dict()
    changed = {k for k, v in fitted.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and all(k.startswith("value_head.") for k in changed)
    assert json.loads((out / "value-ft-log.jsonl").read_text())["post_val_policy_kl"] == 0


def test_base_flat_training_resume_evaluation_and_cpu_bf16_export(tmp_path, monkeypatch):
    prior, initial = tmp_path / "prior.pt", tmp_path / "old.pt"
    auto.save_checkpoint(prior, tiny(5, 43), VOCAB)
    auto.save_checkpoint(initial, tiny(5, 41), VOCAB)
    g = game()
    g["Steps"] *= 4
    sample = tmp_path / "sample.jsonl"
    sample.write_text("".join(json.dumps(dict(g, Seed=s)) + "\n" for s in (1, 2)))
    (tmp_path / "rollout-0.jsonl").write_text(sample.read_text() + json.dumps(dict(g, Seed=10)) + "\n")
    update = train_distill.update

    def check(model, collector, optimizer, *args):
        assert not model.training and not collector.training and collector.config.action_head == "v3"
        assert not any(p.requires_grad for p in collector.parameters())
        groups = {p: group for group in optimizer.param_groups for p in group["params"]}
        lr = groups[model.pol_head2.weight]["lr"]
        for name, p in model.named_parameters():
            if name == "pol_interaction.weight":
                assert groups[p]["lr"] == lr * groups[p].get("lr_scale", 1)
                assert groups[p]["weight_decay"] == .01
            else:
                assert groups[p]["lr"] == lr
        return update(model, collector, optimizer, *args)

    monkeypatch.setattr(train_distill, "update", check)

    def run(*args):
        argv = ["train", "--collector", str(prior), "--offline-dirs", str(tmp_path),
                "--mask-hand-age", "--bf16", "--batch-games", "1", "--save-every", "1"]
        monkeypatch.setattr(sys, "argv", argv + list(map(str, args)))
        train_distill.main()

    def fit(name, *flags):
        run("--student", "base", "--init-v3", initial, "--out", tmp_path / name, "--no-dropout", *flags)

    head = ["--action-head", "flat"]
    scaled = [*head, "--branch-lr-scale", "10"]
    fit("base")
    fit("flat", *head)
    fit("full", *scaled)
    fit("part", *scaled, "--max-updates", "1")
    for wrong in ([], head, [*scaled, "--init-v3", prior]):
        with pytest.raises(ValueError, match="Resume"):
            fit("part", *wrong, "--resume")
    fit("part", *scaled, "--resume")
    part, full = (torch.load(tmp_path / k / "resume.pt", weights_only=True) for k in ("part", "full"))
    for key in ("state_dict", "optimizer", "rng"):
        torch.testing.assert_close(part[key], full[key], rtol=0, atol=0)
    assert part["settings"]["initial_weights"] != part["settings"]["collector"]
    assert part["settings"]["branch_lr_scale"] == 10
    assert [len(g["params"]) for g in part["optimizer"]["param_groups"] if g.get("lr_scale") == 10] == [1]
    assert part["state_dict"]["pol_interaction.weight"].count_nonzero()
    for a, b, field in (("base", "flat", "action_head"), ("flat", "part", "branch_lr_scale")):
        runs = {k: read_run(tmp_path / k, final_key=field) for k in (a, b)}
        assert curves(runs, only_change=field)["points"][-1]["step"] == 2
        assert runs[a][1][0]["val_policy_kl"] == runs[b][1][0]["val_policy_kl"]

    final = tmp_path / "part/final.pt"
    run("--evaluate", final, *head)
    with pytest.raises(ValueError, match="action_head"):
        run("--evaluate", final, "--action-head", "v3")
    with pytest.raises(ValueError, match="action head"):
        export(final, sample, tmp_path, device="cpu", expect_action_head="v3")
    export(final, sample, tmp_path, device="cpu", expect_student="base", expect_action_head="flat", prepared=True)
    files = {"vocab.json": "", "preprocess": "", "prepared": ""}
    trace = torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=files)
    info = json.loads(files["vocab.json"])
    assert files["preprocess"].split()[:2] == [b"3", b"none_v2"] and not files["prepared"]
    assert info["history_mode"] == "none" and info["action_head"] == "flat" and info["mask_hand_age"]
    assert not info.get("use_deck_context") and not hasattr(trace, "encode_decks")
    model, _ = auto.load_checkpoint(final, "cpu")
    model.eval()
    for order in ([1], [2, 0, 0, 3, 4, 5, 1, 1]):
        batch = inputs_for(action_game(), model.config)[0]
        for key in ("act_info", "act_ids", "act_flags", "act_mask"):
            batch[key] = batch[key][:, order]
        if len(order) > 1:
            batch["act_mask"][0, -1] = False
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            expected = Policy(model)(batch)
        with torch.jit.optimized_execution(False):
            assert torch.equal(trace(batch), expected)
            assert torch.equal(trace.values({k: v for k, v in batch.items() if not k.startswith("act_")}),
                               expected[:, :1])

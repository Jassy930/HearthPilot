"""缩宽 V4-S 从蒸馏成品接续自身搜索，或与旧 V3 轨迹联合更新。"""

import json
from shutil import copyfile
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from distill_data import prepare_data
from export_native_policy import export
from test_card_semantics import catalog
from test_distill_resume import tiny
from test_distill_scale import zstd
from test_duel_external import deck
from test_train_distill import VOCAB
from test_train_hand_age import sample
import train_autostone as auto
import train_distill as distill


@pytest.mark.parametrize("head,history", [("flat", "public_counts"), ("query", "recent")])
def test_distilled_v4_exit_self_and_mixed(tmp_path, monkeypatch, zstd, catalog, head, history):
    monkeypatch.setattr(distill, "random_model", tiny)
    monkeypatch.setattr("multideck.decode_deck", deck)
    old, new = tmp_path / "old", tmp_path / "new"
    for root, seeds, mean in ((old, (10, 11), 4), (new, (20, 21, 22), 9)):
        root.mkdir()
        plan = dict(First=seeds[0], Pairs=[[0, 1]] * len(seeds),
                    Decks=[dict(Label="other", Code="c"), dict(Label="mine", Code="abb")])
        (root / "plan.json").write_text(json.dumps(plan))
        with (root / "rollout-0.jsonl.zst").open("wb") as stream:
            for seed in seeds:
                for seat in (1, 2):
                    g = dict(sample(.75), Seed=seed, Seat=seat, Winner=seat, GroupId=0)
                    g["Steps"][0]["State"]["Dense128"][17] = mean + seat
                    g["EventsSeat1"][1]["EventType"] = 12  # 旧 counts 锚可见，两个新学生均须排除。
                    g["EventsSeat2"] = [dict(e, IsOwn=1 - e["IsOwn"]) for e in g["EventsSeat1"]]
                    # 双座各一条已访问和一条带 OldLogProb 的零访问根。
                    g["Steps"] += [dict(step, Seat=2) for step in g["Steps"]]
                    stream.write(zstd.compress((json.dumps(g) + "\n").encode()))

    teacher, collector = old / "collector.pt", new / "collector.pt"
    auto.save_checkpoint(teacher, tiny(5, 17), VOCAB)
    out = tmp_path / "distill"
    lexical = ["--card-init", "lexical"] if head == "query" else []
    argv = ["train", "--collector", str(teacher), "--offline-dirs", str(old), "--out", str(out),
            "--mask-hand-age", "--student", "multideck", "--token-init", "both",
            "--action-head", head, "--public-history", history, *lexical]
    with patch.object(sys, "argv", argv):
        distill.main()
    copyfile(out / "final.pt", collector)
    start, _ = auto.load_checkpoint(collector, "cpu")
    previous, _ = auto.load_checkpoint(teacher, "cpu", mask_hand_age=True)
    start.eval()
    previous.eval()
    assert start.dense_mean[17] == 5.5 and start.dense_std[17] == .5
    assert start.config.token_init == "both"
    assert start.config.card_init == ("lexical" if lexical else None)
    anchor = tmp_path / "anchor.pt"
    reference = tiny(5, 99, multideck=head == "query", mask_hand_age=True).eval()
    auto.save_checkpoint(anchor, reference, VOCAB)
    collect = auto.collector_rollout_outputs
    first_losses = {}

    @torch.no_grad()
    def checked(games, keys, priors, inputs, targets, vocab, args, config):
        batch = inputs[0]
        assert not auto.PRIVATE_FIELDS.keys() & batch.keys()
        assert not batch["dense"][:, auto.HAND_AGE].any()
        assert all(not net.training and not any(p.requires_grad for p in net.parameters()) for net in priors.values())
        actual = collect(games, keys, priors, inputs, targets, vocab, args, config)
        # 独立逐局用原采集器计算，覆盖训练和验证中按来源拆批再放回的所有行。
        for i, g in enumerate(games):
            net = previous if g["Seed"] < 20 else start
            raw, _ = auto.trajectory_batch([g], vocab, "cpu", args, config=net.config)
            with auto.autocast(args):
                expected = net.forward_game_trajectory(*raw)
            rows = slice(*targets["row_offsets"][i:i + 2])
            ids = batch["start_cards"][batch["start_rows"][rows], 0, 0]
            first, second = (3, 1) if g["Seat"] == 1 else (1, 3)
            assert ids.tolist() == [first, first, second, second, first, first]
            assert batch["ev_lengths"][rows].tolist() == [1, 1, 1, 1, 2, 0]
            for field in ("value_logit", "policy_logits"):
                torch.testing.assert_close(actual[field][rows], expected[field], atol=1e-6, rtol=1e-5)
        # 首次更新前学生仍是蒸馏成品。独立恢复策略和 TD 损失，防止更新时错用正则锚。
        if games[0]["Seed"] % 10 and args.out.name not in first_losses:
            with auto.autocast(args):
                student = start.forward_game_trajectory(*inputs)
            select = targets["has_search_q"]
            rows = targets["policy_rows"][select]
            pi = auto.completed_q_target(actual["policy_logits"][rows], batch["act_mask"][rows],
                                         targets["search_q"][select], targets["search_visits"][select],
                                         actual["value_logit"][rows])
            logp = student["policy_logits"][rows].log_softmax(-1)
            pg = -(pi * logp).sum(-1).mean()
            td = auto.value_ft_targets(games, targets, actual["value_logit"], args)
            vf = F.binary_cross_entropy_with_logits(student["value_logit"], td, reduction="none")
            bc = 0.
            if args.anchor:
                raw, _ = auto.trajectory_batch(games, vocab, "cpu", args, config=reference.config)
                with auto.autocast(args):
                    ref = reference.forward_game_trajectory(*raw)["policy_logits"][rows]
                bc = auto.reverse_policy_kl(logp, ref.log_softmax(-1), batch["act_mask"][rows]).item()
                assert bc > 1e-6
            first_losses[args.out.name] = (pg.item(), auto.weighted_mean(vf, targets["weights"]).item(), bc)
        return actual

    monkeypatch.setattr(auto, "collector_rollout_outputs", checked)
    index = tmp_path / "mixed.pt"
    spec = SimpleNamespace(offline_dirs=[old, new], data_index=index, holdout_seeds=None, evaluate=False)
    stats = tiny(5, 7, mask_hand_age=True)
    prepare_data(spec, stats)
    assert stats.dense_mean[17] != start.dense_mean[17]
    mixed = ["--offline-pairs", f"{old}={teacher}", f"{new}={collector}", "--data-index", str(index),
             "--anchor", str(anchor)]

    def fit(name, *options):
        dest = tmp_path / name
        cmd = ["train", "exit", "--init", str(collector), "--mask-hand-age", "--no-omniscient-critic",
               "--device", "cpu", "--bf16", "--seed", "42", "--lr", "3e-6", "--batch-games", "4",
               "--value-anchor-weight", ".1", "--update-epochs", "1", "--skip-epoch-copies",
               "--save-every", "1", "--out", str(dest), *options]
        with patch.object(sys, "argv", cmd):
            auto.main()
        return torch.load(dest / "resume.pt", weights_only=True)

    single = fit("self", "--offline-dirs", str(new))
    full = fit("mixed", *mixed)
    for name, state, counts in (("self", single, [8]), ("mixed", full, [8, 4])):
        updates = state["updates"]
        assert [u["policy_steps"] for u in updates] == [u["search_policy_steps"] for u in updates] == counts
        measured = tuple(updates[0][k] for k in ("pg_loss", "vf_loss", "kl_bc"))
        assert measured == pytest.approx(first_losses[name], abs=1e-7)
        assert all(u["search_policy_losing_steps"] == u["search_policy_steps"] // 2 for u in updates)
        assert updates[0]["value_anchor_mse"] == 0 and abs(updates[0]["kl_self"]) < 1e-6
        net, ids = auto.load_checkpoint(tmp_path / name / "final.pt", "cpu")
        assert ids == VOCAB and net.config == start.config
        for key in ("dense_mean", "dense_std", "sem_emb"):
            assert torch.equal(getattr(net, key), getattr(start, key))
        assert not torch.equal(net.pol_interaction.weight, start.pol_interaction.weight)
        assert not torch.equal(net.value_head[-1].weight, start.value_head[-1].weight)

    fit("split", *mixed, "--max-updates", "1")
    with pytest.raises(ValueError, match="Resume requires"):
        fit("split", *mixed[:-1], str(teacher), "--resume")
    resumed = fit("split", *mixed, "--resume")
    for key in ("state_dict", "optimizer", "ids", "updates", "rng"):
        torch.testing.assert_close(resumed[key], full[key], rtol=0, atol=0)

    package = tmp_path / "export"
    export(tmp_path / "split/final.pt", new / "rollout-0.jsonl.zst", package, device="cpu",
           expect_student="multideck", expect_action_head=head, expect_public_history=history,
           expect_card_init=start.config.card_init or "none", prepared=True)
    files = {"preprocess": "", "vocab.json": "", "prepared": ""}
    torch.jit.load(str(package / "policy.pt"), _extra_files=files)
    assert files["preprocess"].split()[:2] == [b"3", b"deck_v2"]
    assert files["prepared"] == f"flat_v1 {history}".encode()
    info = json.loads(files["vocab.json"])
    assert info["mask_hand_age"] and info["history_mode"] == "public"
    assert start.config.variants().items() <= info.items()

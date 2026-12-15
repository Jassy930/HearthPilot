from dataclasses import replace
import json
import sys

import pytest
import torch

import train_autostone as auto
import train_distill
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import DECKS, inputs_for
from transfer_v4 import initialize


@pytest.mark.parametrize("mode", [None, "public_counts", "recent", "turns", "decay"])
def test_transfer_preserves_public_policy_and_value_and_trains_new_branches(tmp_path, mode):
    old = auto.AutoStoneNet(5, replace(tiny(5, 13).config, use_omniscient_critic=True, mask_hand_age=True)).eval()
    old.sem_emb[1:].normal_()
    old.dense_mean.fill_(.3)
    path = tmp_path / "init.pt"
    auto.save_checkpoint(path, old, VOCAB)
    options = dict(public_history=mode, action_head="flat") if mode else {}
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
        if mode == "recent":
            assert student.public_events.output[-1].weight.grad.abs().sum() > 0


def test_transfer_separates_prior_preserves_stats_and_checks_resume(tmp_path, monkeypatch):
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
    monkeypatch.setattr(sys, "argv", argv + [str(path), "--max-updates", "1"])
    train_distill.main()
    saved = torch.load(out / "resume.pt", weights_only=True)
    assert saved["settings"]["lr"] == 3e-6 and saved["settings"]["from_v3"]
    assert saved["settings"]["collector"] != saved["settings"]["initial_weights"]
    monkeypatch.setattr(sys, "argv", argv + [str(teacher), "--resume"])
    with pytest.raises(ValueError, match="Resume"):
        train_distill.main()
    monkeypatch.setattr(sys, "argv", argv + [str(path), "--resume"])
    train_distill.main()
    model, _ = auto.load_checkpoint(out / "final.pt", "cpu")
    torch.testing.assert_close(model.dense_mean, base.dense_mean, atol=0, rtol=0)
    assert model.priv_critic is None and not torch.equal(model.pol_head2.weight, base.pol_head2.weight)

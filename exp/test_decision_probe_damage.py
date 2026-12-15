from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

import decision_probe_damage as probe
from test_distill_aux import DECKS, damage_game, clear_game
from test_distill_resume import tiny
from test_train_distill import VOCAB
import train_autostone as auto


def test_subset_uses_whole_seeds_in_the_original_order():
    entries = [auto.OfflineGame(Path(p) / "rollout.jsonl", i, seed, None)
               for i, (p, seed) in enumerate((("a", 3), ("b", 8), ("a", 2), ("b", 8), ("a", 2)))]
    assert probe.training_subset(entries, 1) == entries[1:]


def test_probe_requires_completed_training_and_original_split(tmp_path):
    args = SimpleNamespace(run=tmp_path, offline_dirs=[])
    with pytest.raises(ValueError, match="completed"):
        probe.run(args)
    model = tiny(5, 42, True, mask_hand_age=True, public_history="public_counts")
    auto.save_checkpoint(tmp_path / "final.pt", model, VOCAB)
    settings = dict(source={"held": [1]}, seed=42, epochs=1, batch_games=1)
    for step, held in ((0, [1]), (1, [])):
        auto.save_checkpoint(tmp_path / "resume.pt", model, VOCAB, settings=settings, history=[dict(step=step)])
        with (patch.object(probe, "prepare_data", return_value=([None], [], [], dict(held=held))),
              pytest.raises(ValueError, match="original split")):
            probe.run(args)


def test_frozen_eot_predictions_do_not_see_future_labels():
    model = tiny(5, 42, True, mask_hand_age=True, public_history="recent").eval()
    args = SimpleNamespace(decks=DECKS, in_turn_vf_weight=.25, turn0_weight=1.5, task="damage")
    game = damage_game()
    before = deepcopy(model.state_dict())

    def collect():
        with patch.object(auto, "load_indexed_games", return_value=[game]):
            return probe.collect(model, VOCAB, args, [SimpleNamespace(seed=game["Seed"])])

    d, x, y, turns, _ = collect()
    game["Winner"] = 2
    game["Steps"][2].update(OppHp=13, OppHandIds=["s"], OppDeckCounts=[])
    game["EotSamples"][2]["OppHp"] = 3
    nd, nx, ny, _, _ = collect()
    assert not torch.equal(y, ny)
    torch.testing.assert_close((d, x), (nd, nx), rtol=0, atol=0)
    assert not x.requires_grad and turns.tolist() == [2, 3, 4, 5, 6, 7]
    torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
    game["EotSamples"][2]["EventCursor"] -= 1
    with pytest.raises(ValueError, match="Misaligned EOT"):
        collect()


def test_clear_reads_public_followup_only_for_labels():
    model = tiny(5, 42, True, mask_hand_age=True, public_history="public_counts").eval()
    args = SimpleNamespace(decks=DECKS, in_turn_vf_weight=.25, turn0_weight=1.5, task="board-clear")
    g = clear_game()
    with patch.object(auto, "load_indexed_games", return_value=[g]):
        train = probe.collect(model, VOCAB, args, [SimpleNamespace(seed=g["Seed"])])
        g["Seed"] += 1
        g["Steps"][5]["State"]["Tokens"][-1]["Zone"] = 4
        test = probe.collect(model, VOCAB, args, [SimpleNamespace(seed=g["Seed"])])
    torch.testing.assert_close(train[:2], test[:2], rtol=0, atol=0)
    assert not torch.equal(train[2], test[2])
    scores = probe.compare(train, test, "board-clear")["metrics"]
    assert scores["empty_from_2"]["count"] == 2 and scores["empty_from_2"]["positives"] == 0


def test_readout_scores_only_observed_labels_and_rejects_seed_overlap():
    x = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    y = torch.tensor([[1, 0, 0], [1, 1, 0], [-1, -1, -1]], dtype=torch.int8)
    data = (x[:, :4], x, torch.cat((y, y, torch.full_like(y, -1)), 1), torch.tensor([1, 3, 24]))
    train = (*data, np.array([3, 4, 5]))
    with pytest.raises(ValueError, match="overlap"):
        probe.compare(train, train)
    test = (*data, np.array([10, 20, 20]))
    rng = torch.get_rng_state()
    metrics = probe.compare(train, test)["metrics"]
    assert torch.equal(torch.get_rng_state(), rng)
    assert metrics["damage_1_ge_5"]["count"] == 2
    assert metrics["damage_1_ge_5"]["positives"] == 1
    assert metrics["damage_3_ge_1"]["full"]["rows"] == 0
    assert "full_minus_dense" not in metrics["damage_3_ge_1"]
    assert metrics["damage_1_ge_1"]["full"]["auc"] is None
    assert metrics["damage_1_ge_5"]["turn"]["auc"] == 1.
    assert probe.compare(train, test)["metrics"] == metrics

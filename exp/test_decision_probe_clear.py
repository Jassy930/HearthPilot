import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import decision_probe_clear as probe
from test_distill_aux import DECKS, clear_game
from test_distill_resume import tiny
from test_opponent_posterior import deck
from test_train_distill import VOCAB
import train_autostone as auto
import train_distill as distill


def test_exposure_ignores_aliases_and_order_and_preserves_observer():
    decks = {k: deck(v) for k, v in {"A #1": "abcde", "A #2": "abcdx", "A #3": "abcdy",
                                      "alias": "edcba", "B": "mnopq", "C": "12345", "D": "vwxyz"}.items()}
    pairs = {11: ("A #1", "B"), 12: ("A #2", "C"), 10: ("B", "alias"), 20: ("C", "A #1"),
             30: ("B", "C"), 40: ("B", "D"), 41: ("B", "A #3")}
    groups = probe.strata(pairs, decks, {40, 41})
    assert groups[10] == ("seen_pair",) * 2
    assert groups[20] == ("new_pair_seen_groups",) * 2
    assert groups[30] == ("new_group_pair",) * 2
    assert groups[40] == ("own_seen/opp_new_archetype", "own_new_archetype/opp_seen")
    assert groups[41] == ("own_seen/opp_variant", "own_variant/opp_seen")


def test_paired_training_runs_strata_and_mismatches(tmp_path, monkeypatch):
    monkeypatch.setattr("deck_pool.decode_deck", deck)
    monkeypatch.setattr("multideck.load_decks", lambda *_: DECKS)
    monkeypatch.setattr(probe, "load_decks", lambda *_: DECKS)
    monkeypatch.setattr(distill, "random_model", tiny)
    teacher = tmp_path / "teacher.pt"
    auto.save_checkpoint(teacher, tiny(5, 1), VOCAB)
    index = tmp_path / "index.pt"
    held = tmp_path / "held.json"
    held.write_text("[12]")
    plan = dict(First=10, Pairs=[[0, 1], [0, 1], [0, 2]], Decks=[
        dict(Label="other", Code="abcde"), dict(Label="mine", Code="fghij"), dict(Label="new", Code="12345")])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    games = [dict(clear_game(), Seed=s, Seat=seat, GroupId=0, Opponent="new" if s == 12 else "mine")
             for s in (10, 11, 12) for seat in (1, 2)]
    for game in games:
        game["EotSamples"][-1]["State"]["Tokens"] = game["EotSamples"][3]["State"]["Tokens"]
    monkeypatch.setitem(DECKS, "new", DECKS["mine"])
    (tmp_path / "rollout-0.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    for name, options in (("base", []), ("clear", ["--aux-task", "board-clear"])):
        argv = ["train_distill.py", "--student", "multideck", "--mask-hand-age", "--public-history", "public_counts",
                "--collector", str(teacher), "--offline-dirs", str(tmp_path), "--batch-games", "2",
                "--holdout-seeds", str(held), "--data-index", str(index), "--out", str(tmp_path / name), *options]
        with patch.object(sys, "argv", argv):
            distill.main()
    args = SimpleNamespace(offline_dirs=[tmp_path], holdout_seeds=held, data_index=index, device="cpu",
                           baseline=tmp_path / "base", candidate=tmp_path / "clear", batch_games=2,
                           split="val", evaluate=True, bf16=False, in_turn_vf_weight=.25, turn0_weight=1.5)
    val = probe.run(args)["metrics"]
    assert val["all"] == val["seen_pair"]
    assert val["all"]["candidate"]["rows"] == 12
    assert val["at_risk"]["candidate"]["rows"] == 6
    assert val["at_risk"]["empty_from_2"]["rows"] == 4
    assert val["at_risk"]["empty_from_2"]["positives"] == 2
    json.dumps(val, allow_nan=False)
    assert val["all"]["value_loss_delta"]["ci95"] is None
    args.split = "holdout"
    report = probe.run(args)["metrics"]
    for k in ("own_seen/opp_new_archetype", "own_new_archetype/opp_seen"):
        assert report[k]["empty_from_2"]["rows"] == 2
    args.candidate = args.baseline
    with pytest.raises(ValueError, match="matched public"):
        probe.run(args)

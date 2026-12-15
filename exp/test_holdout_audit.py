from collections import Counter
import json
from types import SimpleNamespace

import pytest
import torch

import deck_pool
from distill_data import prepare_data
import holdout_audit as audit
import train_autostone as auto


@pytest.fixture
def schedule(tmp_path, monkeypatch):
    def deck(code):
        return deck_pool.Deck(2, "MAGE", Counter(code), Counter(), Counter())

    monkeypatch.setattr(deck_pool, "decode_deck", deck)
    # A4 与 A6 只通过未实际出场的 A5 相连。A3 是 A2 的改名牌表。
    codes = {"A #1": "abcdef", "A #2": "abcdeg", "A #3": "abcdeg", "A #4": "uvwxyz",
             "A #5": "uvwxij", "A #6": "uvijkl", "B #1": "mnopqr", "C #1": "012345"}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(First=10, Decks=[dict(Label=k, Code=v) for k, v in codes.items()],
                                    Pairs=[[0, 7], [7, 0], [0, 1], [2, 1], [0, 3], [5, 7], [6, 0], [0, 7]])))
    return SimpleNamespace(training=[plan], exact=["A #2"], group=["A #5"], archetype=["B"],
                           out=tmp_path / "split", data_index=None)


def test_exact_alias_closure_and_population(schedule):
    report = audit.run(schedule)
    assert report["games"] == dict(train=4, val=2, holdout=10)
    assert report["held_decks"] == dict(exact=1, group=2, archetype=1, seen=2)
    assert report["held_pairs"]["exact+exact"] == 1
    assert deck_pool.read_holdout(schedule.out / "held.json") == set(range(12, 17))
    assert json.loads((schedule.out / "population.json").read_text()) == {"A #1": "abcdef", "C #1": "012345"}
    with pytest.raises(FileExistsError):
        audit.run(schedule)
    schedule.exact.append("A #4")
    with pytest.raises(ValueError, match="training neighbor"):
        audit.run(schedule)


def test_duplicate_aliases_must_not_reweight_the_training_pool(schedule):
    schedule.exact = []
    with pytest.raises(ValueError, match="reweight"):
        audit.run(schedule)


def test_index_rechecks_both_seats_physical_offsets_and_training_only_stats(schedule, tmp_path):
    audit.run(schedule)
    held = schedule.out / "held.json"
    pairs = deck_pool.read_plans(schedule.training, {})
    games = []
    for seed, (a, b) in pairs.items():
        for seat in (1, 2):
            state = dict(Dense128=[seed if seed in (11, 17) else 1000] * 128)
            games.append(dict(Seed=seed, Seat=seat, GroupId=0, Primary=a, Opponent=b, Winner=seat,
                              Steps=[dict(State=state)], EotSamples=[dict(State=state)], Turn0Samples=[]))
    path = tmp_path / "rollout-0.jsonl"
    path.write_text("".join(json.dumps(g) + "\n" for g in games))
    schedule.data_index = tmp_path / "data.pt"
    args = SimpleNamespace(offline_dirs=[tmp_path], holdout_seeds=held, evaluate=False, data_index=schedule.data_index)
    cfg = auto.AutoConfig(mask_hand_age=True, mask_eot_dead_features=True, eot_mask_version=3)
    stats = SimpleNamespace(config=cfg, dense_mean=torch.zeros(128), dense_std=torch.ones(128))
    prepare_data(args, stats)
    assert stats.dense_mean[[0, 76, 84, 107]].tolist() == [14., 7., 0., 7.]
    saved = tmp_path / "population.json"
    for text in ("{}", json.dumps({"A #2": "abcdeg", "C #1": "012345"})):
        saved.write_text(text)
        with pytest.raises(ValueError, match="population"):
            audit.run(schedule)
    saved.write_bytes((schedule.out / "population.json").read_bytes())
    assert audit.run(schedule)["verified_index"]
    index = torch.load(schedule.data_index, weights_only=True)
    index["mean"][0] = 99
    torch.save(index, schedule.data_index)
    with pytest.raises(ValueError, match="normalization"):
        audit.run(schedule)
    # 留下正确的种子号和分片标记，只把训练偏移指向留出局。
    index["mean"][0] = 14
    index["splits"][0][0] = (0, index["splits"][2][0][1], 11)
    torch.save(index, schedule.data_index)
    with pytest.raises(ValueError, match="split offsets"):
        audit.run(schedule)
    held.write_text("[12]")
    with pytest.raises(ValueError, match="Saved holdout"):
        audit.run(schedule)

"""合成四局重复，核对不同训练轮次也共享排表及实际先手。"""

import json
import shutil

import pytest

from duel_repeats import run
from test_duel_generalization import schedule


@pytest.fixture
def repeats(schedule, tmp_path):
    training, held, dirs = schedule
    pairs = [(42, *dirs)]
    for seed in (43, 44):
        pairs.append((seed, *(shutil.copytree(d, tmp_path / str(seed) / d.name) for d in dirs)))
    return dict(training=training, holdout_seeds=held, pair=pairs, opponent="fixed", conditions="test")


def test_repeated_pairs_keep_the_same_interval_and_draws_do_not_count_as_wins(repeats):
    result = run(**repeats)
    one = result["by_declared_training_seed"]["42"]
    assert result["seeds"] == 8 and result["games_per_model"] == 32
    assert result["delta"] == one["delta"] == .5 and result["ci95"] == one["ci95"]
    assert result["training_sd"] == 0 and one["base"]["draws"] == 32
    assert one["candidate"]["first_deck_winrate"] == .75 and one["candidate"]["second_deck_winrate"] == .25
    _, a, b = repeats["pair"][1]
    repeats["pair"][1:] = [(43, b, a)]
    opposite = run(**repeats)
    assert opposite["training_sd"] > 0 and opposite["ci95"] == [0., 0.]


@pytest.mark.parametrize("failure", ["initiative", "population", "plan", "directory", "training seeds"])
def test_individually_paired_but_different_across_repetitions(repeats, failure):
    pairs = repeats["pair"]
    _, a, b = pairs[-1]
    if failure == "directory":
        pairs[-1] = (44, a, pairs[0][2])
    elif failure == "training seeds":
        pairs[-1] = (42, a, b)
    else:
        for folder in (a, b):
            if failure == "initiative":
                for path in folder.glob("*.jsonl"):
                    path.write_text(path.read_text().replace('"FirstSeat": 1', '"FirstSeat": 2'))
            elif failure == "population":
                (folder / "population.json").write_text('{"other":"abc"}')
            else:
                path = folder / "plan.json"
                plan = json.loads(path.read_text())
                plan["Decks"].append(dict(Label="unused", Code="abc"))
                path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match=failure):
        run(**repeats)

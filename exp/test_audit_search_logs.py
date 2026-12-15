import json

import pytest

from audit_search_logs import audit


def write_shard(folder, stem, games, rejected=""):
    (folder / f"{stem}.jsonl").touch()
    stats = json.dumps(dict(games=games, errors=0, valid=games))
    (folder / f"{stem}.log").write_text(
        f"AutoStone opponent hand age: masked\n{rejected}{stats}\nAutoStone bench client cache slot=0\n")


def test_same_game_can_have_rejections_in_both_directions(tmp_path):
    (tmp_path / "plan.json").write_text('{"First": 17, "Pairs": [[0,1],[0,1],[1,0]]}')
    (tmp_path / "duel.json").touch()
    row = "GUMBEL_REJECT seed=18 primary=2 group=0 worlds=1 actions=3 first actor=1 turn=4\n"
    for direction in ("primary", "opponent"):
        write_shard(tmp_path, direction + "-0", 2)
        write_shard(tmp_path, direction + "-1", 4, row)
    result = audit(tmp_path)
    assert [result[k] for k in ("games", "affected_games", "worlds", "actions")] == [12, 2, 2, 6]
    assert [f["round"] for f in result["observed"]] == ["primary", "opponent"]
    for bad in (row * 2, row.replace("seed=18", "seed=17"), row.replace("group=0", "group=1")):
        write_shard(tmp_path, "opponent-1", 4, bad)
        with pytest.raises(ValueError, match="rejection"):
            audit(tmp_path)


def test_rollout_logs_require_completion_and_the_saved_pool(tmp_path):
    (tmp_path / "plan.json").write_text('{"First": 0, "Pairs": [[0,0]]}')
    write_shard(tmp_path, "rollout-0", 1)
    with pytest.raises(ValueError, match="Incomplete"):
        audit(tmp_path)
    write_shard(tmp_path, "rollout-0", 2)
    (tmp_path / "rollout-0.jsonl").rename(tmp_path / "rollout-0.jsonl.zst")
    assert audit(tmp_path)["observed"] == []
    (tmp_path / "population.json").write_text('{"a":"1"}')
    with pytest.raises(ValueError, match="population"):
        audit(tmp_path)
    (tmp_path / "rollout-0.jsonl").touch()
    with pytest.raises(ValueError, match="duplicate"):
        audit(tmp_path)

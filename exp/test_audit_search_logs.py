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


def test_same_rejection_total_can_mean_one_fallback_or_two_partial_searches(tmp_path):
    (tmp_path / "plan.json").write_text('{"First": 17, "Pairs": [[0,1]]}')
    (tmp_path / "duel.json").touch()
    game = "seed=17 primary=2 group=0"
    where = "actor=1 turn=25 cursor=159 recorded=0 root=0 depth=0"
    total = f"GUMBEL_REJECT {game} worlds=0 actions=64 first {where}\n"
    root = f"GUMBEL_ROOT_REJECT {game} {where} worlds=0 "
    full = root + "actions=64 decision=41 budget=64 attempts=64 visits=0 fallback=1 timed=0\n"
    partial = root + "actions=1 decision=41 budget=64 attempts=64 visits=63 fallback=0 timed=0\n"
    other = root.replace("actor=1", "actor=2") + "actions=63 decision=41 budget=64 attempts=64 visits=1 fallback=0 timed=0\n"
    write_shard(tmp_path, "primary-0", 2, total + full)
    write_shard(tmp_path, "opponent-0", 2, total + partial + other)
    original = audit(tmp_path)
    assert original["actions"] == 128 and "roots" not in original
    result = audit(tmp_path, roots=True)
    counts = result.pop("roots")
    assert result == original
    assert [counts[key] for key in ("reported", "fallbacks", "full_rejections", "with_visits")] == [3, 1, 1, 2]
    assert [r["round"] for r in counts["observed"]] == ["primary", "opponent", "opponent"]
    write_shard(tmp_path, "primary-0", 2, total)
    legacy = audit(tmp_path, roots=True)["roots"]
    assert legacy["unreported_games"] == 1 and legacy["reported"] == 2
    for bad in (partial, full + full, full.replace("visits=0", "visits=1"), full.replace("actor=1", "actor=2")):
        write_shard(tmp_path, "primary-0", 2, total + bad)
        with pytest.raises(ValueError, match="rejection"):
            audit(tmp_path, roots=True)


def test_separate_partial_search_from_world_failure_and_timeout(tmp_path):
    (tmp_path / "plan.json").write_text('{"First": 17, "Pairs": [[0,1]]}')
    game = "seed=17 primary=1 group=0"
    first = "actor=1 turn=13 cursor=54 recorded=50 root=15 depth=0"
    total = f"GUMBEL_REJECT {game} worlds=1 actions=55 first {first}\n"
    prefix = f"GUMBEL_ROOT_REJECT {game} "
    # 首三处沿用实测的 4、48、1 次拒绝分布。预算、访问和其余事件为合成数据。
    rows = [
        f"{first} worlds=0 actions=4 decision=24 budget=16 attempts=16 visits=12 fallback=0 timed=0",
        "actor=1 turn=15 cursor=69 recorded=62 root=2 depth=0 worlds=0 actions=48 "
        "decision=30 budget=64 attempts=64 visits=16 fallback=0 timed=0",
        "actor=1 turn=17 cursor=83 recorded=74 root=1 depth=0 worlds=0 actions=1 "
        "decision=36 budget=16 attempts=16 visits=15 fallback=0 timed=0",
        "actor=1 turn=17 cursor=84 recorded=75 root=-1 depth=-1 worlds=1 actions=0 "
        "decision=37 budget=16 attempts=0 visits=0 fallback=1 timed=0",
        "actor=1 turn=17 cursor=85 recorded=76 root=3 depth=0 worlds=0 actions=2 "
        "decision=38 budget=16 attempts=2 visits=0 fallback=1 timed=1",
    ]
    write_shard(tmp_path, "rollout-0", 2, total + "".join(prefix + row + "\n" for row in rows))
    counts = audit(tmp_path, roots=True)["roots"]
    assert [counts[key] for key in ("reported", "fallbacks", "full_rejections", "with_visits")] == [5, 2, 0, 3]

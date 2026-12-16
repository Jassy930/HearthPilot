import json

import pytest

from audit_rollouts import summarize
from audit_search_logs import audit
from test_audit_search_logs import write_shard
from test_deck_pool import encode


def chunk(path, seed, partial=False):
    path.mkdir()
    decks = [dict(Label=str(i), Code=encode(0, 1, 2, 1, 637, 1, i, 0, 0)) for i in (8, 9)]
    (path / "plan.json").write_text(json.dumps(dict(First=seed, Decks=decks, Pairs=[[0, 1]])))
    log = f"GUMBEL_REJECT seed={seed} primary=1 group=0 worlds=0 actions=5 first actor=2 turn=4\n"
    write_shard(path, "rollout-0", 2, log if partial else "")
    summary = dict(games=2, steps=6, search_steps=4, search_visits=59 if partial else 64)
    audit = dict(summary=summary, other=dict(at16=2 if partial else 4),
                 privacy=dict(violations={}, coverage=dict(games=2, Steps=6, Turn0Samples=4,
                                                          EotSamples=2, frozen_rows=12)))
    if partial:
        audit["unusual_visits"] = [dict(seed=seed, primary=1, group=0, index=i, visits=14-i) for i in range(2)]
    (path / "checked.json").write_text(json.dumps(summary))
    (path / "audit.json").write_text(json.dumps(audit))
    return path


def test_split_by_seed_and_distinguish_games_decisions_and_actions(tmp_path):
    a = chunk(tmp_path / "a", 19)
    b = chunk(tmp_path / "b", 20, True)
    result = summarize([a, b], 19, 4)
    assert result["train"]["games"] == result["validation"]["games"] == 2
    assert result["train"]["rejected_games"] == 0
    assert result["validation"] == dict(games=2, rejected_games=1, actions=5, worlds=0,
                                        unusual_steps=2, unvisited_steps=0)
    assert result["totals"]["visits"] == 123 and result["decks"] == 2
    assert result["totals"]["flagged_steps_without_logged_rejection"] == 0
    for dirs in ([a, a], [b, a], [a]):
        with pytest.raises(ValueError, match="Expected"):
            summarize(dirs, 19, 4)


def test_no_silent_drop_of_unmatched_anomalies_or_corrupt_checks(tmp_path):
    p = chunk(tmp_path / "a", 21, True)
    write_shard(p, "rollout-0", 2)
    assert summarize([p], 21, 2)["totals"]["flagged_steps_without_logged_rejection"] == 2
    path = p / "audit.json"
    original = path.read_text()
    data = json.loads(original)
    data["other"]["zstd"] = 53
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Compressed size"):
        summarize([p], 21, 2)
    for key, value in (("violations", {"hand_age": 1}), ("frozen_rows", 11),
                       ("at16", 4), ("index", 0), ("seed", 22), ("games", 8)):
        a = json.loads(original)
        for part in (a["summary"], a["other"], a["privacy"], a["privacy"]["coverage"], a["unusual_visits"][1]):
            if key in part:
                part[key] = value
                break
        path.write_text(json.dumps(a))
        with pytest.raises(ValueError):
            summarize([p], 21, 2)


def test_distinguish_two_decisions_in_one_rejected_game(tmp_path):
    p = chunk(tmp_path / "train", 19, True)
    game = "seed=19 primary=1 group=0"
    where = "actor=2 turn=4 cursor=6 recorded=0 root=0 depth=1"
    log = (f"GUMBEL_REJECT {game} worlds=0 actions=2 first {where}\n"
           f"GUMBEL_ROOT_REJECT {game} {where} worlds=0 actions=2 "
           "decision=1 budget=16 attempts=16 visits=14 fallback=0 timed=0\n")
    write_shard(p, "rollout-0", 2, log)
    report = p / "audit.json"
    data = json.loads(report.read_text())
    data["roots"] = audit(p, roots=True)["roots"]
    report.write_text(json.dumps(data))
    result = summarize([p], 19, 2)
    assert result["totals"]["flagged_steps_without_logged_rejection"] == 0
    assert result["totals"]["flagged_steps_without_rejected_root"] == 1
    assert result["train"]["rejected_roots_with_visits"] == 1
    assert result["validation"]["rejected_roots"] == 0
    with pytest.raises(ValueError, match="Mixed per-root"):
        summarize([p, chunk(tmp_path / "val", 20)], 19, 4)
    write_shard(p, "rollout-0", 2, log.replace("recorded=0", "recorded=1"))
    with pytest.raises(ValueError, match="Inconsistent root audit"):
        summarize([p], 19, 2)

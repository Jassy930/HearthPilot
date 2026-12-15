from collections import Counter
import json

import pytest

from audit_training import audit
from check_matchups import check
from decision_probe_privacy import audit as inspect
from test_decision_probe_privacy import fixture
from test_deck_pool import encode


def test_shards_match_both_independent_checks_and_reject_cross_shard_duplicates(tmp_path):
    decks = [dict(Label=name, Code=encode(0, 1, 2, 1, 637, 1, card, 0, 0))
             for name, card in (("one", 8), ("two", 9))]
    plan = dict(First=31, Decks=decks, Pairs=[[0, 1], [0, 1], [1, 1]])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    pool = tmp_path / "public.json"
    pool.write_text(json.dumps({d["Label"]: d["Code"] for d in decks}))
    lines = []
    for seed, (a, b) in enumerate(plan["Pairs"], plan["First"]):
        for seat in (1, 2):
            game = dict(fixture(), Seed=seed, Seat=seat, Winner=seat, GroupId=0,
                        Primary=decks[a]["Label"], Opponent=decks[b]["Label"])
            for step in game["Steps"]:
                step["Actions"].append(dict(step["Actions"][0], ActionType=3))
                step.update(SearchQ=[0., 1.], SearchVisits=[3, 13], RootValueLogit=0.)
            if seat == 2:
                game["Steps"][0]["State"]["OppPlayed"] = [dict(Id="extra", Count=1)]
            lines.append(json.dumps(game) + "\n")
    paths = [tmp_path / f"rollout-{i}.jsonl" for i in range(2)]
    paths[0].write_text("".join(lines[:2]))
    paths[1].write_text("".join(lines[2:]))
    other = Counter()
    stats = check(plan, lines, 1, audit=other)
    checked = tmp_path / "checked.json"
    checked.write_text(json.dumps(stats))
    expected = inspect([tmp_path], expected=pool, frozen_plays=True)
    assert expected["violations"] == {"frozen_plays": 3}
    assert expected["first"]["frozen_plays"]["seed"] == 31
    for workers in (1, 2):
        assert audit(tmp_path, pool, workers) == dict(summary=stats, other=other, privacy=expected)
    for i in (0, 5):
        game = json.loads(lines[i])
        forced, choice = game["Steps"][:2]
        forced["Actions"].pop()
        choice["SearchVisits"] = [0, 0]
        if i == 5:
            choice["Actions"][1]["SourceCardId"] = "other"
        lines[i] = json.dumps(game) + "\n"
    paths[0].write_text("".join(lines[:2]))
    paths[1].write_text("".join(lines[2:]))
    stats = check(plan, lines, 1)
    assert stats["zero_visit_steps"] == 2
    checked.write_text(json.dumps(stats))
    for workers in (1, 2):
        assert audit(tmp_path, pool, workers)["unvisited"] == [
            dict(seed=31, primary=1, group=0, index=1, seat=2, turn=1, actions=2, source="EDR_449p"),
            dict(seed=33, primary=2, group=0, index=1, seat=2, turn=1, actions=2, source=None),
        ]
    checked.write_text(json.dumps(dict(stats, games=5)))
    with pytest.raises(ValueError, match="native validation"):
        audit(tmp_path, pool)
    paths[1].write_text("".join(lines[:2] + lines[4:]))
    with pytest.raises(ValueError, match="duplicate game"):
        audit(tmp_path, pool)

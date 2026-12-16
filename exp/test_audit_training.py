from collections import Counter
import json

import pytest

from audit_training import audit
from check_matchups import check
from decision_probe_privacy import audit as inspect
from test_audit_search_logs import write_shard
from test_decision_probe_privacy import fixture
from test_deck_pool import encode


def training_game(seed, seat, primary, opponent, first):
    game = dict(fixture(), Seed=seed, Seat=seat, Winner=seat, GroupId=0, Primary=primary, Opponent=opponent)
    for field in ("Turn0Samples", "Steps", "EotSamples"):
        for row in game[field]:
            row["State"]["Dense128"][33] = float(row["Seat"] == first)
    for step in game["Steps"]:
        step["Actions"].append(dict(step["Actions"][0], ActionType=3))
        step.update(SearchQ=[0., 1.], SearchVisits=[3, 13], RootValueLogit=0.)
    return game


def test_default_search_checks_each_choice_even_when_total_visits_match(tmp_path):
    decks = [dict(Label=name, Code=encode(0, 1, 2, 1, 637, 1, card, 0, 0))
             for name, card in (("one", 8), ("two", 9))]
    plan = dict(First=9000028, Decks=decks, Pairs=[[0, 1]])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    pool = tmp_path / "public.json"
    pool.write_text(json.dumps({d["Label"]: d["Code"] for d in decks}))
    games = [training_game(plan["First"], seat, "one", "two", first=1) for seat in (1, 2)]
    # 只复用实测首步的访问、分数和实选下标。带噪声的采集允许实选低于最高 Q。
    first, partial, forced, early = games[0]["Steps"]
    first["Actions"].append(first["Actions"][0].copy())
    first.update(ChosenIdx=2, SearchVisits=[2, 7, 7], SearchQ=[1.234375, 1.296875, 1.2734375])
    partial.update(SearchVisits=[15, 0], SearchQ=[1., 0.])
    forced["Actions"].pop()
    for key in ("SearchVisits", "SearchQ", "RootValueLogit"):
        forced.pop(key)
    early.update(SearchVisits=[1, 0], SearchQ=[12., -12.], RootValueLogit=-20.)
    games[1]["Steps"][0].update(SearchVisits=[0, 0], SearchQ=[12., 12.], RootValueLogit=13.)
    games[1]["Steps"][1].update(SearchVisits=[32, 32])
    game = "seed=9000028 primary=1 group=0"
    where = "actor=2 turn=1 cursor=2 recorded=1 root=1 depth=0"
    write_shard(tmp_path, "rollout-0", 2,
                f"GUMBEL_REJECT {game} worlds=0 actions=1 first {where}\n"
                f"GUMBEL_ROOT_REJECT {game} {where} worlds=0 actions=1 "
                "decision=2 budget=16 attempts=16 visits=15 fallback=0 timed=0\n")

    def save():
        lines = [json.dumps(g) + "\n" for g in games]
        (tmp_path / "rollout-0.jsonl").write_text("".join(lines))
        (tmp_path / "checked.json").write_text(json.dumps(check(plan, lines, 1)))

    save()
    result = audit(tmp_path, pool, default_search=True)
    assert result["other"]["default_search_steps"] == 7 and result["roots"]["reported"] == 1
    assert len(result["unvisited"]) == len(result["unusual_visits"]) == 1
    for change, problem in (
        (dict(SearchVisits=[16, 0, 0]), "unvisited choice"),
        (dict(SearchVisits=[2, 0, 14]), "unvisited Q"),
        (dict(SearchQ=[-13., 0., 0.]), "Q outside"),
        (dict(SearchVisits=[2, 6, 7], SearchQ=[12., 1., 0.]), "unexplained visit count"),
        (dict(SearchVisits=[2, 6, 57], SearchQ=[0., 1., 12.]), "unexplained visit count"),
    ):
        games[0]["Steps"][0] = dict(first, **change)
        save()
        legacy = audit(tmp_path, pool, roots=True)
        assert "default_search_steps" not in legacy["other"]
        if problem == "unvisited choice":
            assert legacy["summary"] == result["summary"]
        with pytest.raises(ValueError, match=problem + ".*at seed 9000028, primary 1, step 0"):
            audit(tmp_path, pool, default_search=True)


def test_initiative_follows_planned_decks_after_seat_swap(tmp_path):
    decks = [dict(Label=name, Code=encode(0, 1, 2, 1, 637, 1, card, 0, 0))
             for name, card in (("plain", 8), ("aya", 125989))]
    plan = dict(First=31, Decks=decks, Pairs=[[0, 1], [1, 0], [1, 1], [0, 0]])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    pool = tmp_path / "public.json"
    pool.write_text(json.dumps({d["Label"]: d["Code"] for d in decks}))
    games = []
    for seed, (a, b), first in zip(range(31, 35), plan["Pairs"], [(1, 2), (2, 1), (1, 1), (1, 1)], strict=True):
        for seat in (1, 2):
            games.append(training_game(seed, seat, decks[a]["Label"], decks[b]["Label"], first[seat - 1]))
    shard = tmp_path / "rollout-0.jsonl"
    lines = [json.dumps(g) + "\n" for g in games]
    shard.write_text("".join(lines))
    stats = check(plan, lines, 1, audit=Counter())
    (tmp_path / "checked.json").write_text(json.dumps(stats))
    result = audit(tmp_path, pool)
    assert result["summary"] == stats and not result["privacy"]["violations"]
    # 两座整局一起翻转，单靠开局与后续的一致性检查无法发现。
    for i in (1, 4, 6):
        bad = lines.copy()
        for field in ("Turn0Samples", "Steps", "EotSamples"):
            for row in games[i][field]:
                row["State"]["Dense128"][33] = 1 - row["State"]["Dense128"][33]
        bad[i] = json.dumps(games[i]) + "\n"
        assert check(plan, bad, 1, audit=Counter()) == stats
        shard.write_text("".join(bad))
        with pytest.raises(ValueError, match="Wrong opening initiative"):
            audit(tmp_path, pool)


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
            game = training_game(seed, seat, decks[a]["Label"], decks[b]["Label"], first=1)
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
    clean = tmp_path / "clean"
    audit(tmp_path, pool, deck_review=clean)
    assert not list(clean.iterdir())
    with pytest.raises(FileExistsError):
        audit(tmp_path, pool, deck_review=clean)
    for i, card in ((2, "JAIL_EVENT_100t"), (5, "other")):
        game = json.loads(lines[i])
        game["Steps"][3]["OppDeckCounts"][0]["Id"] = card
        lines[i] = json.dumps(game) + "\n"
    paths[1].write_text("".join(lines[2:]))
    expected = audit(tmp_path, pool)
    assert expected["privacy"]["review"] == {"deck_alias": 1, "deck_excess": 1}
    for workers in (1, 2):
        review = tmp_path / f"review-{workers}"
        assert audit(tmp_path, pool, workers, deck_review=review) == expected
        assert sorted(p.name for p in review.iterdir()) == ["rollout-1.csv", "rollout-1.jsonl"]
        assert (review / "rollout-1.jsonl").read_text() == lines[2] + lines[5]
        assert len((review / "rollout-1.csv").read_text().splitlines()) == 3
    for i in (0, 5):
        game = json.loads(lines[i])
        forced, choice = game["Steps"][:2]
        forced["Actions"].pop()
        choice["SearchVisits"] = [0, 0]
        if i == 5:
            choice["Actions"][1]["SourceCardId"] = "other"
        lines[i] = json.dumps(game) + "\n"
    for i, (visits, scores) in enumerate((
            ([0, 13], [12., 1.]), ([3, 0], [12., 1.]), ([32, 32], [1., 2.]), ([65, 0], [12., 1.])), 1):
        game = json.loads(lines[i])
        game["Steps"][1].update(SearchVisits=visits, SearchQ=scores)
        lines[i] = json.dumps(game) + "\n"
    paths[0].write_text("".join(lines[:2]))
    paths[1].write_text("".join(lines[2:]))
    stats = check(plan, lines, 1)
    assert stats["zero_visit_steps"] == 2
    checked.write_text(json.dumps(stats))
    for workers in (1, 2):
        result = audit(tmp_path, pool, workers)
        assert result["unvisited"] == [
            dict(seed=31, primary=1, group=0, index=1, seat=2, turn=1, actions=2, source="EDR_449p"),
            dict(seed=33, primary=2, group=0, index=1, seat=2, turn=1, actions=2, source=None),
        ]
        assert [(r["seed"], r["primary"], r["index"], r["visits"]) for r in result["unusual_visits"]] == [
            (31, 2, 1, 13), (33, 1, 1, 65)]
        other = result["other"]
        assert other["other_q12"] == 1 and other["at64"] == 1
        assert other["at16"] + other["at64"] + other["other_q12"] + len(result["unusual_visits"]) == stats["search_steps"]
    write_shard(tmp_path, "rollout-0", 2)
    game = "seed=33 primary=2 group=0"
    where = "actor=2 turn=1 cursor=2 recorded=1 root=0 depth=2"
    failure = f"GUMBEL_REJECT {game} worlds=0 actions=16 first {where}\n"
    detail = (f"GUMBEL_ROOT_REJECT {game} {where} worlds=0 actions=16 "
              "decision=2 budget=16 attempts=16 visits=0 fallback=1 timed=0\n")
    # 最后一手是座 1 的第一次操作，座 2 的强制动作和选择均不计入它的序号。
    last = (f"GUMBEL_ROOT_REJECT {game} actor=1 turn=2 cursor=5 recorded=3 root=-1 depth=-1 "
            "worlds=1 actions=0 decision=1 budget=16 attempts=16 visits=16 fallback=0 timed=0\n")
    write_shard(tmp_path, "rollout-1", 4, failure.replace("worlds=0", "worlds=1") + detail + last)
    roots = audit(tmp_path, pool, workers=2, roots=True)["roots"]
    assert roots["reported"] == 2 and roots["full_rejections"] == 1
    write_shard(tmp_path, "rollout-1", 4, failure)
    with pytest.raises(ValueError, match="Missing per-root"):
        audit(tmp_path, pool, roots=True)
    for before, after in (("recorded=1", "recorded=-1"), ("actor=2", "actor=1"), ("root=0", "root=2"),
                          ("cursor=2", "cursor=1"), ("decision=2", "decision=1"),
                          ("visits=0 fallback=1", "visits=1 fallback=0")):
        write_shard(tmp_path, "rollout-1", 4, (failure + detail).replace(before, after))
        with pytest.raises(ValueError, match="rejected search|Rejected search"):
            audit(tmp_path, pool, roots=True)
    checked.write_text(json.dumps(dict(stats, games=5)))
    with pytest.raises(ValueError, match="native validation"):
        audit(tmp_path, pool)
    paths[1].write_text("".join(lines[:2] + lines[4:]))
    with pytest.raises(ValueError, match="duplicate game"):
        audit(tmp_path, pool)

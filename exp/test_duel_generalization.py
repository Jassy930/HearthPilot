"""构筑分组只用排表，胜率差在锁定后按种子和无序配对分别汇总。"""

from collections import Counter
import json
from types import SimpleNamespace

import pytest

import deck_pool
import duel_generalization as probe
import holdout_audit


@pytest.fixture
def schedule(tmp_path, monkeypatch):
    def deck(code):
        return deck_pool.Deck(2, "MAGE", Counter(code), Counter(), Counter())

    monkeypatch.setattr(deck_pool, "decode_deck", deck)
    codes = {"A #1": "abcde", "A #2": "abcdx", "A #3": "abcdy", "A #4": "klmno",
             "B #1": "fghij", "C #1": "pqrst", "D #1": "12345", "A #99": "edcba"}
    decks = [dict(Label=k, Code=v) for k, v in codes.items()]
    train = tmp_path / "plan.json"
    train.write_text(json.dumps(dict(First=10, Decks=decks,
                                     Pairs=[[5, 7], [0, 4], [1, 5], [2, 4], [3, 4], [6, 5]])))
    split = tmp_path / "split"
    holdout_audit.run(SimpleNamespace(training=[train], out=split, exact=["A #3"], group=["A #4"],
                                      archetype=["D"], data_index=None))
    population = (split / "population.json").read_bytes()
    (tmp_path / "population.json").write_bytes(population)
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    pairs = [[4, 7], [5, 0], [0, 5], [4, 5], [4, 2], [3, 4], [6, 5], [6, 2]]
    for folder in (baseline, candidate):
        folder.mkdir()
        (folder / "plan.json").write_text(json.dumps(dict(First=100, Decks=decks, Pairs=pairs)))
        (folder / "population.json").write_bytes(population)
        for swap, role in enumerate(("primary", "opponent")):
            rows = []
            for seed, (a, b) in enumerate(pairs, 100):
                for seat in (1, 2):
                    holder = 3 - seat if swap else seat
                    win = seed in (101, 102) or (seed >= 104 and not swap)
                    winner = (holder if win else 3 - holder) if folder == candidate else 0
                    rows.append(dict(Seed=seed, Seat=seat, Winner=winner, FirstSeat=1, Steps=1, Turns=2,
                                     Primary=decks[a]["Label"], Opponent=decks[b]["Label"], AvgDecisionMs=5))
            if folder == candidate:
                rows.reverse()
            (folder / f"{role}-0.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return [train], split / "held.json", (baseline, candidate)


def test_default_only_reads_plans_and_ordinary_validation(schedule):
    training, held, (base, _) = schedule
    (base / "primary-0.jsonl").write_text("do not read")
    val = probe.run(training, held)
    assert val["source"] == "validation" and val["seeds"] == 1 and val["training_seeds"] == 2
    assert "new_pair_no_validation" not in val
    assert val["segments"] == {"new_pair_seen_groups": dict(seeds=1, pairs=1, directions=2)}
    preview = probe.run(training, held, plan=base / "plan.json")
    assert not preview["scored"] and "winrate" not in json.dumps(preview)
    assert preview["new_pair"] == dict(seeds=3, pairs=2, directions=6)
    assert preview["new_pair_no_validation"] == dict(seeds=1, pairs=1, directions=2)
    assert preview["segments"]["seen_pair"]["seeds"] == 1
    assert sum(c["directions"] for c in preview["segments"].values()) == 16
    with pytest.raises(ValueError, match="overlaps"):
        probe.run(training, held, plan=training[0])


def test_paired_duels_separate_unseen_roles_and_repeated_pairs(schedule):
    training, held, runs = schedule
    result = probe.run(training, held, locked_runs=runs)
    assert result["scored"] and result["source"] == "independent"
    new, groups = result["new_pair"], result["segments"]
    assert new["games"] == 12 and new["baseline"]["draws"] == 12
    assert new["candidate"]["wins"] == 8
    assert new["delta"]["mean"] == pytest.approx(2 / 3)
    assert new["delta"]["ci95"] == pytest.approx([(2 - 1.96) / 3, 1.])
    assert new["delta_per_pair"]["mean"] == .5
    strict = result["new_pair_no_validation"]
    assert strict["games"] == 4 and strict["candidate"]["wins"] == 0
    assert strict["delta"] == dict(mean=0., ci95=None)
    assert groups["new_pair_seen_groups"]["delta"]["mean"] == 1.
    assert groups["new_group_pair"]["delta"]["ci95"] is None
    assert groups["own_seen/opp_variant"]["candidate"]["winrate"] == 1.
    assert groups["own_variant/opp_seen"]["candidate"]["winrate"] == 0.
    for name in ("own_new_group/opp_seen", "own_new_archetype/opp_seen", "own_new_archetype/opp_variant"):
        assert groups[name]["games"] == 2 and groups[name]["delta"]["mean"] == 1.
    assert sum(g["games"] for g in groups.values()) == 32
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("failure, error", [
    ("population", "population"), ("alias", "reweight"), ("plan", "evaluation plan"),
    ("missing", "Missing duels"), ("clock", "fixed-search"), ("mulligan", "fixed-search"),
    ("first", "Different initiative"), ("no_first", "Missing or invalid initiative"),
])
def test_reject_incomparable_duels(schedule, failure, error):
    training, held, runs = schedule
    folder = runs[1]
    if failure == "population":
        (folder / "population.json").write_text("{}")
    elif failure == "alias":
        plan = json.loads(training[0].read_text())
        plan["Pairs"].append([7, 4])
        training[0].write_text(json.dumps(plan))
    elif failure == "plan":
        (folder / "plan.json").write_text(training[0].read_text())
    elif failure in ("first", "no_first"):
        for path in folder.glob("*.jsonl"):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                if failure == "first":
                    row["FirstSeat"] = 2
                else:
                    del row["FirstSeat"]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        path = folder / "opponent-0.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if failure == "missing":
            rows.pop()
        elif failure == "clock":
            rows[0]["ScheduledTurnMs"] = 100
        else:
            rows[0]["MulliganTrial"] = {}
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=error):
        probe.run(training, held, locked_runs=runs)


@pytest.mark.parametrize("change", ["unused", "drop", "reorder", "both"])
def test_locked_runs_check_full_inventory_before_reading_scores(schedule, monkeypatch, change):
    training, held, runs = schedule
    original = runs[0] / "plan.json"
    registered = original.parent.parent / "preview" / "registered.json"
    registered.parent.mkdir()
    registered.write_bytes(original.read_bytes())
    plan = json.loads(original.read_text())
    if change == "unused":
        plan["Decks"].append(dict(Label="E #1", Code="67890"))
    elif change == "drop":
        # A #2 在本次实战排表中未被抽中。
        plan["Decks"].pop(1)
        plan["Pairs"] = [[i - int(i > 1) for i in pair] for pair in plan["Pairs"]]
    else:
        plan["Decks"].reverse()
        plan["Pairs"] = [[len(plan["Decks"]) - 1 - i for i in pair] for pair in plan["Pairs"]]
    for folder in (runs if change == "both" else runs[1:]):
        changed = folder / "plan.json"
        changed.write_text(json.dumps(plan))
        assert deck_pool.read_plan(changed, {}) == deck_pool.read_plan(registered, {})
    monkeypatch.setattr(probe, "records", lambda _: pytest.fail("read scores before validating plans"))
    with pytest.raises(ValueError, match="evaluation plan"):
        probe.run(training, held, plan=registered if change == "both" else None, locked_runs=runs)


def test_registered_plan_does_not_require_a_population_beside_it(schedule):
    training, held, runs = schedule
    registered = runs[0].parent / "preview" / "registered.json"
    registered.parent.mkdir()
    data = json.loads((runs[0] / "plan.json").read_text())
    registered.write_text(json.dumps(data, sort_keys=True, indent=2))
    assert probe.run(training, held, plan=registered, locked_runs=runs) == probe.run(training, held, locked_runs=runs)

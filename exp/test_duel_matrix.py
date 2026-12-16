"""合成换座对局。两批对局以不同顺序记录，不读取正式成绩。"""

from collections import Counter
import csv
import io
import json

import pytest

import deck_pool
from duel_matrix import main, rows
from duel_report import records


@pytest.fixture
def duel(tmp_path, monkeypatch):
    def deck(code):
        return deck_pool.Deck(2, "DRUID" if code == "b" else "MAGE", Counter(code * 6), Counter(), Counter())

    monkeypatch.setattr(deck_pool, "decode_deck", deck)
    decks = [dict(Label=l, Code=c) for l, c in zip(("Arc #1", "Tree #2", "Spark #3", "Arc #4"), "abcd")]
    train = tmp_path / "plan.json"
    train.write_text(json.dumps(dict(First=10, Decks=decks, Pairs=[[0, 2], [0, 1], [2, 3]])))
    pairs = [[0, 1], [1, 0], [0, 2], [0, 3]]
    student, ref = tmp_path / "student", tmp_path / "ref"
    # 同一格可来自不同的出场轮次，先按候选一方的胜负和填入两座。
    for folder, results in ((student, [("WW", "LD"), ("LL", "WL"), ("WD", "LL"), ("WW", "LD")]),
                            (ref, [("WL", "DD"), ("DL", "LL"), ("LL", "DD"), ("WL", "LL")])):
        folder.mkdir()
        (folder / "plan.json").write_text(json.dumps(dict(First=100, Decks=decks, Pairs=pairs)))
        for swap, prefix in enumerate(("primary", "opponent")):
            games = []
            for i, (a, b) in enumerate(pairs):
                for seat, result in enumerate(results[i][swap], 1):
                    holder = 3 - seat if swap else seat
                    winner = dict(W=holder, L=3 - holder, D=0)[result]
                    times = [dict(Seat=s, Turn=0, Ms=1) for s in (1, 2)]
                    times.extend(dict(Seat=seat, Turn=1, Ms=ms) for ms in (2, 4))
                    times.append(dict(Seat=3 - seat, Turn=2, Ms=8))
                    games.append(dict(Seed=100 + i, Seat=seat, FirstSeat=1, Winner=winner, Turns=2, Steps=2,
                                      Primary=decks[a]["Label"], Opponent=decks[b]["Label"],
                                      AvgDecisionMs=2.99, DecisionTimes=times))
            if folder == ref:
                games.reverse()
            (folder / f"{prefix}-0.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    return dict(run=("student", student), compare_run=("ref", ref), training=[train], opponent="fixed",
                conditions="K16, m4", matrix="class")


def change(folder, update):
    for path in folder.glob("*.jsonl"):
        games = list(records([path]))
        for game in games:
            update(game)
        path.write_text("".join(json.dumps(g) + "\n" for g in games))


def table(duel, **kwargs):
    return {(r["candidate_deck"], r["opponent_deck"]): r for r in rows(**(duel | kwargs))}


def test_directional_rates_use_two_or_four_games_per_seed(duel):
    grid = table(duel)
    assert sum(row["games"] for row in grid.values()) == 16
    a = grid["MAGE", "DRUID"]
    assert (a["seeds"], a["games"], a["wins"], a["losses"], a["draws"]) == (2, 4, 3, 1, 0)
    assert (a["winrate"], a["reference_winrate"], a["delta"]) == (.75, .25, .5)
    assert a["ci95_low"] == pytest.approx(.75 - 1.95996398454 / 4)
    assert (a["ci95_high"], a["delta_low"], a["delta_high"]) == (1., .5, .5)
    assert a["holder_decisions"] == 6 and a["holder_avg_decision_ms"] == pytest.approx(28 / 6)
    reverse = grid["DRUID", "MAGE"]
    assert reverse["draws"] == 1
    assert (reverse["reference_wins"], reverse["reference_losses"], reverse["reference_draws"]) == (0, 1, 3)
    mirror = grid["MAGE", "MAGE"]
    assert (mirror["seeds"], mirror["games"], mirror["draws"]) == (2, 8, 2)
    assert (mirror["winrate"], mirror["delta"], mirror["delta_low"]) == (.375, .25, .25)
    assert (mirror["clock"], mirror["holder_first_timeouts"]) == ("none", None)
    grid = table(duel, matrix="archetype")
    assert grid["Arc", "Arc"]["games"] == 4 and grid["Arc", "Spark"]["games"] == 2
    assert grid["Arc", "Arc"]["ci95_low"] is None and grid["Spark", "Arc"]["delta_high"] is None
    assert grid["Arc", "Spark"]["holder_avg_decision_ms"] == 3
    assert grid["Spark", "Arc"]["holder_avg_decision_ms"] == 8


def test_delta_interval_uses_matched_seed_differences(duel):
    other = duel["compare_run"][1] / "opponent-0.jsonl"
    games = list(records([other]))
    next(g for g in games if g["Seed"] == 101 and g["Seat"] == 1)["Winner"] = 2
    other.write_text("".join(json.dumps(g) + "\n" for g in games))
    cell = table(duel)["MAGE", "DRUID"]
    # 两个种子的差为 1/2 和 0，标准误为 1/4。
    assert cell["delta"] == .25
    assert cell["delta_low"] == pytest.approx(.25 - 1.95996398454 / 4)
    assert cell["delta_high"] == pytest.approx(.25 + 1.95996398454 / 4)


def test_cli_preserves_conditions_and_omits_logs_and_paths(duel, capsys):
    name, folder = duel["run"]
    main(["--run", name, str(folder), "--opponent", "teacher", "--training", str(duel["training"][0]),
          "--conditions", "K16, m4", "--matrix", "class"])
    output = capsys.readouterr().out
    assert str(folder) not in output and "DecisionTimes" not in output and "reference" not in output
    cells = list(csv.DictReader(io.StringIO(output)))
    assert len(cells) == 3
    assert {c["declared_conditions"] for c in cells} == {"K16, m4"}
    assert all([c[k] for k in ("declared_opponent", "first_seed", "eval_seeds", "training_seeds")] ==
               ["teacher", "100", "4", "2"] for c in cells)


def test_full_posthoc_and_scheduled_use_the_correct_clock(duel):
    with pytest.raises(ValueError, match="turn budget"):
        table(duel, budget=True)
    full = table(duel, turn_budget_ms=7)["MAGE", "DRUID"]
    assert (full["search"], full["clock"], full["scoring"], full["wins"]) == ("fixed", "posthoc", "full", 3)
    timed = table(duel, budget=True, turn_budget_ms=7)["MAGE", "DRUID"]
    assert (timed["scoring"], timed["turn_ms"], timed["wins"], timed["delta"]) == ("posthoc", 7, 2, 0)
    assert (timed["holder_first_timeouts"], timed["other_first_timeouts"]) == (2, 2)

    def schedule(r):
        r["ScheduledTurnMs"] = 7
        r["DecisionTimes"][-1]["StoppedForTime"] = True

    change(duel["run"][1], schedule)
    with pytest.raises(ValueError, match="time controls"):
        table(duel, turn_budget_ms=7)
    change(duel["compare_run"][1], schedule)
    actual = table(duel, budget=True)["MAGE", "DRUID"]
    assert (actual["search"], actual["scoring"], actual["wins"]) == ("scheduled", "scheduled", 2)
    assert (actual["holder_search_stops"], actual["other_search_stops"]) == (2, 2)
    change(duel["compare_run"][1], lambda r: r.update(ScheduledTurnMs=8))
    with pytest.raises(ValueError, match="time controls"):
        table(duel)


def test_opening_can_lose_on_time_without_changing_action_costs(duel):
    # 首副牌每回合两次决策共 6 ms，刚好等于预算，另一方的 8 ms 原先才是第一次超时。
    original = table(duel, turn_budget_ms=6, budget=True)["MAGE", "DRUID"]
    assert original["wins"] == 2
    path = duel["run"][1] / "primary-0.jsonl"
    games = list(records([path]))
    games[0]["DecisionTimes"][0]["Ms"] = 6.1
    path.write_text("".join(json.dumps(g) + "\n" for g in games))
    timed = table(duel, turn_budget_ms=6, budget=True)["MAGE", "DRUID"]
    assert (timed["wins"], timed["holder_first_timeouts"], timed["other_first_timeouts"]) == (1, 3, 1)
    assert timed["holder_avg_decision_ms"] == original["holder_avg_decision_ms"]
    assert timed["on_play_wins"] == 0 and timed["delta"] == -.25


def test_same_plan_different_first_player_is_not_paired(duel):
    folder, other = duel["run"][1], duel["compare_run"][1]
    change(other, lambda r: r.update(FirstSeat=2))
    for d in (folder, other):
        assert table(duel, run=(d.name, d), compare_run=None)["MAGE", "DRUID"]["seeds"] == 2
    with pytest.raises(ValueError, match="initiative"):
        table(duel)


def test_holdout_requires_the_same_training_prior(duel):
    train = duel["training"][0]
    held = train.with_name("held.json")
    held.write_text("[12]")
    duel["holdout_seeds"] = held
    with pytest.raises(ValueError, match="training population"):
        table(duel)
    for folder in (train.parent, duel["run"][1], duel["compare_run"][1]):
        (folder / "population.json").write_text(json.dumps({"Arc #1": "a", "Tree #2": "b"}))
    cell = table(duel)["MAGE", "DRUID"]
    assert (cell["training_seeds"], cell["eval_decks"], cell["public_decks"]) == (1, 4, 2)
    (duel["compare_run"][1] / "population.json").write_text("{}")
    with pytest.raises(ValueError, match="public population"):
        table(duel)
    assert table(duel, compare_run=None)["MAGE", "DRUID"]["wins"] == cell["wins"]
    (train.parent / "population.json").unlink()
    with pytest.raises(ValueError, match="training population"):
        table(duel, compare_run=None)


def test_native_summary_always_uses_unadjusted_outcomes(duel):
    native = duel["run"][1] / "duel.json"
    counts = dict(paired_seeds=4, combined=dict(games=16, wins=6, losses=7, draws=3),
                  primary=dict(games=8, wins=5, losses=2, draws=1),
                  opponent=dict(games=8, wins=1, losses=5, draws=2))
    native.write_text(json.dumps(counts))
    assert sum(c["wins"] for c in table(duel, budget=True, turn_budget_ms=7).values()) == 8
    counts["primary"], counts["opponent"] = counts["opponent"], counts["primary"]
    native.write_text(json.dumps(counts))
    with pytest.raises(ValueError, match="native duel result"):
        table(duel)


def test_aya_is_second_even_when_seated_first(duel, monkeypatch):
    decode = deck_pool.decode_deck

    def aya(code):
        d = decode(code)
        if code == "a":
            d.main["JAIL_504"] = 1
        return d

    monkeypatch.setattr(deck_pool, "decode_deck", aya)
    for folder in (duel["run"][1], duel["compare_run"][1]):
        change(folder, lambda r: r.update(FirstSeat=3 - r["Seat"] if r["Primary"] == "Arc #1" else r["Seat"]))
    grid = table(duel)
    assert grid["MAGE", "DRUID"]["on_play_games"] == 0
    assert grid["MAGE", "DRUID"]["on_play_wins"] == 0
    assert grid["DRUID", "MAGE"]["on_play_games"] == 4
    assert grid["DRUID", "MAGE"]["on_play_draws"] == 1


def test_mulligan_only_requires_identical_offers(duel):
    for trial in ("run", "compare_run"):
        for path in duel[trial][1].glob("*.jsonl"):
            games = list(records([path]))
            for g in games:
                seat = g["Seat"] if path.name.startswith("primary") else 3 - g["Seat"]
                g["MulliganTrial"] = dict(Seat=seat, Cards=["x"], Kept=[trial == "run"])
            path.write_text("".join(json.dumps(g) + "\n" for g in games))
    assert table(duel)["MAGE", "DRUID"]["mulligan_only"]

    def same_indices(game):
        for action in game["DecisionTimes"]:
            action.update(LegalCount=2, LegalIndex=0)

    for trial in ("run", "compare_run"):
        change(duel[trial][1], same_indices)
    with pytest.raises(ValueError, match="candidate mulligan"):
        table(duel)
    change(duel["compare_run"][1], lambda r: r["MulliganTrial"].update(Cards=["y"]))
    with pytest.raises(ValueError, match="mulligan offers"):
        table(duel)


@pytest.mark.parametrize("error,match", [
    ("plan", "evaluation plan"), ("missing", "Missing duels"), ("clock", "decision times"),
    ("duplicate", "Repeated duel file"), ("unclassified", "unclassified"), ("shards", "shard counts")])
def test_incomplete_or_incomparable_data_cannot_supply_a_matrix(duel, error, match):
    other = duel["compare_run"][1]
    if error == "plan":
        plan = other / "plan.json"
        data = json.loads(plan.read_text())
        data["Pairs"][0].reverse()
        plan.write_text(json.dumps(data))
    elif error == "missing":
        (other / "primary-0.jsonl").write_text("")
    elif error == "clock":
        change(other, lambda r: r.pop("DecisionTimes"))
    elif error == "duplicate":
        (other / "primary-1.jsonl").symlink_to(other / "opponent-0.jsonl")
    elif error == "unclassified":
        plan = duel["training"][0]
        plan.write_text(plan.read_text().replace("Spark #3", "unclassified #3"))
    elif error == "shards":
        path = other / "primary-0.jsonl"
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(lines[:4]))
        (other / "primary-1.jsonl").write_text("".join(lines[4:]))
    with pytest.raises(ValueError, match=match):
        table(duel, matrix="archetype")

"""只造两组两种子的四局对战，故意打乱文件内的顺序。"""

from collections import Counter
import csv
import json

import pytest

import deck_pool
from duel_pass import first_difference, inspect, run
from duel_report import records


def tally(w1, w2, draws, histogram):
    games = sum(histogram) * (len(histogram) - 1)
    return dict(games=games, first_wins=w1, second_wins=w2, seed_win_histogram=histogram,
                wins=w1 + w2, draws=draws, losses=games - w1 - w2 - draws)


@pytest.fixture
def duel(tmp_path, monkeypatch):
    def deck(code):
        return deck_pool.Deck(2, "MAGE", Counter(["JAIL_504" if code == "A" else "B"]), Counter(), Counter())

    monkeypatch.setattr(deck_pool, "decode_deck", deck)
    plan = dict(First=100, Decks=[dict(Label=c, Code=c) for c in "AB"], Pairs=[[0, 1], [0, 1]])
    train = tmp_path / "train.json"
    train.write_text(json.dumps(dict(plan, First=20)))
    ref, cur = tmp_path / "ref", tmp_path / "cur"
    for folder, outcomes, hits, primary, opponent, combined in (
        (ref, ("WWDL", "LDWW"), {(1, 0), (0, 3), (1, 2)}, tally(1, 1, 1, [1, 0, 1]),
         tally(1, 1, 1, [1, 0, 1]), tally(2, 2, 2, [0, 0, 2, 0, 0])),
        (cur, ("WDLW", "WDWW"), {(1, 2), (0, 1)}, tally(1, 1, 1, [0, 2, 0]),
         tally(1, 2, 1, [0, 1, 1]), tally(2, 3, 2, [0, 0, 1, 1, 0])),
    ):
        folder.mkdir()
        (folder / "plan.json").write_text(json.dumps(plan))
        (folder / "server.log").write_text("READY 8\n")
        (folder / "baseline.log").write_text("READY 9\n")
        # 两个种子各四局。参照各赢两局，候选分别赢两局、三局。
        half = 1.95996398454 / 8
        combined["seed_wr_ci95"] = [.5, .5] if folder == ref else [.625 - half, .625 + half]
        (folder / "duel.json").write_text(json.dumps(dict(paired_seeds=2, primary=primary, opponent=opponent,
                                                         combined=combined)))
        args = dict(engine="engine", policy_server="server", candidate=folder.name, baseline="fixed",
                    candidate_port=8, baseline_port=9, first=100, seeds=2, shards=1, workers=2, mulligan_only=0,
                    search_mode="gumbel", rollout_k=16, lethal_k=64, lethal_ms=0, mull_draws=4, plan_reuse=1,
                    AUTOSTONE_BENCH_CLIENT_CACHE=1, HEARTHPILOT_DECK_PREP=0, HEARTHPILOT_DECK_GRAPHS=0,
                    candidate_preparation="off", baseline_preparation="off")
        with (folder / "duel-run.tsv").open("w", newline="") as f:
            csv.writer(f, dialect="excel-tab").writerows((args | {
                "primary.model": "candidate", "primary.opp_model": "baseline",
                "opponent.model": "baseline", "opponent.opp_model": "candidate"}).items())
        for swap, prefix in enumerate(("primary", "opponent")):
            rows = []
            for i, result in enumerate(outcomes[swap]):
                seat = 1 + i % 2
                holder = 3 - seat if swap else seat
                times = [dict(Seat=s, Turn=0, Ms=2 if s == holder else 6) for s in (1, 2)]
                # 第一副牌固定后手，物理座 1 和真实先手不总是一致。
                for turn, s in enumerate((3 - seat, seat), 1):
                    times.extend(dict(Seat=s, Turn=turn, Ms=t) for t in ((4, 8) if s == holder else (18,)))
                row = dict(Seed=100 + i // 2, Seat=seat, FirstSeat=3 - seat, Primary="A", Opponent="B",
                           Turns=3, Winner=dict(W=holder, D=0, L=3 - holder)[result],
                           Steps=2 - swap, OpponentSteps=1 + swap, AvgDecisionMs=18 if swap else 6,
                           DecisionTimes=times, TurnsSeat1=1, TurnsSeat2=1)
                row[f"MissedFreeDamageSeat{holder}"] = int((swap, i) in hits)
                row[f"MissedFreeDamageSeat{3 - holder}"] = 1
                rows.append(json.dumps(row))
            (folder / f"{prefix}-0.jsonl").write_text("\n".join(rows if folder == ref else rows[::-1]))
    return ref, cur, [train]


def test_matched_pass_by_actual_holder_and_role(duel):
    report = run(*duel)
    a, b = report["reference"], report["candidate"]
    assert [(r["wins"], r["draws"], r["losses"]) for r in (a, b)] == [(4, 2, 2), (5, 2, 1)]
    assert a["holder"]["flagged_games"] == 3 and b["holder"]["flag_rate_per_end"] == .25
    assert b["other"]["flagged_games"] == 8
    assert [(s["decisions"], s["avg_mulligan_ms"], s["avg_decision_ms"]) for s in
            (b["holder"], b["other"])] == [(16, 2, 6), (8, 6, 18)]
    assert report["outcomes_by_holder_flag"] == dict(reference_only={"L->W": 2}, candidate_only={"W->D": 1},
                                                      both={"W->W": 1}, neither={"W->W": 2, "D->L": 1, "D->D": 1})
    delta = report["flagged_game_delta"]
    assert delta["delta"] == -.125
    assert delta["ci95"] == pytest.approx([-.125 - 1.95996398454 / 8, -.125 + 1.95996398454 / 8])


def test_flips_match_roles_and_keep_rejections_separate(duel):
    ref, cur, training = duel
    for prefix in ("primary", "opponent"):
        path = cur / f"{prefix}-0.jsonl"
        rows = [dict(r, LethalBoostHits=1, LethalHits=0, PlanReuseHits=0, PlanReuseMisses=1)
                for r in records([path])]
        path.write_text("\n".join(map(json.dumps, rows)))
        rejection = ("GUMBEL_REJECT seed=100 primary=1 group=0 worlds=2 actions=1 first actor=1 turn=4\n"
                     if prefix == "opponent" else "")
        path.with_suffix(".log").write_text("AutoStone opponent hand age: masked\n" + rejection +
                                            '{"games":4,"errors":0,"valid":4}\n')
    assert "flips" not in run(*duel)
    a, b = run(*duel, flips=True)["flips"]
    assert (a["seed"], a["round"], a["primary_seat"], a["holder_deck"]) == (100, "opponent", 1, "B")
    assert a["holder_seat"] == a["first_seat"] == 2 and a["plays_first"]
    assert (b["seed"], b["round"], b["primary_seat"], b["holder_deck"]) == (101, "primary", 2, "A")
    assert not b["plays_first"] and b["candidate"]["holder"]["LethalBoostHits"] == 1
    assert a["reference"]["result"] == "L" and a["candidate"]["result"] == "W"
    assert a["candidate"]["holder"] == dict(decisions=2, ends=1, flagged_ends=0)
    assert a["candidate"]["other"]["LethalBoostHits"] == 1
    assert a["candidate"]["other"]["flagged_ends"] == 1
    assert a["reference"]["gumbel_rejection"] is None
    assert a["first_difference"] is None
    assert a["candidate"]["gumbel_rejection"]["worlds"] == 2
    assert b["candidate"]["gumbel_rejection"] == dict(worlds=0, actions=0)
    reverse = run(cur, ref, training, flips=True)["flips"]
    assert reverse == [dict(r, reference=r["candidate"], candidate=r["reference"]) for r in (a, b)]


def test_first_choice_uses_both_seats_and_keeps_mulligans(duel):
    for side, folder in enumerate(duel[:2]):
        for path in folder.glob("*.jsonl"):
            rows = list(records([path]))
            for row in rows:
                for t in row["DecisionTimes"]:
                    t.update(LegalCount=3, LegalIndex=0)
                if side:
                    row["GumbelFallbacks"] = [2] if path.name.startswith("opponent") else []
                row["DecisionTimes"][2 if path.name.startswith("opponent") else 0]["LegalIndex"] = side
                row["DecisionTimes"][-1]["LegalIndex"] = 2 * side
            path.write_text("\n".join(map(json.dumps, rows)))
    a, b = run(*duel, flips=True)["flips"]
    assert "gumbel_fallbacks" not in a["reference"]
    assert a["candidate"]["gumbel_fallbacks"] == [2]
    assert b["candidate"]["gumbel_fallbacks"] == []
    assert a["first_difference"] == dict(kind="choice", step=2, turn=1, actor="holder",
                                          legal_count=3, reference=0, candidate=1)
    assert b["first_difference"] == dict(kind="choice", step=0, turn=0, actor="other",
                                          legal_count=3, reference=0, candidate=1)
    assert run(duel[1], duel[0], duel[2], flips=True)["flips"][0]["first_difference"] == (
        a["first_difference"] | dict(reference=1, candidate=0))


def test_changed_context_is_not_a_choice():
    start = [(1, 0, 8, 4)]
    for changed in ((2, 0, 8, 3), (1, 1, 8, 3), (1, 0, 4, 3)):
        assert first_difference(start, [changed], 1) == dict(kind="context", step=0)
    assert first_difference(start, start * 2, 1) == dict(kind="length", step=1)
    assert first_difference(start, start, 1) == dict(kind="identical", step=1)
    assert first_difference(start, [], 1) is None


def test_flips_reject_partial_logs_or_invalid_counters(duel):
    bad = duel[1] / "primary-0.log"
    bad.write_text("")
    with pytest.raises(ValueError, match="age mask"):
        run(*duel, flips=True)
    bad.unlink()
    path = duel[1] / "opponent-0.jsonl"
    rows = [dict(r, LethalHits=2) for r in records([path])]
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="LethalHits"):
        run(*duel, flips=True)


def test_same_round_and_seat_wins_can_change_seed_histogram(duel):
    path = duel[0] / "opponent-0.jsonl"
    rows = list(records([path]))
    for row in rows:
        row["Seed"] = 201 - row["Seed"]
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="histogram for combined"):
        run(*duel)


@pytest.mark.parametrize("interval", [None, [None, None], [.5], [.5, .5], [.625, .625], [0, 1]])
def test_native_interval_must_match_the_four_game_seed_rates(duel, interval):
    path = duel[1] / "duel.json"
    native = json.loads(path.read_text())
    if interval is None:
        del native["combined"]["seed_wr_ci95"]
    else:
        native["combined"]["seed_wr_ci95"] = interval
    path.write_text(json.dumps(native))
    with pytest.raises(ValueError, match="seed_wr_ci95"):
        run(*duel)


def test_single_seed_has_no_confidence_interval(duel):
    folder, _, training = duel
    path = folder / "plan.json"
    data = json.loads(path.read_text())
    data["Pairs"].pop()
    path.write_text(json.dumps(data))
    launch = folder / "duel-run.tsv"
    launch.write_text(launch.read_text().replace("seeds\t2", "seeds\t1"))
    for part in folder.glob("*.jsonl"):
        rows = [r for r in records([part]) if r["Seed"] == 100]
        part.write_text("\n".join(map(json.dumps, rows)))
    native = dict(paired_seeds=1, primary=tally(1, 1, 0, [0, 0, 1]), opponent=tally(0, 0, 1, [1, 0, 0]),
                  combined=dict(tally(1, 1, 1, [0, 0, 1, 0, 0]), seed_wr_ci95=[None, None]))
    (folder / "duel.json").write_text(json.dumps(native))
    decks = {}
    plan = deck_pool.read_plan(path, decks)
    counts, _, _ = inspect(folder, plan, deck_pool.read_plan(training[0], decks), decks, {})
    assert counts["wins"] == 2 and counts["draws"] == 1


@pytest.mark.parametrize("missing", [True, False])
def test_aya_requires_recorded_initiative_even_when_both_runs_agree(duel, missing):
    for folder in duel[:2]:
        for part in folder.glob("*.jsonl"):
            rows = list(records([part]))
            for row in rows:
                if missing:
                    del row["FirstSeat"]
                else:
                    row["FirstSeat"] = row["Seat"]
            part.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="initiative" if missing else "starting player with Aya"):
        run(*duel)


def test_missing_completion_or_wrong_physical_seat(duel):
    path = duel[1] / "duel.json"
    summary = json.loads(path.read_text())
    summary["opponent"].update(first_wins=2, second_wins=1)
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="seat wins"):
        run(*duel)
    path.unlink()
    with pytest.raises(ValueError, match="completed"):
        run(*duel)


def test_ports_are_checked_per_role_and_need_not_match_between_runs(duel):
    path = duel[1] / "server.log"
    path.write_text("READY 18\n")
    with pytest.raises(ValueError, match="candidate service port"):
        run(*duel)
    launch = duel[1] / "duel-run.tsv"
    launch.write_text(launch.read_text().replace("candidate_port\t8", "candidate_port\t18"))
    assert run(*duel)["games"] == 8


def test_no_manual_end_is_separate_and_missing_counts_fail(duel):
    for swap, prefix in enumerate(("primary", "opponent")):
        path = duel[0] / f"{prefix}-0.jsonl"
        rows = list(records([path]))
        for row in rows:
            holder = 3 - row["Seat"] if swap else row["Seat"]
            row[f"TurnsSeat{holder}"] = row[f"MissedFreeDamageSeat{holder}"] = 0
        path.write_text("\n".join(map(json.dumps, rows)))
    result = run(*duel)
    assert result["reference"]["holder"]["flag_rate_per_end"] is None
    assert result["reference"]["holder"]["games_without_end"] == 8
    assert set(result["outcomes_by_holder_flag"]) == {"missing_end"}
    del rows[0]["MissedFreeDamageSeat1"]
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="end-turn counters"):
        run(*duel)


def test_correct_games_in_incorrect_shards(duel):
    for folder in duel[:2]:
        metadata = folder / "duel-run.tsv"
        metadata.write_text(metadata.read_text().replace("shards\t1", "shards\t2"))
        for prefix in ("primary", "opponent"):
            rows = list(records([folder / f"{prefix}-0.jsonl"]))
            for i in (0, 1):
                seed = 101 - i if folder == duel[1] else 100 + i
                (folder / f"{prefix}-{i}.jsonl").write_text("\n".join(json.dumps(r) for r in rows if r["Seed"] == seed))
    with pytest.raises(ValueError, match="Wrong shard"):
        run(*duel)


def test_matching_but_wrong_start_in_both_runs(duel, monkeypatch):
    monkeypatch.setattr(deck_pool, "decode_deck", lambda c: deck_pool.Deck(2, "MAGE", Counter(c), Counter(), Counter()))
    for first in (1, 2):
        for folder in duel[:2]:
            for part in folder.glob("*.jsonl"):
                rows = [dict(row, FirstSeat=first) for row in records([part])]
                part.write_text("\n".join(map(json.dumps, rows)))
        if first == 1:
            assert run(*duel)["games"] == 8
        else:
            with pytest.raises(ValueError, match="starting seat"):
                run(*duel)

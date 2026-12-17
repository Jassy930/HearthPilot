"""复用乱序四局记录，验证持牌方向、两种分母和种子聚类。"""

from dataclasses import replace
import json

import pytest

import deck_pool
from duel_pass_groups import run, summarize
from duel_report import records
from test_duel_pass import duel


def test_groups_follow_candidate_deck_and_both_outcomes(duel, monkeypatch):
    decode = deck_pool.decode_deck
    monkeypatch.setattr(deck_pool, "decode_deck",
                        lambda code: replace(decode(code), hero_class="HUNTER" if code == "B" else "MAGE"))
    report = run(*duel, cases=True)
    total = report["total"]
    assert (total["seeds"], total["games"], total["flagged_game_delta"]["delta"]) == (2, 8, -.125)
    assert total["reference"]["flagged_ends_by_result"] == dict(W=1, L=2, D=0)
    assert total["candidate"]["flagged_ends_by_result"] == dict(W=1, L=0, D=1)
    assert [total[side]["ends"] for side in ("reference", "candidate")] == [8, 8]

    def counts(key):
        return {r["label"]: (r["reference"]["flagged_ends"], r["candidate"]["flagged_ends"])
                for r in report[key]}

    assert counts("by_class") == {"MAGE": (1, 1), "HUNTER": (2, 1)}
    assert counts("by_deck") == counts("by_archetype") == {"A": (1, 1), "B": (2, 1)}
    assert counts("by_result")["L->W"] == (2, 0)
    assert counts("by_result")["W->D"] == (0, 1)
    assert counts("by_first_difference") == {"unrecorded": (3, 2)}
    assert len(report["cases"]) == 4
    assert report["cases"][0]["first_difference"] is None
    swapped = report["cases"][1]
    assert (swapped["seed"], swapped["round"], swapped["holder_deck"]) == (100, "opponent", "B")
    assert swapped["holder_seat"] == 3 - swapped["primary_seat"] == 2


def test_first_difference_includes_all_games_and_repeated_flags(duel):
    for side, folder in enumerate(duel[:2]):
        for path in folder.glob("*.jsonl"):
            rows = list(records([path]))
            for row in rows:
                for action in row["DecisionTimes"]:
                    action.update(LegalCount=3, LegalIndex=0)
                primary = path.name.startswith("primary")
                row["DecisionTimes"][0 if primary else 2]["LegalIndex"] = side
                if side and primary and row["Seed"] == 100 and row["Seat"] == 2:
                    row["TurnsSeat2"] = row["MissedFreeDamageSeat2"] = 2
            path.write_text("\n".join(map(json.dumps, rows)))
    report = run(*duel)
    assert "cases" not in report
    assert {r["label"]: r["games"] for r in report["by_first_difference"]} == {
        "holder_mulligan": 2, "other_mulligan": 2, "holder_action": 4}
    total = report["total"]
    assert total["extra_flagged_ends"] == 0
    assert total["candidate"]["flagged_games"] == 2
    assert total["flagged_game_delta"]["delta"] == -.125
    assert total["flag_rate_per_end_delta"]["delta"] == pytest.approx(3 / 9 - 3 / 8)
    reverse = run(duel[1], duel[0], duel[2])["total"]
    assert reverse["flag_rate_per_end_delta"]["delta"] == pytest.approx(3 / 8 - 3 / 9)


def test_cluster_by_seed_with_unequal_end_counts():
    def match(seed, a, b):
        return dict(seed=seed, reference=dict(ends=a[0], flagged_ends=a[1], result="W"),
                    candidate=dict(ends=b[0], flagged_ends=b[1], result="W"))

    rows = [match(1, (1, 0), (1, 1)), match(1, (1, 0), (1, 0)), match(2, (3, 1), (2, 0))]
    change = summarize(rows)["flag_rate_per_end_delta"]
    assert change["delta"] == pytest.approx(1 / 4 - 1 / 5)
    assert change["ci95"] == pytest.approx([.05 - 1.96 * .41, .05 + 1.96 * .41])
    assert summarize(rows[:2])["flag_rate_per_end_delta"]["ci95"] is None
    rows[2] = match(2, (3, 1), (0, 0))
    assert summarize(rows)["flag_rate_per_end_delta"]["ci95"] is None
    assert summarize(rows[2:])["flag_rate_per_end_delta"] is None


def test_grouping_requires_valid_end_counters(duel):
    path = duel[1] / "opponent-0.jsonl"
    rows = list(records([path]))
    rows[0]["MissedFreeDamageSeat1"] = 2
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="Invalid end-turn counters"):
        run(*duel)

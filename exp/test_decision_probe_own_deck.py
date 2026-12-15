import csv
from io import StringIO
import json

import pytest

from decision_probe_own_deck import audit
from test_decision_probe_causality import complete


def sample(name="public"):
    game = complete()
    game["EotSamples"][0]["State"]["OwnDeck"] = [dict(Id="public", Count=2)]
    game["Steps"][2]["OppDeckCounts"] = [dict(Id="irrelevant", Count=2)]
    game["Steps"][3]["OppDeckCounts"] = [dict(Id=name, Count=2)]
    return game


def test_plain_jsonl_group_by_seed_card_and_exact_cursor(tmp_path):
    raw = tmp_path / "diagnostic.jsonl"
    a = sample("other")
    b = dict(sample("other"), Seat=2)
    c = dict(sample(), Seed=3)
    d = dict(sample("JAIL_EVENT_100t"), Seed=4)
    c["EotSamples"][0]["State"]["OwnDeck"] = []
    raw.write_text("".join(json.dumps(x) + "\n" for x in (a, b, c, d)))
    stream = StringIO()
    replay = StringIO()
    report = audit([raw], stream, replay)
    assert [json.loads(line) for line in replay.getvalue().splitlines()] == [a, b, d]
    assert report["counts"] == dict(games=4, eot=4, paired_eot=4, partial=1, oversized=0, deck_excess=2,
                                    deck_alias=1, min_extra_copies=4)
    assert report["excess_eot_by_seed"] == {2: 2}
    assert report["extra_copies_by_card_without_alias"] == {"public": 4}
    lines = list(csv.DictReader(StringIO(stream.getvalue())))
    assert len(lines) == 3
    assert lines[1] == dict(seed="2", primary="2", group="0", seat="2", turn="2", cursor="5", eot="0",
                            step="3", card="public", known="2", actual="0", extra="2", watfin_slots="0")
    assert lines[2]["watfin_slots"] == "2"
    with pytest.raises(ValueError, match="duplicate"):
        audit([raw, raw])


def test_no_labels_same_seat_and_shifted_cursor_do_not_count(tmp_path):
    raw = tmp_path / "diagnostic.jsonl"
    game = sample()
    game["Steps"][3]["OppDeckCounts"] = None
    raw.write_text(json.dumps(game))
    with pytest.raises(ValueError, match="No same-cursor"):
        audit([raw])
    game = sample()
    game["Steps"][3]["Seat"] = 2
    for seat in (1, 2):
        game[f"EventsSeat{seat}"][5]["IsOwn"] = seat == 2
    raw.write_text(json.dumps(game))
    with pytest.raises(ValueError, match="No same-cursor"):
        audit([raw])
    game["EotSamples"][0]["EventCursor"] = 4
    raw.write_text(json.dumps(game))
    with pytest.raises(ValueError, match="Misaligned EOT"):
        audit([raw])


def test_partial_alias_only_bounds_excess_without_attributing_it_to_one_card(tmp_path):
    raw = tmp_path / "diagnostic.jsonl"
    game = sample("JAIL_EVENT_100t")
    game["Steps"][3]["OppDeckCounts"][0]["Count"] = 1
    raw.write_text(json.dumps(game))
    result = audit([raw])
    assert result["counts"]["oversized"] == result["counts"]["min_extra_copies"] == 1
    assert result["counts"]["deck_excess"] == 1
    assert not result["extra_copies_by_card_without_alias"]

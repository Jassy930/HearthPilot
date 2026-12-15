from collections import Counter

import pytest

from decision_probe_rewind import inspect_game


def trace(last=(), *, keep=False, more=False, interrupt=False):
    steps, events = [], []

    def add(kind, choices=("",), burns=()):
        steps.append(dict(Seat=1, Turn=1, State=dict(Turn=1), EventCursor=len(events), ChosenIdx=0,
                          Actions=[dict(ActionType=kind, TargetCardId=name) for name in choices]))
        events.append((kind + 1, ""))
        events.extend((13, card) for card in burns)

    add(0, burns=["a"])
    add(4)
    alternatives = ("TIME_000tb", "TIME_000ta")
    add(4, alternatives[::-1] if keep else alternatives, ["a"])
    if more:
        add(4, burns=["a"])
    if interrupt:
        add(0, burns=["a"])
    add(4, burns=last)
    game = dict(Seed=1, Seat=2, Turns=1, Steps=steps, Turn0Samples=[], EotSamples=[])
    for seat in (1, 2):
        game[f"EventsSeat{seat}"] = [dict(Turn=1, IsOwn=seat == 1, EventType=kind, SourceCardId=name,
                                          TargetCardId="cause" if seat == 1 else "") for kind, name in events]
    return game


def test_retry_emits_a_new_burn_but_same_turn_name_alone_is_not_duplication():
    for g in [trace(), trace(["b"]), trace(["a"], keep=True), trace(["a"], interrupt=True)]:
        counts, candidates = Counter(), []
        inspect_game(g, counts, candidates)
        assert counts["offers"] == counts["same_name_games"] == 1
        assert not candidates


def test_replayed_burn_prefix_including_a_terminal_answer():
    counts, candidates = Counter(), []
    inspect_game(trace(["a", "b"], more=True), counts, candidates)
    assert counts["retries_with_choice"] == 1 and counts["following_choices"] == 2
    assert counts["matching_prefixes"] == 2
    assert [c["answer_cursor"] for c in candidates] == [5, 7]
    assert candidates[1]["before"] == [(1, 1, "a", "cause", "")]
    assert candidates[1]["retry_cursor"] == 3


def test_mismatched_source_and_seat():
    g = trace(["a"])
    g["EventsSeat1"][-1]["TargetCardId"] = "other"
    candidates = []
    inspect_game(g, Counter(), candidates)
    assert len(candidates) == 1 and not candidates[0]["prefix"]
    g["EventsSeat2"][-1]["SourceCardId"] = "x"
    with pytest.raises(ValueError, match="identity"):
        inspect_game(g, Counter(), [])

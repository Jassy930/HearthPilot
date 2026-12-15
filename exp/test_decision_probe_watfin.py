from copy import deepcopy

import pytest
import torch

import decision_probe_watfin as probe
from decision_probe_watfin import ANSWER, SOURCE, compare, inspect_game, project_offer
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
from test_v4 import DECKS


def fixture():
    g = game()
    g.update(Turn0Samples=[], EotSamples=[])
    step = g["Steps"][0]
    tokens = [dict(Zone=8, CardId=c, Slot=i, Attrs=[.3, .1] + [0.] * 42)
              for i, c in enumerate(("a", ANSWER))]
    tokens[1].update(CompIds=["b"], CompRoles=[1])
    tokens[1]["Attrs"][20] = 1.
    step["State"]["Tokens"] = tokens
    for pos, action in enumerate(step["Actions"], 1):
        action.update(ActionType=4, SourceCardId=SOURCE, SourceTokenIdx=-1, TargetTokenIdx=pos,
                      TargetCardId=tokens[pos - 1]["CardId"], HasTarget=True)
    step.update(OppHandIds=[ANSWER], OppDeckCounts=[dict(Id=ANSWER, Count=1)])
    for event in g["EventsSeat1"]:
        event.update(SourceCardId="", TargetCardId="")
    return g


def test_only_remove_answer_metadata_preserving_visible_changes_and_labels():
    g = fixture()
    before = deepcopy(g)
    c, offers = inspect_game(g)
    assert c["choices"] == c["marked_choices"] == c["unique_flag"] == c["selected"] == c["exposed"] == 1
    step = project_offer(*offers[0])
    assert g == before
    token = step["State"]["Tokens"][1]
    assert token["CardId"] == step["Actions"][1]["TargetCardId"] == "b"
    assert token["Attrs"] == step["State"]["Tokens"][0]["Attrs"]
    assert token["CompIds"] == token["CompRoles"] == []
    token.update(CompIds=["JAIL_EVENT_100e"], CompRoles=[4])
    counts, offers = inspect_game(dict(g, Steps=[step]))
    assert not offers and not counts["exposed"]
    assert counts["label/hand"] == counts["label/deck"] == 1
    with pytest.raises(ValueError, match="single original"):
        project_offer(step, 1)


@pytest.mark.parametrize("field", ["component", "action", "event", "OwnDeck", "OppPlayed", "EotSamples",
                                   "Turn0Samples", "orphan_flag", "self_part", "later_choice"])
def test_other_paths_cannot_hide_behind_clean_offer(field):
    g = fixture()
    step = project_offer(g["Steps"][0], 1)
    g["Steps"] = [step]
    state = step["State"]
    token = state["Tokens"][1]
    if field == "component":
        token.update(CardId="CAP_805t", Zone=3, CompIds=[ANSWER], CompRoles=[6])
    elif field == "action":
        step["Actions"][0]["SourceCardId"] = ANSWER
    elif field == "event":
        g["EventsSeat2"] = [dict(IsOwn=False, EventType=1, SourceCardId=ANSWER, TargetCardId="")]
    elif field in ("OwnDeck", "OppPlayed"):
        state[field] = [dict(Id=ANSWER, Count=1)]
    elif field in ("EotSamples", "Turn0Samples"):
        g[field] = [dict(State=deepcopy(state))]
        g[field][0]["State"]["Tokens"][0].update(CardId=ANSWER, Zone=5)
    elif field == "orphan_flag":
        token["Attrs"][20] = 1.
    elif field == "self_part":
        token.update(CompIds=["b"], CompRoles=[1])
    else:
        token["CardId"] = ANSWER
        for action in step["Actions"]:
            action["SourceCardId"] = "TIME_701"
    counts, offers = inspect_game(g)
    assert counts["exposed"] and not offers


@pytest.mark.parametrize("history", ["counts", "recent"])
def test_choice_sensitivity_ignores_hidden_labels_and_private_events(history):
    vocab = dict(VOCAB, JAIL_EVENT_100=5, JAIL_EVENT_100t=6)
    model = tiny(len(vocab) + 1, 42, True, action_head="flat", public_history=history).eval()
    g = fixture()
    _, offers = inspect_game(g)
    result = compare(g, offers, model, vocab, DECKS)
    assert result["tv"].item() > 0
    g["Steps"][0].update(OppDeckCounts=[], OppHandIds=[], ChosenIdx=0)
    g["EventsSeat1"][1]["TargetCardId"] = ANSWER
    torch.testing.assert_close(result, compare(g, offers, model, vocab, DECKS), atol=0, rtol=0)


def test_seed_sampling_includes_both_seats_and_tracks_games(monkeypatch, tmp_path):
    monkeypatch.setattr(probe, "read_plan", lambda path, decks: {11: (), 10: (), 12: ()})

    def selected(path, plan, seeds, partial):
        assert partial and seeds == {10, 11}
        for seed in seeds:
            for seat in (1, 2):
                g = dict(fixture(), Seed=seed, Seat=seat)
                if seat == 2:
                    g["Steps"] = [project_offer(g["Steps"][0], 1)]
                yield g

    monkeypatch.setattr(probe, "read_selected", selected)
    for stats in probe.audit([tmp_path], [], seeds=2)["counts"].values():
        assert stats["games"] == stats["choices"] == 2
        assert stats["exposed"] == stats["games/marked_choices"] == 1

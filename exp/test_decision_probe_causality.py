import pytest

from decision_probe_causality import check_cursors
from multideck import check_public_turns


def complete():
    def sample(seat, turn, cursor, kind):
        return dict(Seat=seat, Turn=turn, EventCursor=cursor, State=dict(Turn=turn),
                    ChosenIdx=0, Actions=[dict(ActionType=kind - 1)])

    # 先有一次自动触发，座 2 连打两张牌，结束时爆牌，座 1 的最后一次结束回合触发终局。
    events = [(0, 12, 1), (1, 1, 2), (1, 1, 2), (1, 6, 2), (2, 13, 1), (2, 6, 1)]
    game = dict(Seed=2, Seat=1, Turns=2, Turn0Samples=[dict(Seat=1, State=dict(Turn=0))],
                EotSamples=[dict(Seat=2, Turn=2, State=dict(Turn=2), EventCursor=5)],
                Steps=[sample(seat, turn, i, kind) for i, (turn, kind, seat) in enumerate(events) if kind < 12])
    for viewer in (1, 2):
        game[f"EventsSeat{viewer}"] = [dict(Turn=t, EventType=k, IsOwn=seat == viewer) for t, k, seat in events]
    return game


def test_same_turn_same_type_future_action_is_not_a_valid_cursor():
    game = complete()
    check_cursors(game)
    game["Steps"][0]["EventCursor"] = 2
    check_public_turns(game)
    assert game["EventsSeat2"][1] == game["EventsSeat2"][2]
    with pytest.raises(ValueError, match="step 0, expected cursor 1"):
        check_cursors(game)


@pytest.mark.parametrize("change", [
    lambda g: g["EventsSeat2"].pop(),
    lambda g: g["EventsSeat1"][2].update(IsOwn=True),
    lambda g: g["EventsSeat2"][2].update(EventType=2),
    lambda g: g["Steps"][0]["State"].update(Turn=2),
    lambda g: g["Steps"][0]["Actions"][0].update(ActionType=1),
    lambda g: g["Steps"].pop(),
    lambda g: g["Turn0Samples"][0].update(EventCursor=1),
    lambda g: g["EotSamples"][0].update(EventCursor=4),
    lambda g: g["EotSamples"][0].update(EventCursor=6),
    lambda g: g["EotSamples"][0].update(Seat=1),
    lambda g: g["EotSamples"][0]["State"].update(Turn=1),
    lambda g: g["EotSamples"].clear(),
    lambda g: [g[key][4].update(EventType=12) for key in ("EventsSeat1", "EventsSeat2")],
])
def test_cannot_take_a_future_or_unrelated_prefix(change):
    game = complete()
    change(game)
    with pytest.raises(ValueError, match="seed 2"):
        check_cursors(game)

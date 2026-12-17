"""完整双座重来轨迹，含原始回合与恢复回合各自可见的爆牌。"""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from check_matchups import _training_history
from check_multideck_policy import request, sample_games
from decision_probe import public_batch
from decision_probe_causality import check_cursors
from multideck import check_public_turns, public_summary
from test_train_distill import VOCAB, game
from test_v4 import DECKS, inputs_for
import train_autostone as auto


def crossing(seat=2, *, public=False, reverse=False, terminal=False, keep=False, nested=False):
    base = game()["Steps"][0]
    result = dict(Seed=5, Seat=1, Primary="mine", Opponent="mine", Winner=1, Steps=[],
                  EventsSeat1=[], EventsSeat2=[], EotSamples=[])

    def state(owner, turn, choices=()):
        dense = [0] * 128
        dense[33] = int(owner == 1)
        tokens = [dict(base["State"]["Tokens"][0], CardId="s")]
        tokens.extend(dict(Zone=8, CardId=card, Slot=i, Attrs=[0] * 44) for i, card in enumerate(choices))
        return dict(base["State"], Dense128=dense, Tokens=tokens, Turn=turn)

    def log(owner, turn, kind, source="", target=""):
        for viewer in (1, 2):
            own = viewer == owner
            side = (1 if own else 2) if kind == 13 else (5 if own and target else 0)
            result[f"EventsSeat{viewer}"].append(dict(Turn=turn, EventType=kind, IsOwn=own, TurnStep=1,
                SourceCardId=source if own or kind == 1 else "", TargetCardId=target if own else "",
                TargetSide=side, Delta6=[0] * 6))

    def step(owner, turn, choices=(), pick=0, *, launch=False, source="s"):
        actions = [dict(base["Actions"][1], ActionType=4, SourceCardId=source, TargetCardId=card,
                        HasTarget=True, TargetTokenIdx=i + 2) for i, card in enumerate(choices)]
        if not choices:
            actions = [dict(base["Actions"][1], SourceCardId="", TargetCardId="")]
        if launch:
            actions.insert(0, dict(base["Actions"][0], SourceCardId=source, TargetCardId=""))
        result["Steps"].append(dict(base, Seat=owner, Turn=turn, State=state(owner, turn, choices),
                                    EventCursor=len(result["EventsSeat1"]), ChosenIdx=pick, Actions=actions,
                                    SearchQ=[0.] * len(actions), SearchVisits=[1] * len(actions)))
        action = actions[pick]
        log(owner, turn, action["ActionType"] + 1, action["SourceCardId"], action["TargetCardId"])

    result["Turn0Samples"] = [dict(Seat=s, State=state(s, 0)) for s in (1, 2)]
    step(seat, 16, launch=True)
    if nested:
        step(seat, 16, ("a", "b"), source="b")
    log(seat, 17 if public else 16, 13)
    offer = ("TIME_000tb", "TIME_000ta")
    step(seat, 17, offer[::-1] if reverse else offer, int(reverse != keep))
    restored = 17 if keep else 16
    if public:
        log(3 - seat, restored, 13)
    step(seat, restored, ("b", "c"), source="c")
    step(seat, restored)
    result["Turns"] = restored + int(not terminal)
    if not terminal:
        result["EotSamples"].append(dict(Seat=seat, Turn=restored + 1, State=state(seat, restored + 1),
                                         EventCursor=len(result["EventsSeat1"])))
        step(3 - seat, restored + 1)
    return result


@pytest.mark.parametrize("seat", [1, 2])
@pytest.mark.parametrize("reverse,terminal,keep", [(False, False, False), (True, True, False), (False, True, True)])
def test_crossing_needs_the_answer_not_its_index(seat, reverse, terminal, keep):
    g = crossing(seat, reverse=reverse, terminal=terminal, keep=keep, nested=True)
    stats = Counter()
    _training_history(g, stats)
    assert stats["off_turn_rewinds"] == int(not keep)
    assert stats["privileged_both"] == len(g["Steps"])
    assert check_cursors(g) == int(not keep)


def switch_actor(g):
    step = g["Steps"][2]
    step["Seat"] = 1
    for seat in (1, 2):
        g[f"EventsSeat{seat}"][step["EventCursor"]]["IsOwn"] = seat == 1


def wrong_source(g):
    for action in g["Steps"][1]["Actions"]:
        action["SourceCardId"] = "x"
    g["EventsSeat2"][2]["SourceCardId"] = "x"


def extra_action(g):
    step = dict(g["Steps"][0], Turn=17, EventCursor=1, State=dict(g["Steps"][0]["State"], Turn=17))
    g["Steps"].insert(1, step)
    for seat in (1, 2):
        history = g[f"EventsSeat{seat}"]
        history[1] = dict(history[0], Turn=17)


@pytest.mark.parametrize("change", [
    switch_actor,
    wrong_source,
    extra_action,
    lambda g: g["Steps"].pop(0),
    lambda g: g["Turn0Samples"].pop(),
    lambda g: g["EventsSeat1"].clear(),
    lambda g: g["Steps"][1].update(ChosenIdx=1),
    lambda g: g["Steps"][1].update(ChosenIdx=-2),
    lambda g: g["Steps"][1]["Actions"][0].update(TargetTokenIdx=1),
    lambda g: g["Steps"][1]["Actions"][1].update(ActionType=0),
    lambda g: g["Steps"][1]["Actions"][1].update(SourceCardId="x"),
    lambda g: g["Steps"][1]["State"]["Tokens"][-1].update(Zone=7),
    lambda g: g["EventsSeat2"][2].update(SourceCardId="x"),
    lambda g: g["EventsSeat2"][2].update(TargetSide=0),
    lambda g: g["EventsSeat1"][2].update(TargetCardId="TIME_000tb"),
    lambda g: g["Steps"][2].update(EventCursor=5),
    lambda g: g["Steps"][3].update(EventCursor=5.0),
    lambda g: g["EotSamples"][0].update(EventCursor=2),
    lambda g: [g[key][1].update(Turn=18) for key in ("EventsSeat1", "EventsSeat2")],
    lambda g: [g[key][3].update(Turn=15) for key in ("EventsSeat1", "EventsSeat2")],
    lambda g: g.update(Turns=15),
])
def test_unproved_turn_drop_is_not_an_exception(change):
    g = crossing(public=True)
    change(g)
    with pytest.raises(ValueError):
        check_cursors(g)
    with pytest.raises(ValueError):
        check_public_turns(g, public_history="recent")


@pytest.mark.parametrize("options", [dict(single_win_odds=2), dict(training_aux="damage"),
                                    dict(training_aux="horizon"), dict(training_aux="board-clear")])
def test_labels_requiring_unique_turn_numbers_reject_a_rewind(options):
    args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=DECKS, **options)
    with pytest.raises(ValueError, match="Turn-based labels"):
        auto.encode_trajectory(crossing(), VOCAB, args)


def test_recent_keeps_public_burn_order_and_masks_choice_across_training_probe_and_wire():
    g = crossing(public=True)
    cfg = auto.AutoConfig(use_deck_context=True, history_mode="none", public_history="recent", action_head="query",
                          mask_hand_age=True, mask_eot_dead_features=True, eot_mask_version=3)
    batch = inputs_for(g, cfg)[0]
    recent = public_summary(batch["ev_meta"], batch["ev_lengths"], "recent")
    assert recent[2, -2:].tolist() == [29, 13]
    assert batch["ev_meta"][2, :3, 4].tolist() == [16, 17, 16]
    assert batch["event_counts"][2].nonzero().flatten().tolist() == [13, 17, 29]
    assert not auto.PRIVATE_FIELDS.keys() & batch.keys()
    step = g["Steps"][2]
    probe = public_batch(g, [step], cfg, VOCAB, DECKS)
    for field in ("ev_meta", "ev_lengths", "event_counts"):
        torch.testing.assert_close(probe[field][0], batch[field][2], rtol=0, atol=0)
    with pytest.raises(ValueError, match="unverified"):
        public_batch(g, [dict(step, EventCursor=5)], cfg, VOCAB, DECKS)
    with pytest.raises(ValueError, match="future"):
        inputs_for(dict(g, Steps=[step]), cfg)
    with pytest.raises(ValueError, match="future"):
        check_public_turns(g, public_history="turns")

    args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=DECKS)
    full, subset = next(sample_games([g], "Steps", False))
    g["Steps"][-1]["SearchVisits"] = [0, 0]  # 未入选的单动作不要求搜索标签。
    encoded = auto.encode_trajectory(full, VOCAB, args, config=cfg, samples=subset)
    packed = auto.pack_trajectories([encoded], "cpu", config=cfg)[0][0]
    wire = []
    request(3, "Steps", [subset], VOCAB, cfg, DECKS, packed, histories=wire)
    assert wire[2]["ev_meta"] == [[1, True, 0, 0, 16], [13, True, 0, 0, 17], [13, False, 0, 0, 16]]
    assert wire[2]["ev_src"] == wire[2]["ev_tgt"] == [0, 0, 0]

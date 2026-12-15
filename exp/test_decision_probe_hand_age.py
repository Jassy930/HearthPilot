from io import StringIO
import unittest

from decision_probe_hand_age import audit_games, hand_features, without_hand_age
from decision_probe_power import power_snapshots, replay_snapshots, snapshot, summarize


def frame(turn, *hand):
    return snapshot(turn, turn, "MAIN_ACTION", [(2, i, eid) for i, eid in enumerate(hand, 1)])


class HandAgeTests(unittest.TestCase):
    def test_thresholds_clipping_and_empty_hand(self):
        self.assertEqual(hand_features(4, []), [0.] * 5)
        self.assertEqual(hand_features(8, [0, 4, 5, 8]), [.2, .1, .25, .4, 15 / 80])
        self.assertEqual(hand_features(35, [0, 1]), [.2, .2, .25, 1., 1.])
        self.assertEqual(hand_features(35, [0, 35])[-1], .875)

    def test_gains_reordering_and_reentry(self):
        frames = [frame(1, 11, 12), frame(2, 11, 12, 13, 14), frame(3, 12, 11, 14, 13),
                  frame(4, 12, 14, 13), frame(6, 12, 14, 13, 11)]
        report = summarize(frames)
        self.assertEqual(report["counts"]["gain_two"], 1)
        self.assertEqual(report["counts"]["reordered"], 1)
        self.assertEqual(report["counts"]["different_age"], 1)
        returned = report["examples"]["reentered"]
        self.assertEqual(returned["first"], [.4, 0., .5, .3, .25])
        self.assertEqual(returned["residence"], [.3, 0., .25, .3, .175])
        with self.assertRaisesRegex(ValueError, "position"):
            snapshot(1, 1, "MAIN_ACTION", [(2, 1, 1), (2, 1, 2)])

    def test_same_position_history_different_identity_after_trade(self):
        prefix = [frame(1, 11), frame(2, 12)]
        returned = summarize(prefix + [frame(9, 12, 11)])
        fresh = summarize(prefix + [frame(9, 12, 13)])
        self.assertEqual(returned["examples"]["different_age"]["first"], [.2, .1, .25, .45, .4])
        self.assertEqual(fresh["counts"]["different_age"], 0)
        self.assertEqual(hand_features(9, [2, 9]), returned["examples"]["different_age"]["residence"])

    def test_parse_real_format_without_card_ids(self):
        bodies = [
            "CREATE_GAME", "GameEntity EntityID=1", "tag=TURN value=1",
            "FULL_ENTITY - Creating ID=40 CardID=", "tag=ZONE value=HAND", "tag=CONTROLLER value=2",
            "tag=ZONE_POSITION value=1", "TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION",
            "TAG_CHANGE Entity=GameEntity tag=TURN value=2",
            "HIDE_ENTITY - Entity=40 tag=ZONE value=DECK",
            "FULL_ENTITY - Creating ID=42 CardID=", "tag=ZONE value=SETASIDE", "tag=CONTROLLER value=2",
            "TAG_CHANGE Entity=42 tag=ZONE value=HAND", "TAG_CHANGE Entity=42 tag=ZONE_POSITION value=1",
            "TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION",
            "TAG_CHANGE Entity=GameEntity tag=TURN value=3",
            "TAG_CHANGE Entity=40 tag=ZONE value=HAND", "TAG_CHANGE Entity=40 tag=ZONE_POSITION value=2",
            "TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION",
        ]

        def parse(card):
            return list(power_snapshots("D 00:00:00 GameState.DebugPrintPower() - " +
                                        b.replace("CardID=", "CardID=" + card) for b in bodies))

        rows = parse("")
        self.assertEqual(rows, parse("changed"))
        self.assertEqual([r[-1][1] for r in rows], [(40,), (42,), (42, 40)])
        self.assertEqual(summarize(rows)["counts"]["different_age"], 1)

    def test_replay_uses_outer_play_not_power_and_preserves_transfers(self):
        xml = StringIO("""<HSReplay><Game>
            <FullEntity id="40"><Tag tag="49" value="3"/><Tag tag="50" value="1"/>
                <Tag tag="263" value="1"/></FullEntity>
            <TagChange entity="1" tag="20" value="1"/><TagChange entity="1" tag="19" value="10"/>
            <Block type="3"/><Block type="7"><Block type="7"/></Block>
            <TagChange entity="1" tag="20" value="4"/>
            <TagChange entity="40" tag="50" value="2"/>
            <Block type="13"><HideEntity entity="40" zone="2"/></Block>
            <Block type="1"/>
        </Game></HSReplay>""")
        frames = list(replay_snapshots(xml))
        self.assertEqual([r[2] for r in frames], ["MAIN_ACTION", "PLAY", "DECK_ACTION", "ATTACK"])
        self.assertEqual(frames[2][3], ((), (40,)))
        self.assertEqual(frames[3][3], ((), ()))
        row = summarize(frames)["examples"]["different_age"]
        self.assertEqual(row["first"], [.1, 0., .25, .2, .2])
        self.assertEqual(row["residence"], [0.] * 5)

    def test_strict_projection_preserves_all_other_fields(self):
        import torch
        dense = torch.arange(256).reshape(2, 128).float()
        before = dense.clone()
        masked = without_hand_age(dict(dense=dense, event_counts=42))
        self.assertEqual(masked["event_counts"], 42)
        self.assertTrue(torch.equal(dense, before))
        self.assertTrue(torch.equal(masked["dense"][:, :84], dense[:, :84]))
        self.assertTrue(torch.equal(masked["dense"][:, 89:], dense[:, 89:]))
        self.assertFalse(masked["dense"][:, 84:89].any())

    def test_advisor_reset_forgets_non_opening_cards(self):
        dense = [0.] * 128
        dense[17] = 4
        dense[84:89] = [0, 0, .75, .1, .0875]
        step = dict(Seat=2, Turn=2, EventCursor=0, State=dict(Dense128=dense))
        game = dict(Seed=1, Seat=1, EventsSeat2=[], Steps=[step, step])
        result = audit_games([game])
        self.assertEqual(result["changed_by_field"], [0, 0, 2, 0, 2])
        self.assertEqual(result["counts"]["changed_turns"], 1)
        self.assertEqual(result["examples"]["reset"]["reset"], [0., 0., 1., .1, .1])

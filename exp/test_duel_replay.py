import unittest

from duel_replay import compare_replays, render, replay


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.games = [dict(Seed=4, Seat=s, Primary="A", Opponent="B", FirstSeat=1, Turns=1,
                           Winner=1, Steps=int(s == 1), OpponentSteps=int(s != 1)) for s in (2, 1)]
        self.turns = [dict(Seed=4, Seat=s, Winner=1, GameTurns=1, Turn=1, ActorSeat=1,
                           Deck="A" if s == 1 else "B", OppDeck="B" if s == 1 else "A",
                           StartOwnHandCardIds=["GAME_005"], StartOppHandCount=3,
                           StartOwnBoard=[], StartOppBoard=[], StartMana=1, StartOwnEffHp=22,
                           StartOppEffHp=2, TelemetryErrorCount=0, Actions=["Hero Attack"],
                           EndedByTerminal=True, OppKillActions=["not-for-view"]) for s in (1, 2)]

    def test_sides_and_safe_embedding(self):
        data = replay(self.games, self.turns, 4, "X</script>", "Y")
        self.assertEqual([m["winner"] for m in data["matches"]], [0, 1])
        self.assertEqual([m["turns"][0]["actor"] for m in data["matches"]], [0, 1])
        page = render(data)
        self.assertNotIn("not-for-view", page)
        self.assertNotIn("X</script>", page)
        self.assertNotIn("/*REPLAY*/null", page)
        self.assertIn("GAME_005", page)

    def test_paired_views_require_same_matchup_and_include_both_hands(self):
        a = replay(self.games, self.turns, 4, "8k", "R")
        b = replay(self.games, [t | dict(StartOwnHandCardIds=["CORE_UNG_809"]) for t in self.turns], 4, "50k", "R")
        page = render(compare_replays(a, b))
        self.assertIn("火羽精灵", page)
        self.assertNotIn("not-for-view", page)
        self.assertNotIn('"end":', page)
        for change in (dict(seed=3), dict(decks=["B", "A"]), dict(models=["50k", "X"]),
                       dict(models=["8k", "R"]), dict(matches=b["matches"][::-1])):
            with self.assertRaises(ValueError):
                compare_replays(a, b | change)

    def test_decision_views_follow_original_actors_and_exclude_private_fields(self):
        self.games[1].update(Steps=1, OpponentSteps=1,
                             DecisionTimes=[dict(Turn=1, Seat=s) for s in (1, 2)])
        turn = self.turns[0]
        start = {k[5:]: v for k, v in turn.items() if k.startswith("Start")}
        first = dict(start, ActorSeat=1)
        second = dict(start, ActorSeat=2, Mana=0, OwnHandCardIds=[], OppHandCardIds=["not-for-view"],
                      OwnBoard=["CORE_UNG_809 1/2"])
        turn.update(Actions=["Play", "Seat 2: CHOOSE"], DecisionViews=[first, second])
        data = replay(self.games, self.turns, 4, "X", "Y")
        self.assertEqual(data["matches"][0]["turns"][0]["views"][1]["hand"], [])
        page = render(data)
        self.assertIn("火羽精灵", page)
        self.assertNotIn("not-for-view", page)
        for views in ([first], [first, second, first], [first, first], [first | dict(Mana=2), second]):
            with self.assertRaisesRegex(ValueError, "逐手局面"):
                replay(self.games, [turn | dict(DecisionViews=views), self.turns[1]], 4, "X", "Y")

    def test_missing_duplicate_or_mismatched_evidence(self):
        for games, turns in ((self.games[:1], self.turns), (self.games, self.turns[1:]),
                             (self.games, self.turns * 2), (self.games * 2, self.turns)):
            with self.assertRaises(ValueError):
                replay(games, turns, 4, "X", "Y")
        for changes in (dict(Winner=2), dict(Deck="B"), dict(TelemetryErrorCount=1),
                        dict(Turn=2), dict(EndedByTerminal=False), dict(Actions=[])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replay(self.games, [self.turns[0] | changes, self.turns[1]], 4, "X", "Y")

    def test_gap_requires_verified_turn_numbers_for_both_seats(self):
        game = self.games[1] | dict(Turns=3, OpponentSteps=1)
        turns = [self.turns[0] | dict(GameTurns=3, EndedByTerminal=False),
                 self.turns[0] | dict(GameTurns=3, Turn=3, ActorSeat=2, Deck="B", OppDeck="A"),
                 self.turns[1]]
        for times in ({}, {"DecisionTimes": [dict(Turn=i) for i in (0, 0, 1, 2)]}):
            with self.assertRaises(ValueError):
                replay([game | times, self.games[0]], turns, 4, "X", "Y")
        game["DecisionTimes"] = [dict(Turn=i) for i in (0, 0, 1, 3)]
        data = replay([game, self.games[0]], turns, 4, "X", "Y")
        self.assertIsNone(data["matches"][0]["turns"][1])
        self.assertIn(",null,", render(data))

    def test_clock_keeps_original_indices_and_settlement(self):
        for g in self.games:
            g.update(ScheduledTurnMs=10, GumbelFallbacks=[2], DecisionTimes=[
                dict(Seat=s, Turn=t, Ms=ms, LegalCount=2, LegalIndex=0, StoppedForTime=bool(t))
                for s, t, ms in [(2, 0, 1), (1, 0, 1), (1, 1, 11)]])
        self.games[0]["GumbelFallbacks"] = []
        frames = replay(self.games, self.turns, 4, "X", "Y")["matches"]
        for side, game in enumerate(frames):
            self.assertEqual((game["budget"], game["timeout"], game["winner"]), (10, side, side))
            self.assertEqual(game["turns"][0]["clock"], [dict(ms=11, stopped=True, fallback=not side)])
        self.games[0]["ScheduledTurnMs"] = -1
        with self.assertRaisesRegex(ValueError, "时限"):
            replay(self.games, self.turns, 4, "X", "Y")
        self.games[0]["ScheduledTurnMs"] = 10
        self.games[0]["GumbelFallbacks"] = [1]
        with self.assertRaisesRegex(ValueError, "fallback"):
            replay(self.games, self.turns, 4, "X", "Y")

    def test_rewind_preserves_both_visits_to_the_same_turn(self):
        times = [dict(Turn=t, Seat=s, LegalCount=2, LegalIndex=0) for t, s in [(1, 1), (2, 1), (1, 1), (2, 2)]]
        game = self.games[1] | dict(Turns=2, Steps=3, OpponentSteps=1, DecisionTimes=times)
        first = self.turns[0] | dict(GameTurns=2, EndedByTerminal=False)
        second = first | dict(Turn=2, ActorSeat=2, Deck="B", OppDeck="A")
        turns = [first, second | dict(Actions=["Seat 1: CHOOSE"]), first,
                 second | dict(EndedByTerminal=True), self.turns[1]]
        frames = replay([game, self.games[0]], turns, 4, "X", "Y")["matches"][0]["turns"]
        self.assertEqual([t["turn"] for t in frames], [1, 2, 1, 2])
        self.assertEqual((frames[1]["actor"], frames[1]["rewinder"]), (1, 0))
        restored = game | dict(Turns=1, OpponentSteps=0, DecisionTimes=times[:3])
        final = [t | dict(GameTurns=1) for t in turns[:2]] + self.turns
        frames = replay([restored, self.games[0]], final, 4, "X", "Y")["matches"][0]["turns"]
        self.assertEqual([t["turn"] for t in frames], [1, 2, 1])
        times[1]["LegalIndex"] = 1
        with self.assertRaisesRegex(ValueError, "重来"):
            replay([restored, self.games[0]], final, 4, "X", "Y")
        for evidence in (game, {k: v for k, v in game.items() if k != "DecisionTimes"}):
            with self.assertRaisesRegex(ValueError, "重来"):
                replay([evidence, self.games[0]], turns, 4, "X", "Y")

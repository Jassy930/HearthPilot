using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

internal static class OpeningReturnsProof
{
    [GroupProof("opening-returns")]
    internal static void Run()
    {
        string[] cards = ["CS2_182", "CS2_182", "CS2_182", "CS2_182", "CS2_029", "CS2_004", "CS2_231", "CS2_231"];
        string[][] decks = [
            ["TIME_875t", "TIME_020", ..cards], ["JAIL_384", "TIME_875t", "TIME_020", ..cards],
            ["CATA_EVENT_110", ..cards], [..cards, "CATA_EVENT_110", "JAIL_384"],
            ["TIME_875t", "TIME_020", "CATA_EVENT_110", ..cards],
            ["TIME_875t", "TIME_020", "CATA_EVENT_110", "JAIL_384", ..cards]
        ];
        for (int i = 0; i < decks.Length; i++)
        foreach (bool skip in new[] { true, false })
        {
            string[] other = i % 2 == 0 ? cards : ["JAIL_384", ..cards];
            var game = new Game(new GameConfig {
                Player1HeroClass = CardClass.MAGE, Player2HeroClass = CardClass.MAGE,
                Player1Deck = decks[i].Select(Cards.FromId).ToList(), Player2Deck = other.Select(Cards.FromId).ToList(),
                FormatType = FormatType.FT_WILD, RandomSeed = 37, StartPlayer = 1, Shuffle = false,
                DrawWithRandom = false, SkipMulligan = skip, History = true, Logging = false
            });
            game.StartGame();
            if (!skip) B15GameSetupProof.Kept(game);
            string label = $"opening {i + 1} skip={skip}";
            var expected = Sources(game);
            Core2026Proof.Check(expected.Length == decks[i].Count(IsTracked), label + " live sources");
            var copy = SnapshotProof.RoundTrip(game);
            Core2026Proof.Check(Sources(copy).SequenceEqual(expected), label + " restored sources");
            Core2026Proof.Check(Known(game.Player1).SequenceEqual(Known(copy.Player1)) &&
                Known(game.Player2).SequenceEqual(Known(copy.Player2)), label + " known decks");

            // 同样的区位变化出现在首回合之后，不能当作开局消失。
            var history = game.PowerHistory;
            int id = game.Player1.HandZone[0].Id;
            history.Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, id, "", -1, 0, effectIndex: -1));
            history.Add(PowerHistoryBuilder.TagChange(id, GameTag.ZONE, (int)Zone.SETASIDE));
            history.Add(PowerHistoryBuilder.BlockEnd());
            Core2026Proof.Check(Sources(Game.LoadSnapshot(game.SaveSnapshot())).SequenceEqual(expected), label + " late trigger");
        }
        Console.WriteLine("PASS opening returns: 6 layouts, both seats, skipped/kept mulligan, late trigger excluded");
    }

    private static bool IsTracked(string id) => id is "TIME_875t" or "TIME_020" or "CATA_EVENT_110";
    private static (int, string)[] Sources(Game game) => game.PowerHistory.Full.OfType<PowerHistoryBlockStart>()
        .Where(b => IsTracked(b.OpeningCardId)).Select(b => (b.Source, b.OpeningCardId)).ToArray();
    private static IEnumerable<KeyValuePair<string, int>> Known(Controller p) =>
        OwnDeckLedger.Observe(p.Game, p, null).Known(p.Game, p).OrderBy(k => k.Key);
}

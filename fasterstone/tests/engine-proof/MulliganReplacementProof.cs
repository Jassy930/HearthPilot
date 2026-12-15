using HsSim;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static class MulliganReplacementProof
{
    [GroupProof("mulligan-replacements")]
    internal static void Run()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            var pending = Opening(1, true);
            var owner = seat == 1 ? pending.Player1 : pending.Player2;
            int id = owner.HandZone[0].Id;
            int foreign = (seat == 1 ? pending.Player2 : pending.Player1).HandZone[0].Id;
            var before = pending.SaveSnapshot();
            foreach (var invalid in new[] { new List<int> { foreign }, new List<int> { id, id } })
            {
                var task = ChooseTask.Mulligan(owner, invalid);
                Core2026Proof.Check(!pending.Process(task) && !task.Process() && before.SequenceEqual(pending.SaveSnapshot()),
                    "an unoffered or repeated keep must not consume the offer, history or decision id");
            }
            var valid = ChooseTask.Mulligan(owner, new() { id });
            Core2026Proof.Check(pending.Process(valid) && owner.HandZone[0].Id == id, "valid retry after rejected keep");
            var after = pending.SaveSnapshot();
            Core2026Proof.Check(!pending.Process(valid) && after.SequenceEqual(pending.SaveSnapshot()), "answered mulligan cannot be replayed");
        }
        foreach (int first in new[] { 1, 2 })
        foreach (bool reverse in new[] { false, true })
        foreach (bool history in new[] { true, false })
        foreach (int kept in new[] { 0, 1, 4 })
        {
            var original = Opening(first, history);
            var copy = original.CloneExact(history);
            var restored = Game.LoadSnapshot(original.SaveSnapshot());
            foreach (var g in new[] { copy, restored, original })
            {
                var players = reverse ? new[] { g.Player2, g.Player1 } : new[] { g.Player1, g.Player2 };
                foreach (var p in players)
                {
                    var offered = p.HandZone.Where(c => c.Card.Id != "GAME_005").Select(c => c.Id).ToArray();
                    int coin = p.HandZone.SingleOrDefault(c => c.Card.Id == "GAME_005")?.Id ?? 0;
                    var keep = offered.Take(kept).ToList();
                    var before = p.DeckZone.Select(c => c.Id).ToHashSet();
                    Core2026Proof.Check(g.Process(ChooseTask.Mulligan(p, keep)), "mulligan accepted");
                    Core2026Proof.Check(p.HandZone.Count == offered.Length + (coin == 0 ? 0 : 1) && p.DeckZone.Count == before.Count &&
                        (coin == 0 || p.HandZone.Last().Id == coin), "hand size, deck size and Coin");
                    for (int i = 0; i < offered.Length; i++)
                        Core2026Proof.Check(i < kept ? p.HandZone[i].Id == offered[i] :
                            before.Contains(p.HandZone[i].Id) && p.DeckZone.Any(c => c.Id == offered[i]),
                            $"mulligan reused entity P{p.PlayerId} slot {i} kept {kept}");
                }
                Core2026Proof.Check(!g.HistoryFacts.Query.Shuffles().Any(), "mulligan is not a gameplay shuffle");
                g.MainBegin();
            }
            foreach (var branch in new[] { copy, restored })
                Core2026Proof.Check(Canonical.State(branch) == Canonical.State(original) &&
                    branch.Random.CaptureState().Equals(original.Random.CaptureState()), "opening resume state/RNG");
            if (history) Core2026Proof.Check(Canonical.History(restored) == Canonical.History(original), "opening resume history");
        }
        foreach (bool excluded in new[] { false, true })
        foreach (int available in new[] { 0, 1 })
        {
            var deck = Enumerable.Repeat("CS2_182", 3 + available).ToList();
            if (excluded) deck.InsertRange(0, new[] { "TIME_020", "TIME_875t" });
            var g = B15GameSetupProof.Opening(deck.ToArray());
            var p = g.Player1;
            var offered = p.HandZone.Select(c => c.Id).ToArray();
            Core2026Proof.Check(g.Process(ChooseTask.Mulligan(p, new())), "short mulligan accepted");
            Core2026Proof.Check(p.HandZone.All(c => c.Card.Id == "CS2_182") &&
                p.HandZone.Select(c => c.Id).Skip(available).SequenceEqual(offered.Skip(available)) &&
                (available == 0 || !offered.Contains(p.HandZone[0].Id) && p.DeckZone.Any(c => c.Id == offered[0])),
                "keep unfillable slots and exclude pending start cards");
            if (!excluded && available == 1)
            {
                Core2026Proof.Check(g.Process(ChooseTask.Mulligan(g.Player2, g.Player2.Choice.Choices.ToList())), "opponent keeps");
                g.MainBegin();
                Core2026Proof.Check(p.HandZone.Last().Id == offered[0] && p.DeckZone.Count == 0, "returned card eligible on first draw");
            }
        }
        foreach (bool random in new[] { false, true })
        {
            var legacy = Opening(1, true, legacy: true);
            legacy.Player1.DeckZone.DrawWithRandom = random;
            int returned = legacy.Player1.HandZone[0].Id;
            Core2026Proof.Check(legacy.Process(ChooseTask.Mulligan(legacy.Player1, new())) && legacy.Player1.HandZone[2].Id == returned,
                "legacy replay retains the original sequential deal");
        }
        Console.WriteLine("PASS mulligan replacements: 24 openings, 4 short decks, first draw, legacy, clone and snapshot");
    }

    private static Game Opening(int first, bool history, bool legacy = false)
    {
        var deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList();
        var g = new Game(new GameConfig { RandomSeed = 8900001, StartPlayer = first, Shuffle = true,
            FormatType = FormatType.FT_STANDARD, SkipMulligan = false, History = history, Logging = false,
            Player1HeroClass = CardClass.MAGE, Player2HeroClass = CardClass.MAGE,
            Player1Deck = deck, Player2Deck = deck.ToList(), LegacyPoolReplay = legacy });
        g.StartGame();
        return g;
    }
}

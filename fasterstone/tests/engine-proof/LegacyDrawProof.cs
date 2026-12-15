using SabberStoneCore.Enums;
using static Core2026Proof;

internal static class LegacyDrawProof
{
    [GroupProof("witchwood-piper")]
    internal static void WitchwoodPiper()
    {
        foreach (bool second in new[] { false, true })
        foreach (string[] deck in new[]
        {
            new[] { "CS2_231", "CS2_182", "CS2_008" },
            new[] { "CS2_231", "CS2_182" },
            new[] { "CS2_182", "CS2_231" },
            new[] { "CS2_231", "CS2_182", "CS2_231", "CS2_008" },
            new[] { "CS2_182", "CS2_008" },
            new[] { "CS2_008" },
            Array.Empty<string>()
        })
        {
            var g = CorpseProof.NewGame(CardClass.ROGUE, enabled: false);
            if (second) End(g);
            PoolPilotProof.EmptyHand(g.CurrentPlayer);
            VhWindowEventsProof.Deck(g.CurrentPlayer, deck);
            PoolPilotProof.Resume(g, branch =>
            {
                var owner = branch.CurrentPlayer;
                var before = owner.DeckZone.ToArray();
                var rng = branch.Random.Clone();
                string cheapest = deck.Contains("CS2_231") ? "CS2_231" : "CS2_182";
                var candidates = before.Where(c => c.Card.Id == cheapest).ToArray();
                var selected = candidates.Length == 0 ? null : candidates[candidates.Length == 1 ? 0 : rng.Next(candidates.Length)];
                int draws = owner.NumCardsDrawnThisTurn;
                int health = owner.Hero.Health;
                Play(branch, owner, "GIL_584");
                string label = $"Piper P{owner.PlayerId} {string.Join(',', deck)}";
                Core2026Proof.Check(owner.HandZone.SingleOrDefault() == selected &&
                    owner.DeckZone.SequenceEqual(before.Where(c => c != selected)), label + " draw selected lowest-cost minion");
                Core2026Proof.Check(owner.NumCardsDrawnThisTurn == draws + (selected == null ? 0 : 1) &&
                    owner.Hero.Health == health && branch.Random.CaptureState().Equals(rng.CaptureState()), label + " draws, fatigue and RNG");
            });
        }
        Console.WriteLine("PASS Witchwood Piper: both seats, top and buried minions, ties, no minion and empty deck");
    }
}

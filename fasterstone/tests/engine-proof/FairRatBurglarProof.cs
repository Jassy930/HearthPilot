using SabberStoneCore.Enums;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class FairRatBurglarProof
{
    [GroupProof("fair-rat-burglar")]
    internal static void Run()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (int mode in new[] { 0, 1, 2, 3, 4 })
        {
            var game = HistoryFactsProof.Fixture();
            if (seat == 2) End(game);
            var owner = game.CurrentPlayer;
            var enemy = owner.Opponent;
            var old = Add(enemy, "CS2_182");
            End(game);
            End(game);
            Summon(owner, "JAIL_205");
            if (mode == 4) enemy.SetasideZone.Add(enemy.HandZone.Remove(old));
            var fresh = Add(enemy, "CS2_029");
            if (mode == 1) enemy.SetasideZone.Add(enemy.HandZone.Remove(old));
            if (mode == 2) fresh[GameTag.REVEALED] = 1;
            var branch = FairBotState.CreateTemplate(game, seat, DeckStyle.Control, new FairOptions {
                TrackOwnDeck = true, RemoveOpponentSecrets = true, ShowOwnCarriedCards = true
            }).Instantiate(37).FingerprintGame;
            var actor = branch.CurrentPlayer;
            var hidden = actor.Opponent.HandZone.First(c => c is Unknown);
            bool refused = false;
            try { branch.HistoryFacts.Query.LatestHandEntry(hidden.Id); }
            catch (NotSupportedException) { refused = true; }
            Core2026Proof.Check(refused, "Burglar must not unlock private historical identity.");
            if (mode == 3)
            {
                var removed = Add(actor.Opponent, "CS2_023");
                actor.Opponent.SetasideZone.Add(actor.Opponent.HandZone.Remove(removed));
            }
            var added = Add(actor.Opponent, "CS2_231");
            End(branch);
            var transfers = branch.HistoryFacts.Query.Transfers().ToArray();
            Core2026Proof.Check(transfers.Length == (mode == 1 ? 1 : 2) &&
                transfers.Last().EntityId == added.Id && added.Controller == actor &&
                (mode == 1 || mode == 2 || !transfers.First().DefinitionKnown) &&
                (mode != 2 || transfers.First().Definition.ReadDefinition().Id == "CS2_029"),
                "Burglar must keep simulated entries and discount ambiguous exits.");
            End(game);
            Core2026Proof.Check(fresh.Controller == owner && old.Controller == enemy,
                "Live theft must still identify the actual new card.");
        }
        Console.WriteLine("PASS fair Rat Burglar: both seats, masked entries, exits, reveals and branch additions");
    }
}

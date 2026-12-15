using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;
using static DiscoverRealProof;

internal static class FairAugurProof
{
    [GroupProof("fair-augur")]
    internal static void Run()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (bool priorEntry in new[] { false, true })
        {
            var game = HistoryFactsProof.Fixture();
            if (seat == 2) End(game);
            var owner = game.CurrentPlayer;
            var enemy = owner.Opponent;
            for (int i = 0; i < 5; i++)
            {
                var card = Add(enemy, "CS2_182");
                if (priorEntry) Return(enemy, card);
            }
            var source = Play(game, owner, "JAIL_303");
            var pending = game.SaveSnapshot();
            var root = FairBotState.CreateTemplate(game, seat, DeckStyle.Control,
                new FairOptions { TrackOwnDeck = true, RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                    ShowOwnCarriedCards = true, ShowPublicCaptures = true }).Instantiate(37);
            var world = root.FingerprintGame;
            var offers = Offers(world);
            var ids = offers.Select(Bound).ToHashSet();
            Assert(ids.Count == 3 && world.CurrentPlayer.Opponent.HandZone.Count == 5 &&
                world.CurrentPlayer.Opponent.HandZone.All(c => ids.Contains(c.Id) ? c.Card.Id == "CS2_182" : c is Unknown),
                "Augur sees only the three displayed hand entities.");

            foreach (var offer in offers)
            {
                int target = Bound(offer);
                bool denied = false;
                try { _ = world.HistoryFacts.Query.Residences(target, Zone.HAND); }
                catch (NotSupportedException e) when (HistoryFacts.IsPrivateRefusal(e)) { denied = true; }
                Assert(denied, "Augur must not gain access to the enemy's past hand entries.");
                var move = BotAction.From(ChooseTask.Pick(world.CurrentPlayer, offer.Id));
                var branch = root.ApplyLegal(move).FingerprintGame;
                var real = Game.LoadSnapshot(pending);
                Answer(real, offer.Id);
                var restored = Game.LoadSnapshot(real.SaveSnapshot());
                foreach (string mode in new[] { "death", "left", "returned", "other", "bounce", "silence" })
                {
                    Resolve(branch.CloneExact(), source.Id, target, mode);
                    Resolve(restored.CloneExact(), source.Id, target, mode);
                }
            }
            Assert(Offers(world).Length == 3 && game.SaveSnapshot().SequenceEqual(pending),
                "A simulated answer mutated its parent or the live choice.");
        }
        Console.WriteLine("PASS fair Augur: both seats, private history, all offers, hand re-entry, bounce and snapshots");
    }

    private static void Return(Controller owner, IPlayable card)
    {
        owner.SetasideZone.Add(owner.HandZone.Remove(card));
        Generic.AddHandPhase(owner, owner.SetasideZone.Remove(card));
    }

    private static void Resolve(Game game, int source, int target, string mode)
    {
        var augur = (Minion)game.IdEntityDic[source];
        var enemy = augur.Controller.Opponent;
        var chosen = game.IdEntityDic[target];
        if (mode == "left") enemy.SetasideZone.Add(enemy.HandZone.Remove(chosen));
        if (mode == "returned") Return(enemy, chosen);
        if (mode == "other") Return(enemy, enemy.HandZone.First(c => c.Id != target && c is not Unknown));
        if (mode == "silence") augur.Silence();
        if (mode == "bounce") Generic.ReturnToHandBlock(augur.Controller, augur);
        else Kill(game, augur);
        bool discard = mode is "death" or "other";
        Assert(enemy.DiscardedEntities.Count == (discard ? 1 : 0) &&
            (chosen.Zone == enemy.GraveyardZone) == discard &&
            enemy.HandZone.Count == (discard || mode == "left" ? 4 : 5), "Wrong Augur target after " + mode);
    }
}

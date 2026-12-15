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
        foreach (int size in new[] { 0, 1, 2, 3, 5 })
            BeforePlay(seat, size);

        foreach (int seat in new[] { 1, 2 })
        foreach (string mode in new[] { "live", "swap", "next", "return", "other", "legacy" })
            Reproject(seat, mode);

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
            var root = Root(game, seat);
            var world = root.FingerprintGame;
            var offers = Offers(world);
            var ids = offers.Select(Bound).ToHashSet();
            Assert(ids.Count == 3 && world.CurrentPlayer.Opponent.HandZone.Count == 5 &&
                world.CurrentPlayer.Opponent.HandZone.All(c => ids.Contains(c.Id) ? c.Card.Id == "CS2_182" : c is Unknown),
                "Augur sees only the three displayed hand entities.");

            foreach (var offer in offers)
            {
                // 同一展示选项在模拟里绑定匿名槽，实局的死亡弃牌仍须命中原始手牌。
                int target = Bound(offer);
                int realTarget = Bound(game.IdEntityDic[offer.Id]);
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
                    Resolve(restored.CloneExact(), source.Id, realTarget, mode);
                }
            }
            Assert(Offers(world).Length == 3 && game.SaveSnapshot().SequenceEqual(pending),
                "A simulated answer mutated its parent or the live choice.");
        }
        Console.WriteLine("PASS fair Augur: both seats, anonymous previews, private history, all offers, hand re-entry, bounce and snapshots");
    }

    private static FairBotState Root(Game game, int seat) =>
        FairBotState.CreateTemplate(game, seat, DeckStyle.Control,
            new FairOptions { TrackOwnDeck = true, RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                ShowOwnCarriedCards = true, ShowPublicCaptures = true }).Instantiate(37);

    private static void BeforePlay(int seat, int size)
    {
        var game = HistoryFactsProof.Fixture();
        if (seat == 2) End(game);
        var player = game.CurrentPlayer;
        var augur = Add(player, "JAIL_303");
        for (int i = 0; i < size; i++) Add(player.Opponent, i % 2 == 0 ? "CS2_182" : "CS2_029");
        var root = Root(game, seat);
        Assert(root.Facts.Opponent.Hand.All(c => c.Unknown), "Augur preview must start without enemy hand identities.");
        var move = root.Actions.First(a => a.Source == augur.Id);
        var preview = root.ApplyLegal(move);
        var world = preview.FingerprintGame;
        var offers = Offers(world);
        Assert(offers.Length == Math.Min(size, 3) && offers.Select(Bound).Distinct().Count() == offers.Length &&
            offers.All(c => c is Unknown && world.CurrentPlayer.Opponent.HandZone.Any(h => h.Id == Bound(c) && h is Unknown)),
            "Augur must create distinct anonymous offers without inspecting the live hand.");
        Assert(size == 0 ? preview.CanExpand : !preview.CanExpand && preview.Actions.Length == 0,
            "Search must stop on an unknown choice and continue on an empty hand.");
        PlayEntity(game, player, augur);
        Assert(Offers(game).Length == offers.Length && Offers(game).All(c => c is not Unknown),
            "The live choice must still expose its sampled offers.");
    }

    private static void Return(Controller owner, IPlayable card)
    {
        owner.SetasideZone.Add(owner.HandZone.Remove(card));
        Generic.AddHandPhase(owner, owner.SetasideZone.Remove(card));
    }

    private static void Reproject(int seat, string mode)
    {
        var game = HistoryFactsProof.Fixture();
        if (seat == 2) End(game);
        var owner = game.CurrentPlayer;
        var enemy = owner.Opponent;
        var shown = Add(enemy, "CS2_182");
        shown[GameTag.REVEALED] = 1;
        var other = Add(enemy, "CS2_182");
        var target = Add(enemy, "CS2_029");
        var source = Play(game, owner, "JAIL_303");
        Answer(game, Offers(game).Single(c => Bound(c) == target.Id).Id);
        if (mode == "swap") enemy.HandZone.Swap(target, other);
        if (mode == "next") { End(game); End(game); }
        if (mode == "return") Return(enemy, target);
        if (mode == "other") Return(enemy, other);
        if (mode == "legacy") Watch(source).NativeTags.Remove(DiscoverRealRules.Residence);
        var saved = Game.LoadSnapshot(game.SaveSnapshot());
        var world = Root(saved, seat).FingerprintGame;
        var player = world.CurrentPlayer;
        var watch = Watch(world.IdEntityDic[source.Id]);
        Assert(watch[DiscoverRealRules.WatchedTurn] == 0 && player.Opponent.HandZone.First().Card.Id == "CS2_182",
            "Augur retained a private counter or replaced a revealed hand card.");
        var slot = player.Opponent.HandZone.First(c => c is Unknown);
        bool active = mode is "live" or "swap" or "next";
        Assert(Bound(watch) == (active ? slot.Id : 0) && (watch[DiscoverRealRules.Residence] != 0) == active,
            "Augur used a real hidden position or followed an ambiguous departure: " + mode);
        int handSize = player.Opponent.HandZone.Count;
        Kill(world, (Minion)world.IdEntityDic[source.Id]);
        Assert(player.Opponent.HandZone.Count == handSize - (active ? 1 : 0) &&
            player.Opponent.HandZone.First().Card.Id == "CS2_182" &&
            (slot.Zone == player.Opponent.GraveyardZone) == active, "Wrong anonymous Augur discard: " + mode);
        Kill(saved, (Minion)saved.IdEntityDic[source.Id]);
        Assert(saved.CurrentPlayer.Opponent.DiscardedEntities.Contains(target.Id) == (mode != "return"),
            "Projection changed the authoritative discard: " + mode);

        static Enchantment Watch(IPlayable minion) => minion.AppliedEnchantments.Single(c => c.Card.Id == "JAIL_303e");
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

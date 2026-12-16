using SabberStoneCore.Actions;
using SabberStoneCore.Auras;
using SabberStoneCore.CardSets.Client.Sets;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;

internal static class FairTurnExpiryProof
{
    [GroupProof("fair-turn-expiry")]
    internal static void Run()
    {
        foreach (int seat in new[] { 2, 1 })
        {
            Core2026Proof.Check(ReplaceHero(seat, "CS2_182") == ReplaceHero(seat, "CS2_029"),
                "A private hand identity changed the projected turn.");
            HiddenCreation(seat);
        }
        Console.WriteLine("PASS fair turn expiry: both seats, retired hero, visible buff, reused slots and live snapshots");
    }

    private static void HiddenCreation(int seat)
    {
        var game = ImbueProof.Make(CardClass.DEATHKNIGHT);
        if (seat == 2) End(game);
        var player = game.CurrentPlayer;
        var enemy = player.Opponent;
        var dragon = VictorNefarius.Candidates(game, enemy, true).Single(c => c.Id == "END_022");
        var undead = VictorNefarius.Candidates(game, enemy, false, 10 - dragon.Cost).Single(c => c.Id == "JAIL_204");
        var definition = GeneratedDefinitionRules.Creation(dragon, undead);
        var visible = Generic.DrawCard(player, definition);
        // 两轮发现各有三个私有选项。遮罩后旧编号可能越界，也可能被后续公开实体保留为空槽。
        for (int i = 0; i < 6; i++)
            Entity.FromCard(enemy, i < 3 ? dragon : undead, new EntityData { [Generic.PrivateDecisionOfferTag] = enemy.PlayerId }, enemy.SetasideZone);
        var hidden = Generic.DrawCard(enemy, definition);
        game.AuraUpdate();
        foreach (bool reuse in new[] { false, true })
        {
            if (reuse) Add(player, "CS2_029");
            var restored = Game.LoadSnapshot(game.SaveSnapshot());
            var root = FairBotState.CreateTemplate(restored, seat, DeckStyle.Control, new FairOptions {
                TrackOwnDeck = true, MaterializeOwnDeckTriggers = true
            }).Instantiate(37);
            var world = root.FingerprintGame;
            Core2026Proof.Check(world.IdEntityDic.TryGetValue(hidden.Id, out var old) == reuse && (!reuse || old is Unknown),
                "Expected the hidden creation's old ID to be removed or reused by an anonymous slot.");
            Core2026Proof.Check(root.CanExpand && root.Facts.Opponent.Hand.Single() is { Unknown: true, Cost: 0 } &&
                world.Auras.Single().Owner == world.IdEntityDic[visible.Id] && world.IdEntityDic[visible.Id].Cost == 2,
                "Only the observer's visible creation may retain its adaptive cost.");
            var end = root.ForReplyEndTurn();
            var guesses = end.FingerprintGame.CurrentPlayer.HandZone.Where(c => c is Unknown).Select(_ => "CS2_182").ToArray();
            var reply = end.Determinize(guesses, 71).ForReply(keepDeckOrder: true);
            foreach (var branch in new[] { reply.ForkForSearch(null), reply.ForReplyEndTurn() })
                Core2026Proof.Check(branch.FingerprintGame.Auras.Count == 0 &&
                    branch.FingerprintGame.IdEntityDic[visible.Id] is Unknown { Cost: 0 } &&
                    branch.Facts.Opponent.Hand.All(c => !c.Unknown || c.Cost == 0),
                    "A reply clone or pass cannot reactivate a hidden cost on the original player's anonymous hand.");
            Core2026Proof.Check(restored.Auras.Count == 2 && game.Auras.Count == 2 &&
                hidden.OngoingEffect is MultiAura { On: true } && hidden.Cost == 2 && visible.Cost == 2,
                "Projection must not retire a live creation's cost.");
        }
    }

    private static string ReplaceHero(int seat, string hidden)
    {
        var game = HistoryFactsProof.Fixture();
        if (seat == 2) End(game);
        var owner = game.CurrentPlayer;
        Add(owner.Opponent, hidden);
        var target = Summon(owner.Opponent, "CS2_182");
        var retired = owner.Hero;
        Play(game, owner, "TIME_218", target);
        Play(game, owner, "CATA_190h");
        B14H3LifecycleProof.Answer(game, "CATA_190t10");
        Play(game, owner, "TIME_218", target);
        var live = owner.Hero;
        Core2026Proof.Check(retired.Zone == owner.SetasideZone && retired.AttackDamage == 1 && live.AttackDamage == 1 &&
            game.OneTurnEffects.Select(e => e.entityId).SequenceEqual(new[] { retired.Id, live.Id }),
            "Both heroes must have separate one-turn effects before projection.");
        var snapshot = game.SaveSnapshot();
        var root = FairBotState.CreateTemplate(game, seat, DeckStyle.Control, new FairOptions {
            TrackOwnDeck = true, MaterializeOwnDeckTriggers = true, RemoveOpponentSecrets = true,
            ShowOwnCarriedCards = true, ShowPublicCaptures = true
        }).Instantiate(37);
        var before = root.FingerprintGame;
        var reused = before.IdEntityDic[retired.Id];
        Core2026Proof.Check(reused.Zone.Type == Zone.DECK && before.CurrentPlayer.Opponent.HandZone.Single() is Unknown,
            "The old hero number must now identify a deck slot and the opposing hand must stay hidden.");
        var end = BotAction.From(EndTurnTask.Any(owner));
        var after = root.Apply(end).FingerprintGame;
        Core2026Proof.Check(before.OneTurnEffects.Single().entityId == live.Id && before.CurrentPlayer.Hero.AttackDamage == 1 &&
            after.CurrentPlayer.PlayerId != seat && after.CurrentPlayer.Opponent.Hero.AttackDamage == 0 &&
            after.OneTurnEffects.Count == 0, "Only the visible hero's effect may expire in the simulation.");

        var sample = root.ForkForSearch(null);
        var world = sample.FingerprintGame;
        var slot = world.IdEntityDic[retired.Id];
        if (slot is Unknown) FairBotState.ReplaceUnknown(world, slot.Controller, slot, "CS2_182");
        ((Minion)world.IdEntityDic[retired.Id]).AttackDamage = 7;
        var next = sample.ApplyLegal(end).FingerprintGame;
        Core2026Proof.Check(((Minion)next.IdEntityDic[retired.Id]).AttackDamage == 7,
            "The retired hero's expiry reduced the Attack of an unrelated sample.");

        Core2026Proof.Check(game.OneTurnEffects.Count == 2 && retired.AttackDamage == 1 && live.AttackDamage == 1,
            "A branch removed effects from the live game.");
        var restored = Game.LoadSnapshot(snapshot);
        End(restored);
        End(game);
        Core2026Proof.Check(retired.AttackDamage == 0 && live.AttackDamage == 0 && game.OneTurnEffects.Count == 0 &&
            restored.OneTurnEffects.Count == 0 && ((Hero)restored.IdEntityDic[retired.Id]).AttackDamage == 0 &&
            restored.CurrentPlayer.Opponent.Hero.AttackDamage == 0 &&
            restored.HistoryFacts.CanonicalText() == game.HistoryFacts.CanonicalText(),
            "Live play and a restored game must both expire the original effects.");
        return after.HistoryFacts.CanonicalText();
    }
}

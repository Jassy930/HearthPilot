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
            Core2026Proof.Check(ReplaceHero(seat, "CS2_182") == ReplaceHero(seat, "CS2_029"),
                "A private hand identity changed the projected turn.");
        Console.WriteLine("PASS fair turn expiry: both seats, retired hero, visible buff, reused slots and live snapshots");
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

using HsSim;
using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using static Core2026Proof;

internal static class RecordedRulesProof
{
    internal static void Run()
    {
        var record = new GameRecord { ReplaySchema = 3, PoolManifestHash = RecordedRules.VioletHold,
            PoolPolicyVersion = "offline-standard/2", BoardTransformAgeVersion = Simulation.CurrentBoardTransformAgeVersion };
        var live = PoolSnapshots.ForReplay(record.PoolManifestHash);
        var power = Cards.FromId("EDR_892").Power;
        using (var current = RecordedRules.Open(record))
            Core2026Proof.Check(current == null, "new recordings with an old pool still use current rules");
        Verify(live, false);
        record.BoardTransformAgeVersion = null;
        using (var old = RecordedRules.Open(record))
            Verify(old.Pools, true);
        Verify(live, false);

        record.PoolPolicyVersion = "invalid";
        bool rejected = false;
        try
        {
            using var old = RecordedRules.Open(record);
            Simulation.Create(record, replay: true, pools: old.Pools);
        }
        catch (InvariantException error) when (error.Invariant == "replay.pool") { rejected = true; }
        Core2026Proof.Check(rejected && ReferenceEquals(power, Cards.FromId("EDR_892").Power), "reject wrong policy and restore the original task");
        Verify(live, false);
        Console.WriteLine("PASS recorded rules: original and current definitions, clone/load, restoration on success and rejection");
    }

    private static void Verify(OfflinePoolManifest pools, bool old)
    {
        VerifyFirstPlayer(pools, old);
        var game = CthunRulesProof.Fixture();
        game.RestoreOfflinePools(pools);
        var spell = Add(game.Player1, "CATA_581");
        Core2026Proof.Check(spell.Cost == (old ? 6 : 5) && spell.Card[GameTag.COST] == spell.Cost, "generated spell cost and printed tag");
        Core2026Proof.Check(Add(game.Player1, "BE_012")[GameTag.TAG_SCRIPT_DATA_NUM_1] == (old ? 2 : 1), "held Shadow threshold");
        var dead = Summon(game.Player1, "EDR_110");
        dead.Silence();
        Kill(game, dead);
        game.Player1.SetasideZone.Add(game.Player1.GraveyardZone.Remove(dead));
        foreach (var branch in new[] { game.CloneExact(history: true), Game.LoadSnapshotWithPools(game.SaveSnapshot(), pools), game })
        {
            var player = branch.Player1;
            Core2026Proof.Check(CthunRules.TrySimulateLiveAbility(branch, player, "BE_013t1") && player.Opponent.Hero.Damage == (old ? 7 : 6), "Wrath");
            Core2026Proof.Check(CthunRules.TrySimulateLiveAbility(branch, player, "BE_013t4", multiplier: 3) &&
                player.BoardZone.Count(m => m.Card.Id == "BE_013t5" && m.Health == (old ? 9 : 6)) == 2, "amplified Servants");
            var legendary = Summon(player, "EX1_116");
            Core2026Proof.Check(Cards.FromId("DINO_402").GetValidPlayTargets(player).Contains(legendary) == old, "Bat Mask legendary target");
            var bat = Summon(player, "EDR_892");
            Core2026Proof.Check(bat.Card.ConsumesHistory != old, "Felbat history enrollment");
            Kill(branch, bat);
            Core2026Proof.Check(player.BoardZone.Count(m => m.Card.Id == "EDR_110") == (old ? 0 : 2), "corpse removed before Felbat dies");
        }
    }

    private static void VerifyFirstPlayer(OfflinePoolManifest pools, bool old)
    {
        foreach (int ordinary in new[] { 1, 2 })
        foreach (int aya in new[] { 0, 1, 2, 3 })
        {
            var a = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList();
            var b = a.ToList();
            if ((aya & 1) != 0) a[0] = Cards.FromId("JAIL_504");
            if ((aya & 2) != 0) b[0] = Cards.FromId("JAIL_504");
            var game = new Game(new GameConfig
            {
                RandomSeed = 6, StartPlayer = ordinary, ReplayPools = pools, Shuffle = true, SkipMulligan = false,
                Player1HeroClass = CardClass.ROGUE, Player2HeroClass = CardClass.ROGUE,
                Player1Deck = a, Player2Deck = b, History = true
            });
            game.StartGame();
            int assigned = aya == 1 ? 2 : aya == 2 ? 1 : ordinary;
            bool both = old && ordinary != assigned;
            int first = both ? 1 : assigned;
            Core2026Proof.Check(game.FirstPlayer.PlayerId == first && game.CurrentPlayer == game.FirstPlayer &&
                game.FirstPlayer[GameTag.FIRST_PLAYER] == 1 && game.FirstPlayer.Opponent[GameTag.FIRST_PLAYER] == (both ? 1 : 0) &&
                game.FirstPlayer.Choice.Choices.Count == 3 && game.FirstPlayer.Opponent.Choice.Choices.Count == 5 &&
                Simulation.Legal(game).Count == (first == 1 ? 32 : 8),
                $"Aya opening: old={old} ordinary={ordinary} aya={aya} first={game.FirstPlayer.PlayerId}");
        }
    }
}

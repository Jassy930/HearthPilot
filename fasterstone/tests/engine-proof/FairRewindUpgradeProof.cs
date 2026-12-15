using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;

internal static class FairRewindUpgradeProof
{
    [GroupProof("fair-rewind-upgrade")]
    internal static void Run()
    {
        foreach (int seat in new[] { 1, 2 })
            Core2026Proof.Check(Retry(seat, "CS2_182") == Retry(seat, "CS2_029"),
                "A hidden hand card changed the projected rewind.");
        Console.WriteLine("PASS fair rewind: hand upgrade on both seats, live packets, snapshot and silent retries");
    }

    private static string Retry(int seat, string hidden)
    {
        var game = HeraldProof.New(CardClass.SHAMAN, opponent: CardClass.SHAMAN);
        if (seat == 2) End(game);
        var player = game.CurrentPlayer;
        Add(player.Opponent, hidden);
        var held = Add(player, "JAIL_801");
        int slot = held.ZonePosition;
        Play(game, player, "GAME_005");
        Play(game, player, "GAME_005");
        Core2026Proof.Check(held[GameTag.TAG_SCRIPT_DATA_NUM_1] == 1, "Missing the final spell before upgrade.");
        Play(game, player, "TIME_014");
        CheckUpgrade(game, true);
        var bytes = game.SaveSnapshot();
        var root = FairBotState.CreateTemplate(game, seat, DeckStyle.Control, new FairOptions {
            TrackOwnDeck = true, MaterializeOwnDeckTriggers = true, RemoveOpponentSecrets = true
        }).Instantiate(37);
        var retry = root.Apply(BotAction.From(ChooseTask.Pick(player, game.Rewind.RewindEntityId))).FingerprintGame;
        var keep = root.Apply(BotAction.From(ChooseTask.Pick(player, game.Rewind.KeepEntityId))).FingerprintGame;
        CheckUpgrade(retry, false);
        CheckUpgrade(keep, false);
        Core2026Proof.Check(retry.ReplayedFromHistoryCount.HasValue && !keep.ReplayedFromHistoryCount.HasValue &&
            retry.CurrentPlayer.Opponent.HandZone.All(c => c is Unknown) && bytes.SequenceEqual(game.SaveSnapshot()),
            "Retry must only replay its own projected baseline.");
        foreach (var live in new[] { Game.LoadSnapshot(bytes), game })
        {
            Core2026Proof.Check(live.Process(ChooseTask.Pick(live.CurrentPlayer, live.Rewind.RewindEntityId)), "Retry rejected.");
            CheckUpgrade(live, true);
        }
        return retry.HistoryFacts.CanonicalText();

        void CheckUpgrade(Game branch, bool packets)
        {
            var current = branch.CurrentPlayer;
            Core2026Proof.Check(current.PlayerId == seat && current.NumSpellsPlayedThisGame == 3 && current.OverloadOwed == 3 &&
                current.HandZone[slot] is Minion { Card.Id: "JAIL_801t" } minion && minion.Id == held.Id,
                "The third completed spell must upgrade the held card exactly once.");
            var changes = branch.PowerHistory.Last.OfType<PowerHistoryChangeEntity>().Where(e => e.Entity.Id == held.Id).ToArray();
            Core2026Proof.Check(packets ? changes.Length == 1 && changes[0].CardId == "JAIL_801t" &&
                changes[0].Entity.Tags[GameTag.TAG_SCRIPT_DATA_NUM_1] == 0 && changes[0].Entity.Tags[GameTag.ATK] == 3 &&
                changes[0].Entity.Tags[GameTag.HEALTH] == 3 : branch.PowerHistory.Last.Count == 0 && branch.PowerHistory.Full.Count == 0,
                "Only retained logs must contain the completed CHANGE_ENTITY.");
        }
    }
}

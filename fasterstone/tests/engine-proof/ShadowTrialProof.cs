using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using static Core2026Proof;

// Moved from tests/transport-invariants/TransportDebtProof.cs: pure engine, no client.
// Regression for a strict-corpus crash: a Shadow of Demise that turns into a Kazakus trial copied the card but not
// its two chosen components, and the next objective tick dereferenced the missing component. The transformed card
// must keep both components, in order. The full game that found it is replays/transport-debt/runtime.json.
internal static class ShadowTrialProof
{
    internal static void Run()
    {
        foreach (string length in new[] { "CAP_405tb1", "CAP_405tb2", "CAP_405tb3" })
        {
            ReplayTrial(length);
            var game = OfflinePoolTestRecipes.NewGame();
            var p = game.Player1;
            var shadow = SabberStoneCore.Actions.Generic.DrawCard(p, SabberStoneCore.Model.Cards.FromId("CORE_RLK_567"));
            var trial = SabberStoneCore.Actions.Generic.DrawCard(p, SabberStoneCore.Model.Cards.FromId(length));
            var tags = new[] { SabberStoneCore.Enums.GameTag.MODULAR_ENTITY_PART_1, SabberStoneCore.Enums.GameTag.MODULAR_ENTITY_PART_2 };
            trial[tags[0]] = SabberStoneCore.Model.Cards.FromId("CAP_405t5").AssetId;
            trial[tags[1]] = SabberStoneCore.Model.Cards.FromId("CAP_405t8").AssetId;
            Core2026Proof.Check(game.Process(SabberStoneCore.Tasks.PlayerTasks.PlayCardTask.Any(p, trial)), "play trial " + length);
            var transformed = game.IdEntityDic[shadow.Id];
            Core2026Proof.Check(transformed.Card.Id == length && tags.All(tag => transformed[tag] == trial[tag]),
                "Shadow of Demise retains ordered trial components: " + length);
        }
        Console.WriteLine("PASS Shadow of Demise copies all three trial recipes");
    }

    private static void ReplayTrial(string length)
    {
        var game = CthunRulesProof.Fixture();
        var p = game.Player1;
        Play(game, p, "CAP_405");
        int first = game.IdEntityDic[p.Choice.Choices[0]].Card.AssetId;
        CthunRulesProof.PickTarget(game, p.Choice.Choices[0]);
        int second = game.IdEntityDic[p.Choice.Choices[0]].Card.AssetId;
        CthunRulesProof.PickTarget(game, p.Choice.Choices[0]);
        CthunRulesProof.Pick(game, length + "b");
        var trial = p.HandZone.Single();
        End(game);
        End(game);
        PlayEntity(game, p, trial);
        foreach (var branch in new[] { game.CloneExact(true), Game.LoadSnapshot(game.SaveSnapshot()), game })
        {
            var replay = branch.HistoryFacts.Query.Plays().Single(x => x.EntityId == trial.Id).Definition.Materialize();
            Core2026Proof.Check(replay[GameTag.MODULAR_ENTITY_PART_1] == first &&
                replay[GameTag.MODULAR_ENTITY_PART_2] == second && Cards.FromId(length)[GameTag.MODULAR_ENTITY_PART_1] == 0,
                "Trial history lost ordered components: " + length);
            Play(branch, branch.Player1, "JAIL_500");
            Core2026Proof.Check(branch.HistoryFacts.Query.Casts().Count(x => x.DbfId == trial.Card.AssetId &&
                x.Outcome == HistoryCastOutcome.Completed) == 2, "Slice and Dice must cast the trial again: " + length);
        }
    }
}

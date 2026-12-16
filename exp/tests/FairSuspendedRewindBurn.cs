using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Decisions;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void FairSuspendedRewindBurn()
    {
        var game = FairFixture(CardClass.ROGUE, seed: 1);
        var p = game.CurrentPlayer;
        p.BaseMana = 10;
        Add(p, "EX1_095", Zone.PLAY);
        Add(p, "EX1_095", Zone.PLAY);
        var spell = Add(p, "TIME_EVENT_999", Zone.HAND);
        while (!p.HandZone.IsFull) Add(p, "CS2_182", Zone.HAND);
        game.DeathProcessingAndAuraUpdate();
        var trace = FairTrace(game);

        void Burns(int expected)
        {
            int actual = game.PowerHistory.Full.OfType<PowerHistoryMetaData>()
                .Where(m => m.Type == MetaDataType.BURNED_CARD).Sum(m => m.Info.Count);
            int a = trace.Log(1).VisibleCounts()[29], b = trace.Log(2).VisibleCounts()[13];
            Require(actual == expected && a == actual && b == actual &&
                trace.Log(1).PublicContext().Counts[29] == actual && trace.Log(2).PublicContext().Counts[13] == actual &&
                game.HistoryFacts.Records.OfType<CardBurnedFact>().Count() == 1,
                $"Suspended Rewind: expected {expected} burns, power={actual}, seat1={a}, seat2={b}.");
        }

        FairMove(game, trace, t => t.Source == spell);
        Require(game.Resolution.HasSuspendedEffect, "Missing the first Discover.");
        FairBotState Root() => GumbelTemplate(game, 1, trace).Instantiate(-37);
        var first = Root().FingerprintGame.Random.CaptureState();
        Burns(1);
        FairMove(game, trace, t => t is ChooseTask);
        Burns(1);
        int retry = game.Rewind.RewindEntityId;
        var root = Root();
        var rewind = root.FingerprintGame.Random.CaptureState();
        var pick = BotAction.From(ChooseTask.Pick(p, retry));
        var branch = root.Apply(pick).FingerprintGame.Random.CaptureState();
        Require(branch.Equals(root.Apply(pick).FingerprintGame.Random.CaptureState()) &&
            rewind.Equals(root.FingerprintGame.Random.CaptureState()), "A retry changed its parent or sibling.");
        FairMove(game, trace, t => t is ChooseTask c && c.Choices.Contains(retry));
        Require(game.Resolution.HasSuspendedEffect, "Missing the second Discover.");
        var next = Root().FingerprintGame.Random.CaptureState();
        Require(!next.Equals(rewind) && !next.Equals(first) && !first.Equals(rewind),
            "Rewind reused a previous choice's effect stream.");
        Burns(2);
        var cursor = game.ReplayedFromHistoryCount;
        var offer = game.GetPendingDecisions().Single();
        var invalid = new DecisionAnswer(offer.Id, game.Player2.Id, new[] { offer.Options[0].OptionId });
        Require(cursor.HasValue && !game.TryAnswer(invalid, out _) && game.ReplayedFromHistoryCount == cursor,
            "A rejected answer must preserve the retry cursor.");
        Require(next.Equals(Root().FingerprintGame.Random.CaptureState()), "Rejected answer advanced the choice stream.");
        FairMove(game, trace, t => t is ChooseTask);
        Burns(2);
        Require(!game.ReplayedFromHistoryCount.HasValue, "The retry cursor survived another accepted answer.");
    }
}

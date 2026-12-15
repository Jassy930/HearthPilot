using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyAnonymousBurn()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string hidden in new[] { "CS2_182", "CS2_029" })
        foreach (int count in new[] { 9, 10 })
        {
            var deck = Enumerable.Repeat(hidden, 30).ToArray();
            var game = FairFixture(CardClass.DEMONHUNTER, own: deck, enemy: deck, seed: 1);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var own = game.CurrentPlayer;
            own.BaseMana = 10;
            var foe = own.Opponent;
            while (foe.HandZone.Count < count) Add(foe, "CS2_182", Zone.HAND);
            Add(foe, "CORE_EX1_007", Zone.PLAY);
            var spell = Add(own, "TIME_441", Zone.HAND);
            game.DeathProcessingAndAuraUpdate();
            FairMove(game, trace, t => t.Source == spell);
            var offer = game.Rewind;
            var retry = ChooseTask.Pick(own, offer.RewindEntityId);
            var view = SrbFair(game, seat, 37, trace.Ledger(seat));
            var branch = trace.ForkReplay();
            int cursor = trace.Log(seat).Count;
            branch.BeforeTask(game, Legal(game, 0), retry, false);
            var after = view.ApplyLegal(BotAction.From(retry));
            branch.AfterTask(after.FingerprintGame);
            FairMove(game, trace, t => t is ChooseTask choice && choice.Choices.Contains(offer.RewindEntityId));
            Verify(count == 10 ? 1 : 0);
            var before = after.FingerprintGame;
            var legal = Legal(before, 1);
            branch.BeforeTask(before, legal, legal.Single(t => t is EndTurnTask), true);
            var next = after.ForReplyEndTurn().FingerprintGame;
            branch.AfterTask(next);
            branch.BeforeDecision(next);
            FairMove(game, trace, t => t is EndTurnTask);
            Verify(count == 10 ? 2 : 1);
            var eot = branch.EotSamples.Single();
            Require(next.Turn == game.Turn && eot.Turn == next.Turn && eot.State.Dense128[107] == 0.1f &&
                eot.EventCursor == branch.Log(seat).Count && branch.Steps.Single().EventCursor == eot.EventCursor - 2,
                "Anonymous turn-start burn missing from EOT.");

            void Verify(int added)
            {
                foreach (int viewer in new[] { 1, 2 })
                {
                    var real = trace.Log(viewer);
                    var log = branch.Log(viewer);
                    var burns = log.Since(cursor).Where(e => e.EventType == AutoCardBurnedEventType).ToArray();
                    Require(burns.Length == added && burns.All(e => e.SourceCardId == "" && e.IsOwn == (viewer != seat)),
                        $"P{seat} viewer={viewer} expected {added} anonymous burns, got {burns.Length}.");
                    Require(log.All().Take(cursor).SequenceEqual(real.All().Take(cursor)) &&
                        real.All().Where(e => e.EventType == AutoCardBurnedEventType).All(e => e.SourceCardId == hidden),
                        "A branch overwrote the visible prefix or the live burn.");
                    var (counts, recent) = log.PublicContext();
                    var expected = real.PublicContext();
                    Require(counts.SequenceEqual(expected.Counts) && recent.SequenceEqual(expected.Window) &&
                        log.TurnStep == real.TurnStep && log.Count == real.Count, "Public burn history diverged.");
                }
            }
        }
    }
}

using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyRewindBurn(Func<Game> freshGame)
    {
        foreach (var (extra, retry, both) in new[] { (true, true, false), (false, true, false),
                                                    (false, false, false), (false, true, true) })
        {
            var game = freshGame();
            var own = game.CurrentPlayer;
            var enemy = own.Opponent;
            own.BaseMana = 10;
            while (!enemy.HandZone.IsFull) Add(enemy, "CS2_182", Zone.HAND);
            Add(enemy, "CORE_EX1_007", Zone.PLAY);
            if (extra) Add(enemy, "CS2_231", Zone.PLAY);
            if (both) QuestRules.AddPlayerEffect(own, own.Hero, "END_036e");
            var spell = Add(own, "TIME_441", Zone.HAND);
            game.DeathProcessingAndAuraUpdate();
            var first = new AutoEventLog(1);
            var second = new AutoEventLog(2);

            void Play(PlayerTask task)
            {
                var a = first.Before(game, task);
                var b = second.Before(game, task);
                Apply(game, task);
                first.After(game, a);
                second.After(game, b);
            }

            Play(LegalTasks(game).First(t => t.Source == spell));
            int cursor = first.Count;
            int facts = game.HistoryFacts.Count;
            var offer = game.Rewind;
            Require(offer != null && offer.KeepBoth == both && cursor == second.Count && cursor == (extra ? 1 : 2),
                "Unexpected first Rewind attempt.");
            Play(ChooseTask.Pick(own, retry ? offer.RewindEntityId : offer.KeepEntityId));
            bool replay = retry && !both;
            // seed 1 的额外随从让首次结算没有爆牌，重试后事实总数增加却复用了旧序号。
            if (extra)
                Require(game.HistoryFacts.Count > facts &&
                    game.HistoryFacts.Records.OfType<CardBurnedFact>().Single().Sequence <= facts,
                    "Fixture no longer reuses an observed history sequence.");
            int burns = game.PowerHistory.Full.OfType<PowerHistoryMetaData>()
                .Where(m => m.Type == MetaDataType.BURNED_CARD).Sum(m => m.Info.Count);
            Require(burns == (extra ? 0 : 1) + (replay ? 1 : 0), "Unexpected public burn metadata.");
            foreach (var log in new[] { first, second })
            {
                var added = log.Since(cursor);
                Require(added.Length == (replay ? 2 : 1) && added[0].EventType == AutoChoose + 1 &&
                    (!replay || added[1] is { EventType: AutoCardBurnedEventType, SourceCardId: "CS2_182" }
                        && added[1].IsOwn == (log == second)) &&
                    log.VisibleCounts()[log == first ? 13 : 29] == burns,
                    "Rewind lost a public burn or repeated a previous attempt.");
            }

            if (retry) continue;
            var reversed = AutoMatchTrace.ForTruncatedRollout(game, 1, 1, first, null, new BrainOptions()).Log(2);
            int start = reversed.Count;
            var end = EndTurnTask.Any(own);
            var pending = reversed.Before(game, end);
            Play(end);
            reversed.After(game, pending);
            var delta = reversed.Since(start);
            Require(delta.Length == 2 && delta[0].EventType == AutoEnd + 1 &&
                delta[1] is { EventType: AutoCardBurnedEventType, IsOwn: true } && delta[1].Turn == game.Turn &&
                reversed.VisibleCounts()[29] == second.VisibleCounts()[29],
                "Reversing a truncated history repeated a previous turn's burn.");
        }
    }
}

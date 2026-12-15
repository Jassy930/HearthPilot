using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyBoundActions()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (int pairedDraw in new[] { 0, 1, 2 })
        {
            bool pair = pairedDraw != 0;
            var list = Enumerable.Repeat("CS2_182", 30).ToArray();
            int top = seat == 1 ? 4 : 5;
            list[pairedDraw == 2 ? top : top + 1] = "CS2_231";
            list[11] = "CS2_200";
            var game = FairFixture(pair ? CardClass.WARLOCK : CardClass.ROGUE, list, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var ordinary = owner.HandZone.Where(c => c.Card.Id == "CS2_182").Select(c => c.Id).ToArray();
            var before = AutoFilterActions(Legal(game, trace.Steps.Count), trace.Facts(game, owner), false);
            Require(ordinary.Length >= 3 && Plays(before).Length == 1,
                "Ordinary identical copies should still share one action.");
            string source = pair ? "BE_EVENT_103" : "TLC_515";
            var card = Add(owner, source, Zone.HAND);
            FairMove(game, trace, t => t.Source == card);
            if (!pair) FairMove(game, trace, t => t is ChooseTask c && game.IdEntityDic[c.Choices.Single()].Card.Id == "CS2_182");
            int watched = owner.HandZone.Single(c => c.Card.Id == "CS2_182" && !ordinary.Contains(c.Id)).Id;
            var state = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
            var live = Legal(game, trace.Steps.Count);
            var facts = trace.Facts(game, owner);
            Require(facts.Own.Hand.Count(facts.IsBoundHand) == (pair ? 2 : 1) &&
                state.Facts.Own.Hand.Count(state.Facts.IsBoundHand) == (pair ? 2 : 1),
                "Only the owner's drawn cards should be bound.");
            Check(AutoFilterActions(live, facts, false));
            Check(V7FilterActions(live, facts, false));
            var branches = AutoSearchTasks(state);
            Check(branches);
            foreach (var task in Plays(branches))
            {
                bool marked = task.Source.Id == watched;
                var action = BotAction.From(task);
                var after = state.ApplyLegal(action).FingerprintGame.CurrentPlayer;
                var copy = game.CloneExact();
                Apply(copy, action.Resolve(copy.CurrentPlayer.Options()));
                if (pair)
                    Require(after.HandZone.Count == owner.HandZone.Count - (marked ? 2 : 1) &&
                        after.HandZone.Select(c => c.Card.Id).SequenceEqual(copy.CurrentPlayer.HandZone.Select(c => c.Card.Id)),
                        "Only Treasure Fiend's draw should discard its partner.");
                else
                    Require((after.Choice?.Choices.Count ?? 0) == (marked ? 2 : 0) &&
                        Offers(after).SequenceEqual(Offers(copy.CurrentPlayer)), "Only the map pick should give a second choice.");
            }

            void Check(PlayerTask[] tasks)
            {
                var ids = Plays(tasks).Select(t => t.Source.Id).ToArray();
                Require(ids.Length == 2 && ids.Contains(watched) && ids.Count(ordinary.Contains) == 1,
                    $"Pruning lost the distinction between a {source} binding and a normal copy (seat {seat}).");
            }
        }

        static PlayerTask[] Plays(PlayerTask[] tasks) => tasks.Where(t => t is PlayCardTask && t.Source.Card.Id == "CS2_182")
            .DistinctBy(t => t.Source.Id).ToArray();

        static IEnumerable<string> Offers(Controller player) =>
            player.Choice?.Choices.Select(id => player.Game.IdEntityDic[id].Card.Id) ?? Array.Empty<string>();
    }
}

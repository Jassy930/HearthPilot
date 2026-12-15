using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyUnderbellySlots()
    {
        const string source = DeckbuildingRules.Underbelly;
        string[] slots = { "BE_264", "BE_264", "BE_564" };
        var deck = Enumerable.Repeat("CS2_182", 29).Prepend(source).Select(Cards.FromId).ToArray();
        var sides = new Dictionary<string, string[]> { [source] = slots };
        foreach (int seat in new[] { 1, 2 })
        {
            var game = new Game(new GameConfig {
                Player1HeroClass = CardClass.HUNTER, Player2HeroClass = CardClass.HUNTER,
                Player1Deck = deck.ToList(), Player2Deck = deck.ToList(), Player1Sideboards = sides, Player2Sideboards = sides,
                FormatType = FormatType.FT_WILD, RandomSeed = 41, StartPlayer = 1, Shuffle = false,
                DrawWithRandom = false, SkipMulligan = true, History = true, Logging = false
            });
            game.StartGame();
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var king = owner.HandZone.Single(c => c.Card.Id == source);
            var early = FairChoiceTemplate(game, seat, trace).Instantiate(3);
            var future = early.ApplyLegal(BotAction.From(AutoSearchTasks(early).First(t => t.Source?.Id == king.Id)));
            FairMove(game, trace, t => t.Source == king);
            var pending = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
            foreach (var state in new[] { future, pending })
            {
                var player = state.FingerprintGame.CurrentPlayer;
                var tasks = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
                Require(Remaining(player).SequenceEqual(slots) && !Remaining(player.Opponent).Any()
                    && tasks.Select(t => player.Game.IdEntityDic[t.Choices.Single()].Card.Id).SequenceEqual(slots.Distinct()),
                    "Only the owner's remaining sideboard should produce distinct choices.");
                foreach (var task in tasks)
                {
                    string pick = player.Game.IdEntityDic[task.Choices.Single()].Card.Id;
                    var live = game.CloneExact();
                    var actual = live.CurrentPlayer;
                    Apply(live, ChooseTask.Pick(actual, actual.Choice.Choices.Single(i => live.IdEntityDic[i].Card.Id == pick)));
                    var result = state.ApplyLegal(BotAction.From(task));
                    var branch = result.FingerprintGame.CurrentPlayer;
                    var reward = branch.HandZone.Last();
                    Require(branch.HandZone.Count == actual.HandZone.Count && reward.Card.Id == pick &&
                        reward.Cost == actual.HandZone.Last().Cost && reward.Cost == Math.Max(0, reward.Card.Cost - 3) &&
                        Remaining(branch).SequenceEqual(Remaining(actual)) && Remaining(branch).Count() == 2,
                        "A sideboard choice must consume exactly one slot and deliver its discounted card.");
                    var end = result.ForReplyEndTurn();
                    int unknown = end.FingerprintGame.CurrentPlayer.HandZone.Count(c => c is Unknown);
                    var reply = end.Determinize(Enumerable.Repeat("CS2_182", unknown).ToArray(), 5).ForReply();
                    Require(!Remaining(reply.FingerprintGame.CurrentPlayer.Opponent).Any(),
                        "The replier inherited the other seat's sideboard.");
                }
            }
            Require(Remaining(owner).SequenceEqual(slots) && Remaining(owner.Opponent).SequenceEqual(slots)
                && owner.Choice.Choices.Count == 2, "Simulation consumed a live sideboard slot.");
        }

        static IEnumerable<string> Remaining(Controller player) =>
            DeckbuildingRules.Remaining(player, source).Select(c => c.Card.Id);
    }
}

using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyOddMap()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            var game = FairFixture(CardClass.HUNTER, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var source = Add(owner, "TLC_824", Zone.HAND);
            FairMove(game, trace, t => t.Source == source);
            var offers = owner.Choice.Choices.Select(id => game.IdEntityDic[id]).ToArray();
            var chosen = offers.OrderBy(c => c.Cost).First();
            var rejected = offers.Where(c => c != chosen).Select(c => c.Card.Id).ToArray();
            FairMove(game, trace, t => t is ChooseTask task && task.Choices.Contains(chosen.Id));
            var duplicate = Add(owner, chosen.Card.Id, Zone.HAND);
            var marker = owner.AppliedEnchantments.Single(e => e.Card.Id == "TLC_824e");
            var other = FairChoiceTemplate(game, 3 - seat, trace).Instantiate(3).FingerprintGame;
            Require(!PayloadRules.Entries(other.IdEntityDic[marker.Id]).Any(),
                "The opposite seat received private choices from Odd Map.");
            var state = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
            Require(state.Facts.Own.Hand.Single(state.Facts.IsBoundHand).EntityId == chosen.Id,
                "Odd Map did not distinguish the selected copy from its duplicate.");
            foreach (var card in new[] { duplicate, chosen })
            {
                var live = game.CloneExact();
                Apply(live, live.CurrentPlayer.Options().First(t => t.Source?.Id == card.Id));
                var branch = state.ApplyLegal(BotAction.From(AutoSearchTasks(state).First(t => t.Source?.Id == card.Id)));
                var result = branch.FingerprintGame;
                Require(Offers(live).SequenceEqual(card == chosen ? rejected : Array.Empty<string>()) &&
                    Offers(result).SequenceEqual(Offers(live)) &&
                    (result.CurrentPlayer.AppliedEnchantments?.Any(e => e.Id == marker.Id) == true) == (card == duplicate),
                    "Odd Map must retain only the rejected offers and watch the exact card.");
                if (card == duplicate) continue;
                var choices = AutoSearchTasks(branch).OfType<ChooseTask>().ToArray();
                Require(choices.Length == 2, "Missing Odd Map follow-up actions.");
                foreach (var task in choices)
                {
                    var bonus = branch.ApplyLegal(BotAction.From(task)).FingerprintGame.CurrentPlayer;
                    Require(bonus.HandZone.Last().Card.Id == result.IdEntityDic[task.Choices.Single()].Card.Id &&
                        bonus.Choice == null, "Odd Map did not deliver the selected bonus.");
                }
            }
            Require(PayloadRules.Entries(marker).Length == 3 && chosen.Zone == owner.HandZone,
                "A branch consumed a live Odd Map offer.");
        }

        static IEnumerable<string> Offers(Game game) =>
            game.CurrentPlayer.Choice?.Choices.Select(id => game.IdEntityDic[id].Card.Id) ?? Array.Empty<string>();
    }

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

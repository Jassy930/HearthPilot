using System.Text.Json;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyBoundActions()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            var first = RogueCopyActions(seat);
            var swapped = RogueCopyActions(seat, swap: true);
            Require(first.Picked != swapped.Picked && first.Input == swapped.Input &&
                first.Actions.Length == swapped.Actions.Length && first.Actions.ToHashSet().SetEquals(swapped.Actions),
                "Swapping identical starting copies changed the available hand pointers.");
            var hidden = RogueCopyActions(seat, changeHidden: true);
            Require(first.Input == hidden.Input && first.Actions.SequenceEqual(hidden.Actions),
                "A hidden deck or opponent hand change affected the policy input.");
        }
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

    private static (int Picked, string Input, AutoAction[] Actions) RogueCopyActions(int seat,
        bool swap = false, bool changeHidden = false)
    {
        const string agent = "CORE_EX1_134";
        var deck = RogueOfferDeck(seat, "TLC_515").Select(Cards.FromId).ToList();
        var game = new Game(new GameConfig {
            Player1HeroClass = CardClass.ROGUE, Player2HeroClass = CardClass.ROGUE,
            Player1Deck = deck, Player2Deck = deck.ToList(), FormatType = FormatType.FT_WILD,
            RandomSeed = seat == 1 ? 21 : 1, StartPlayer = 1, Shuffle = true, SkipMulligan = false,
            History = true, Logging = false
        });
        var owner = Seat(game, seat);
        var pile = owner.DeckZone;
        // 洗牌前只换两个同名实体，初始手牌、整副牌库的卡号顺序与发现内容均相同。
        if (swap) Exchange(pile.First(c => c.Card.Id == agent), pile.Last(c => c.Card.Id == agent));
        game.StartGame();
        var trace = FairTrace(game);
        for (int i = 0; i < 2; i++) FairMove(game, trace, t => t is ChooseTask c && c.Choices.Count == 0);
        if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
        owner.BaseMana = 10;
        game.SetRandomSeed(seat == 1 ? 1 : 14);
        FairMove(game, trace, t => t.Source?.Card.Id == "TLC_515");
        FairMove(game, trace, t => t is ChooseTask c && game.IdEntityDic[c.Choices.Single()].Card.Id == agent);
        if (changeHidden)
        {
            Exchange(pile.TopCard, pile.First(c => c.Card.Id != pile.TopCard.Card.Id));
            var hand = owner.Opponent.HandZone;
            hand[0].Cost = 8;
            hand.Swap(hand[0], hand[1]);
        }

        var facts = trace.Facts(game, owner);
        var live = AutoFilterActions(Legal(game, trace.Steps.Count), facts, false);
        var actions = new List<AutoAction>();
        var capture = new BeamVerifyEvaluator { Prior = (_, _, a) => { actions.Add(a); return 0; } };
        var policy = new AutoStoneSeatPolicy(capture, 37, seat, null, 0, 0, default, trace, 0, 1);
        policy.EvaluateRoot(game, owner, facts, live, out var root);
        var state = FairChoiceTemplate(game, seat, trace).Instantiate(3);
        var simulated = AutoSearchTasks(state);
        Require(actions.Where(a => a.SourceCardId == agent).Select(a => a.SourceTokenIdx).Distinct().Count() == 2 &&
            live.Select(BotAction.From).ToHashSet().SetEquals(simulated.Select(BotAction.From)),
            "The live and projected actions must include both SI:7 Agent copies.");
        return (owner.HandZone.Last().Id, JsonSerializer.Serialize(root, AutoJson) +
            JsonSerializer.Serialize(trace.Log(seat).Recent(), AutoJson), actions.ToArray());

        void Exchange(IPlayable a, IPlayable b)
        {
            var slots = pile.ToArray();
            pile.SetEntity(Array.IndexOf(slots, a), b);
            pile.SetEntity(Array.IndexOf(slots, b), a);
        }
    }
}

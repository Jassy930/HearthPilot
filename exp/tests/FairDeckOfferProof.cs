using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyDeckOffers()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            Require(Copy(seat, 7).SequenceEqual(Copy(seat, 9)), "A private deck gift changed the opponent's search.");
            PutOnTop(seat, "CAP_403");
            PutOnTop(seat, "TLC_521");
        }

        static List<string> Copy(int seat, int seed)
        {
            var plain = Enumerable.Repeat("CS2_182", 30).ToArray();
            var deck = plain.ToArray();
            deck[10] = "EDR_487";
            deck[11] = "CS2_189";
            var game = FairFixture(own: seat == 2 ? deck : plain, enemy: seat == 1 ? deck : plain, seed: 41);
            var trace = FairTrace(game);
            if (seat == 1) FairMove(game, trace, t => t is EndTurnTask);
            var foe = game.CurrentPlayer;
            foe.BaseMana = 10;
            var xavius = Add(foe, "EDR_856", Zone.HAND);
            game.SetRandomSeed(seed);
            FairMove(game, trace, t => t.Source == xavius);
            int selected = foe.Choice.Choices.Single(id => game.IdEntityDic[id].Card.Id == "CS2_189");
            string gift = seed == 7 ? "EDR_100t5e" : "EDR_100t7e";
            var friendly = SrbFair(game, foe.PlayerId, 3, trace.Ledger(foe.PlayerId));
            var grant = friendly.ApplyLegal(BotAction.From(ChooseTask.Pick(friendly.FingerprintGame.CurrentPlayer, selected)));
            Require(DarkGifts.GiftsOf(grant.FingerprintGame.IdEntityDic[selected]).Single().Card.Id == gift,
                "The chooser lost its own Dark Gift.");
            FairMove(game, trace, t => t is ChooseTask c && c.Choices.Contains(selected));
            var hidden = foe.DeckZone.Single(c => c.Card.Id == "EDR_487");
            Require(DarkGifts.GiftsOf(hidden).Single().Card.Id == gift, "Wallow did not mirror the private gift.");
            FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var fate = Add(owner, "TIME_432", Zone.HAND);
            FairMove(game, trace, t => t.Source == fate);
            FairMove(game, trace, t => t is ChooseTask);
            var offer = owner.Choice.Choices.Select(id => game.IdEntityDic[id]).Single(c => c.Card.Id == "EDR_487");
            var (root, events) = SrbEncode(game, trace, seat);
            var rows = new List<string> { JsonSerializer.Serialize(root, AutoJson), JsonSerializer.Serialize(events, AutoJson) };
            var template = FairChoiceTemplate(game, seat, trace);
            foreach (int world in new[] { 3, 5 })
            {
                var state = template.Instantiate(world);
                var log = trace.Log(seat).Clone();
                var choice = AutoSearchTasks(state).OfType<ChooseTask>().Single(t => t.Choices.Contains(offer.Id));
                var pending = log.Before(state.FingerprintGame, choice);
                var branch = state.ApplyLegal(BotAction.From(choice));
                var after = branch.FingerprintGame;
                log.After(after, pending);
                var actor = after.CurrentPlayer;
                var played = log.OpponentPlays;
                var sample = EncodeAutoState(after, actor, branch.Facts, played, trace.Temporal(after, actor, branch.Facts, played),
                    log.TurnStep, out var pointers);
                var tasks = AutoSearchTasks(branch);
                rows.Add(JsonSerializer.Serialize(sample, AutoJson));
                rows.Add(JsonSerializer.Serialize(log.Recent(), AutoJson));
                rows.Add(JsonSerializer.Serialize(tasks.Select(t => DescribeAutoAction(t, pointers)).ToArray(), AutoJson));
                var copy = actor.HandZone.Last();
                Require(copy.Card.Id == offer.Card.Id && !DarkGifts.Has(copy), "Opponent's private gift reached the copy.");
                var play = tasks.First(t => t.Source?.Id == copy.Id);
                Require(branch.ApplyLegal(BotAction.From(play)).FingerprintGame.CurrentPlayer.BoardZone.Count == 1,
                    "A hidden gift changed the simulated summon.");
            }
            FairMove(game, trace, t => t is ChooseTask c && c.Choices.Contains(offer.Id));
            var actual = owner.HandZone.Last();
            Require(DarkGifts.GiftsOf(actual).Single().Card.Id == gift, "Live copy lost its grant.");
            FairMove(game, trace, t => t.Source == actual);
            Require(owner.BoardZone.Count == (seed == 7 ? 2 : 1), "Live Wallow play changed.");
            return rows;
        }

        static void PutOnTop(int seat, string source)
        {
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var enemy = owner.Opponent;
            while (enemy.DeckZone.Count > 0) enemy.SetasideZone.Add(enemy.DeckZone.Remove(0));
            foreach (string card in new[] { "CS2_182", "CS2_182", "CS2_200" })
                Entity.FromCard(enemy, Cards.FromId(card), zone: enemy.DeckZone);
            var minion = (Minion)enemy.DeckZone.TopCard;
            minion.Cost = 2;
            minion.AttackDamage = 9;
            var spell = Add(owner, source, Zone.HAND);
            FairMove(game, trace, t => t.Source == spell);
            var state = SrbFair(game.CloneExact(), seat, 3, trace.Ledger(seat));
            var world = state.FingerprintGame;
            var choices = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
            var bound = new HashSet<int>();
            foreach (var choice in choices)
            {
                var offer = (Minion)world.IdEntityDic[choice.Choices.Single()];
                int id = offer[DiscoverRealRules.BoundEntity];
                var branch = state.ApplyLegal(BotAction.From(choice)).FingerprintGame;
                var top = (Minion)branch.CurrentPlayer.Opponent.DeckZone.TopCard;
                Require(bound.Add(id) && top.Id == id && top.Card.Id == offer.Card.Id &&
                    top.Cost == offer.Cost && top.AttackDamage == offer.AttackDamage, "Wrong bound topdeck.");
            }
            Require(bound.Count == (source == "TLC_521" ? 3 : 2) && enemy.DeckZone.TopCard == minion,
                "Physical copies were merged, or the live deck changed.");
        }
    }
}

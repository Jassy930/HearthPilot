using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifySavedOffers()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string source in new[] { "TIME_036", "TIME_039" })
        {
            Require(Branch(seat, source, "EDR_100t5e").SequenceEqual(Branch(seat, source, "EDR_100t7e")),
                "A hidden enchantment changed the preview or the selected copy.");
            Branch(seat, source, "EDR_100t5e", portal: true);
        }

        foreach (int seat in new[] { 1, 2 })
        {
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == 1) FairMove(game, trace, t => t is EndTurnTask);
            var enemy = game.CurrentPlayer;
            enemy.BaseMana = 10;
            Generic.SummonBlock(game, (Minion)Entity.FromCard(enemy, Cards.FromId("CS2_231")), -1, null);
            var slime = Add(enemy, "CAP_805", Zone.HAND);
            FairMove(game, trace, t => t.Source == slime);
            var spell = enemy.HandZone.Last();
            FairMove(game, trace, t => t is EndTurnTask);
            game.CurrentPlayer.BaseMana = 10;
            var informant = Add(game.CurrentPlayer, "TIME_036", Zone.HAND);
            FairMove(game, trace, t => t.Source == informant);
            foreach (int reveal in new[] { 0, 1 })
            {
                spell[GameTag.REVEALED] = reveal;
                var state = FairChoiceTemplate(game, seat, trace).Instantiate(3);
                var choice = AutoSearchTasks(state).OfType<ChooseTask>().Single(c =>
                    game.IdEntityDic[c.Choices.Single()].Card.Id == "CAP_805t");
                var copy = state.ApplyLegal(BotAction.From(choice)).Facts.Own.Hand.Last();
                Require(reveal == 1 ? copy.Held?.Single() == "CS2_231" : copy.Held == null,
                    "Only a publicly confirmed resurrection target should be copied.");
            }
        }

        static List<string> Branch(int seat, string source, string gift, bool portal = false)
        {
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == 1) FairMove(game, trace, t => t is EndTurnTask);
            var enemy = game.CurrentPlayer;
            while (enemy.HandZone.Count != 0) enemy.SetasideZone.Add(enemy.HandZone.Remove(0));
            var left = Add(enemy, "CS2_231", Zone.HAND);
            if (portal) Generic.SummonBlock(game, (Minion)Entity.FromCard(enemy, Cards.FromId("EX1_315")), -1, null);
            var right = (Minion)Add(enemy, portal ? "CS2_182" : "CS2_189", Zone.HAND);
            if (!portal) right.Cost = 0;
            right.AttackDamage = 7;
            Generic.AddEnchantmentBlock(game, Cards.FromId(gift), enemy.Hero, right);
            game[PayloadRules.Tracking] = 2;
            FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var card = Add(owner, source, Zone.HAND);
            var early = FairChoiceTemplate(game, seat, trace).Instantiate(3);
            var unseen = early.ApplyLegal(BotAction.From(AutoSearchTasks(early).First(t => t.Source?.Id == card.Id)));
            Require(!unseen.CanExpand && AutoSearchTasks(unseen).Length == 0, "Invented an unseen hand choice.");

            left[GameTag.REVEALED] = 1;
            FairMove(game, trace, t => t.Source == card);
            var (root, events) = SrbEncode(game, trace, seat);
            var rows = new List<string> { JsonSerializer.Serialize(root, AutoJson), JsonSerializer.Serialize(events, AutoJson) };
            var state = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
            var choices = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
            Require(choices.Length == 2, "Lost hand preview choices.");
            foreach (var choice in choices)
            {
                int id = choice.Choices.Single();
                var offer = game.IdEntityDic[id];
                var live = game.CloneExact();
                Apply(live, ChooseTask.Pick(live.CurrentPlayer, id));
                var log = trace.Log(seat).Clone();
                var pending = log.Before(state.FingerprintGame, choice);
                var branch = state.ApplyLegal(BotAction.From(choice));
                var after = branch.FingerprintGame;
                log.After(after, pending);
                var actor = after.CurrentPlayer;
                var hand = actor.Opponent.HandZone;
                Require(actor.HandZone.Count == live.CurrentPlayer.HandZone.Count, "Lost a copied hand preview.");
                Require(hand.Count == 2 && hand[0].Card.Id == left.Card.Id && (hand[1] is Unknown) == (source == "TIME_039") &&
                    !DarkGifts.Has(hand[1]), "Moved a revealed card or exposed a private hand slot or gift.");
                if (offer.Card.Id == "TIME_036t")
                    Require(hand[1].Card.Id == right.Card.Id && hand[1].Cost == (portal ? 4 : 2) &&
                        hand[1].Cost == live.CurrentPlayer.Opponent.HandZone.Last().Cost, "Tax missed the rightmost card.");
                else
                {
                    var copy = (Minion)actor.HandZone.Last();
                    var actual = (Minion)live.CurrentPlayer.HandZone.Last();
                    Require(copy.Card.Id == offer.Card.Id && copy.Cost == actual.Cost && copy.AttackDamage == actual.AttackDamage &&
                        !DarkGifts.Has(copy) && PayloadRules.CopiedFromOpponent(copy), "Wrong hand copy or lineage.");
                    if (offer.Card.Id == right.Card.Id)
                        Require(actual.AttackDamage == 7 && actual.Cost == (portal ? 4 : 0) &&
                            DarkGifts.GiftsOf(actual).Single().Card.Id == gift, "Live hand copy changed.");
                }
                var played = log.OpponentPlays;
                var sample = EncodeAutoState(after, actor, branch.Facts, played, trace.Temporal(after, actor, branch.Facts, played),
                    log.TurnStep, out var pointers);
                rows.Add(JsonSerializer.Serialize(sample, AutoJson));
                rows.Add(JsonSerializer.Serialize(log.Recent(), AutoJson));
                rows.Add(JsonSerializer.Serialize(AutoSearchTasks(branch).Select(t => DescribeAutoAction(t, pointers)).ToArray(), AutoJson));
            }
            Require(owner.Choice != null && right.Cost == (portal ? 2 : 0), "A branch mutated the pending game.");
            return rows;
        }
    }
}

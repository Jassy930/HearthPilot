using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static FairBotState.FairWorldTemplate FairChoiceTemplate(Game game, int seat, AutoMatchTrace trace) =>
        FairBotState.CreateTemplate(game, seat, DeckStyle.Control, new FairOptions {
            TrackOwnDeck = true, Observations = trace.Ledger(seat), RemoveOpponentSecrets = true,
            MaterializeOwnDeckTriggers = true, ShowOwnCarriedCards = true, ShowPublicCaptures = true
        });

    private static void VerifyHandOffers()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            VerifyInspectedName(seat);
            Require(Branch(seat, true, 2).SequenceEqual(Branch(seat, true, 3)), "Augur copied a private resurrection target.");
            Require(Branch(seat, false, 5).SequenceEqual(Branch(seat, false, 10)), "Augur retained a hidden hand position.");
            foreach (var source in new[] { "JAIL_303", "JAIL_851" })
            {
                Require(Observed(seat, source, true).SequenceEqual(Observed(seat, source, false)),
                    "A public card's matching offer identified a second, hidden copy.");
                Observed(seat, source, true, differentCost: true);
                Repeated(seat, source);
            }
        }

        static List<string> Observed(int seat, string source, bool duplicate, bool differentCost = false)
        {
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            var enemy = owner.Opponent;
            while (enemy.HandZone.Count != 0) enemy.SetasideZone.Add(enemy.HandZone.Remove(0));
            bool augur = source == "JAIL_303";
            Add(enemy, duplicate ? "CS2_231" : "CS2_029", Zone.HAND).Cost = 0;
            int otherCost = differentCost ? 1 : 0;
            Add(enemy, "CS2_182", Zone.HAND).Cost = otherCost;
            Add(enemy, "CS2_200", Zone.HAND).Cost = otherCost;
            if (!augur) Add(enemy, "CS2_004", Zone.HAND).Cost = otherCost;
            var shown = Add(enemy, "CS2_231", Zone.HAND);
            shown.Cost = differentCost ? 2 : 0;
            shown[GameTag.REVEALED] = 1;
            owner.BaseMana = 10;
            var card = Add(owner, source, Zone.HAND);
            var satyr = Add(owner, "EDR_521", Zone.HAND);
            game.SetRandomSeed(augur ? (duplicate ? 5 : 10) : (duplicate ? 217 : 76));
            FairMove(game, trace, t => t.Source == card);
            var first = game.IdEntityDic[owner.Choice.Choices[0]];
            Require(first.Card.Id == shown.Card.Id && (first[DiscoverRealRules.BoundEntity] != shown.Id) == duplicate,
                "Expected two different physical origins for the same offer.");
            var (root, events) = SrbEncode(game, trace, seat);
            var state = FairChoiceTemplate(game, seat, trace).Instantiate(augur ? 11 : 10);
            var hand = state.FingerprintGame.CurrentPlayer.Opponent.HandZone;
            Require(hand.Last().Id == shown.Id && hand.Last().Cost == shown.Cost &&
                hand.Count(c => c is Unknown) == (differentCost ? 0 : 1), "Wrong public or anonymous slot.");
            var picks = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
            Require(picks.Length == hand.Count - 1, "Missing distinct hand offers.");
            state = state.ApplyLegal(BotAction.From(picks.First(t => t.Choices.Contains(first.Id))));
            state = state.ApplyLegal(BotAction.From(AutoSearchTasks(state).First(t => t.Source?.Id == satyr.Id)));
            var stolen = state.FingerprintGame.CurrentPlayer.HandZone.Last();
            Require(differentCost ? stolen.Card.Id == "CS2_231" && stolen.Cost == 0 :
                stolen is Unknown && AutoSearchTasks(state).Length == 0, "Satyr inferred a hidden duplicate.");
            return new List<string> { JsonSerializer.Serialize(root, AutoJson), JsonSerializer.Serialize(events, AutoJson),
                JsonSerializer.Serialize(state.Facts.Opponent.Hand.Select(c => c.CardId).ToArray(), AutoJson) };
        }

        static void Repeated(int seat, string source)
        {
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            var enemy = owner.Opponent;
            while (enemy.HandZone.Count != 0) enemy.SetasideZone.Add(enemy.HandZone.Remove(0));
            int count = source == "JAIL_303" ? 3 : 4;
            for (int i = 0; i < count; i++) Add(enemy, "CS2_231", Zone.HAND).Cost = i % 2;
            enemy.HandZone[1][GameTag.REVEALED] = 1;
            owner.BaseMana = 10;
            var card = Add(owner, source, Zone.HAND);
            FairMove(game, trace, t => t.Source == card);
            var state = SrbFair(game.CloneExact(), seat, 3, trace.Ledger(seat));
            var world = state.FingerprintGame;
            var slots = new HashSet<int>();
            foreach (var pick in AutoSearchTasks(state).OfType<ChooseTask>())
            {
                var offer = world.IdEntityDic[pick.Choices.Single()];
                var bound = world.IdEntityDic[offer[DiscoverRealRules.BoundEntity]];
                Require(slots.Add(bound.Id) && bound.Cost == offer.Cost && bound.Zone == world.CurrentPlayer.Opponent.HandZone &&
                    state.ApplyLegal(BotAction.From(pick)).FingerprintGame.CurrentPlayer.Choice == null,
                    "Repeated hand offers shared a binding or changed cost.");
            }
            Require(slots.Count == count && world.CurrentPlayer.Opponent.HandZone[1].Id == enemy.HandZone[1].Id,
                "Lost a duplicate offer or moved a public card.");
        }

        static List<string> Branch(int seat, bool capture, int seed)
        {
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == (capture ? 1 : 2)) FairMove(game, trace, t => t is EndTurnTask);
            var foe = Seat(game, 3 - seat);
            while (foe.HandZone.Count != 0) foe.SetasideZone.Add(foe.HandZone.Remove(0));
            if (capture)
            {
                var other = foe.Opponent;
                while (other.HandZone.Count != 0) other.SetasideZone.Add(other.HandZone.Remove(0));
                foe.BaseMana = 10;
                foe.TemporaryMana = 1;
                Generic.SummonBlock(game, (Minion)Entity.FromCard(foe, Cards.FromId("CS2_231")), -1, null);
                foreach (string card in new[] { "CS2_182", "CS2_200" })
                {
                    Generic.SummonBlock(game, (Minion)Entity.FromCard(other, Cards.FromId(card)), -1, null);
                    game.DeathProcessingAndAuraUpdate();
                    var slime = Add(foe, "CAP_805", Zone.HAND);
                    FairMove(game, trace, t => t.Source == slime);
                }
                game.SetRandomSeed(seed);
                var satyr = Add(foe, "EDR_521", Zone.HAND);
                FairMove(game, trace, t => t.Source == satyr);
                Require(foe.HandZone.Last().AppliedEnchantments.Single().CapturedCard.Id ==
                    (seed == 2 ? "CS2_182" : "CS2_200"), "Expected distinct private copies.");
                FairMove(game, trace, t => t is EndTurnTask);
            }
            else
            {
                // 两个实局种子在换位前后给出相同的三个展示项，第四张不展示。
                foreach (string card in new[] { "CS2_231", "CS2_182", "CS2_200", "CS2_029" })
                    Add(foe, card, Zone.HAND).Cost = 0;
                if (seed == 10) foe.HandZone.Swap(foe.HandZone[0], foe.HandZone[3]);
                game.SetRandomSeed(seed);
            }
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var augur = Add(owner, "JAIL_303", Zone.HAND);
            var copy = Add(owner, "EDR_521", Zone.HAND);
            FairMove(game, trace, t => t.Source == augur);
            var (root, events) = SrbEncode(game, trace, seat);
            var rows = new List<string> { JsonSerializer.Serialize(root, AutoJson), JsonSerializer.Serialize(events, AutoJson) };
            var template = FairChoiceTemplate(game, seat, trace);
            foreach (int world in new[] { 3, 5 })
            {
                var state = template.Instantiate(world);
                var log = trace.Log(seat).Clone();
                var picks = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
                Require(picks.Length == 3, "Missing Augur choices.");
                Take(picks[0]);
                Take(AutoSearchTasks(state).First(t => t.Source?.Id == copy.Id));
                var after = state.FingerprintGame;
                var actor = after.CurrentPlayer;
                var played = log.OpponentPlays;
                var sample = EncodeAutoState(after, actor, state.Facts, played, trace.Temporal(after, actor, state.Facts, played),
                    log.TurnStep, out var pointers);
                var tasks = AutoSearchTasks(state);
                rows.Add(JsonSerializer.Serialize(sample, AutoJson));
                rows.Add(JsonSerializer.Serialize(log.Recent(), AutoJson));
                rows.Add(JsonSerializer.Serialize(tasks.Select(t => DescribeAutoAction(t, pointers)).ToArray(), AutoJson));
                var stolen = actor.HandZone.Last();
                if (capture)
                {
                    Require(stolen.Card.Id == "CAP_805t" && stolen.Cost == 3, "Lost displayed resurrection spell.");
                    Take(tasks.First(t => t.Source?.Id == stolen.Id));
                    Require(state.FingerprintGame.CurrentPlayer.BoardZone.Count == 2, "Private capture was summoned.");
                }
                else Require(world == 3 ? stolen is Unknown && tasks.Length == 0 :
                    stolen.Card.Id == "CS2_231" && tasks.Length > 0, "Wrong simulated slot or legal actions.");

                void Take(PlayerTask task)
                {
                    var pending = log.Before(state.FingerprintGame, task);
                    state = state.ApplyLegal(BotAction.From(task));
                    log.After(state.FingerprintGame, pending);
                }
            }
            Require(owner.Choice?.Choices.Count == 3 && trace.Log(seat).Recent().SequenceEqual(events),
                "A simulated Augur choice mutated the live decision.");
            if (capture && seed == 2)
            {
                foe.HandZone[0][GameTag.REVEALED] = 1;
                foreach (var saved in new[] { game.CloneExact(), Game.LoadSnapshot(game.SaveSnapshot()) })
                {
                    var view = SrbFair(saved, seat, 3, trace.Ledger(seat));
                    var hand = view.Facts.Opponent.Hand;
                    Require(hand[0].Held?.Single() == "CS2_231" && hand[2].Held == null &&
                        AutoSearchTasks(view).OfType<ChooseTask>().Count() == 3,
                        "Cold projection lost a revealed capture or exposed a private one.");
                }
            }
            return rows;
        }
    }

    private static void VerifyInspectedName(int seat)
    {
        var (game, trace, variant) = WatfinPrefix(3 - seat, "CS2_231");
        var enemy = game.CurrentPlayer;
        while (enemy.HandZone.Count > 1) enemy.SetasideZone.Add(enemy.HandZone.Remove(0));
        int plain = Add(enemy, "CORE_EX1_082", Zone.HAND).Id;
        FairMove(game, trace, t => t is EndTurnTask);
        var owner = game.CurrentPlayer;
        owner.BaseMana = 10;
        var inspector = Add(owner, "JAIL_851", Zone.HAND);
        FairMove(game, trace, t => t.Source == inspector);
        var state = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
        var tasks = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
        Require(tasks.Length == 2, "Inspector lost the original or the renamed offer.");
        foreach (var task in tasks)
        {
            int pick = task.Choices.Single();
            string name = game.IdEntityDic[pick].Card.Name;
            var projected = state.ApplyLegal(BotAction.From(task)).FingerprintGame.CurrentPlayer;
            var watch = projected.AppliedEnchantments.Single(e => e.Card.Id == "JAIL_851e");
            Require(Cards.FromAssetId(watch[DiscoverRealRules.WatchedDefinition]).Name == name,
                "The projected investigation watched a different name.");
            foreach (int played in new[] { plain, variant })
            {
                var actual = game.CloneExact();
                Apply(actual, ChooseTask.Pick(actual.CurrentPlayer, pick));
                actual = Game.LoadSnapshot(actual.SaveSnapshot());
                var player = actual.CurrentPlayer;
                int before = player.HandZone.Count(c => c.Card.Id == "GAME_005");
                Apply(actual, EndTurnTask.Any(player));
                Apply(actual, actual.CurrentPlayer.Options().First(t => t.Source?.Id == played));
                Require(player.HandZone.Count(c => c.Card.Id == "GAME_005") == before +
                    (game.IdEntityDic[played].Card.Name == name ? 3 : 0), "The investigation must pay by displayed name.");
            }
        }
    }
}

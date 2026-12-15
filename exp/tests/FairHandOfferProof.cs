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
            Require(Branch(seat, true, 2).SequenceEqual(Branch(seat, true, 3)), "Augur copied a private resurrection target.");
            Require(Branch(seat, false, 5).SequenceEqual(Branch(seat, false, 10)), "Augur retained a hidden hand position.");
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
}

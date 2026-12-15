using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void GumbelBranchVerify()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            var baseline = Search(seat);
            Require(baseline.SequenceEqual(Search(seat, discount: true)), "Hidden cost changed a Gumbel input.");
            Require(baseline.SequenceEqual(Search(seat, swap: true)), "Hidden slot changed a Gumbel input.");
            Require(!baseline.SequenceEqual(Search(seat, armor: true)), "Public armor change went undetected.");
            Console.WriteLine($"PASS Gumbel seat {seat}: {baseline.Count} input and search records");
        }
        static List<string> Search(int seat, bool discount = false, bool swap = false, bool armor = false)
        {
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == 1) FairMove(game, trace, t => t is EndTurnTask);
            var foe = game.CurrentPlayer;
            foe.BaseMana = 10;
            Generic.SummonBlock(game, (Minion)Entity.FromCard(foe, Cards.FromId("CS2_182")), -1, null);
            game.DeathProcessingAndAuraUpdate();
            var source = Add(foe, "CAP_805", Zone.HAND);
            FairMove(game, trace, t => t.Source == source);
            var spell = foe.HandZone.Single(c => c.Card.Id == "CAP_805t");
            FairMove(game, trace, t => t is EndTurnTask);
            if (discount) CostRules.AddModifier((Playable)spell, EffectOperator.SUB, 2);
            if (swap) foe.HandZone.Swap(spell, foe.HandZone[0]);
            Require(spell[GameTag.REVEALED] == 0 && spell.Cost == (discount ? 1 : 3) &&
                (foe.HandZone[0] == spell) == swap, "Expected hidden cost and slot.");
            var own = game.CurrentPlayer;
            own.BaseMana = 5;
            if (armor) own.Hero.Armor++;
            Add(own, "CS2_231", Zone.HAND);
            Add(own, "EDR_519", Zone.HAND);
            trace.BeforeDecision(game);
            var rows = new List<string>();
            var evaluator = new BeamVerifyEvaluator
            {
                Prior = (state, events, action) =>
                {
                    Capture(state, events);
                    rows.Add(JsonSerializer.Serialize(action, AutoJson));
                    return action.SourceCardId == "EDR_519" ? 9 : action.SourceCardId == "CS2_231" ? 8 : 0;
                },
                Value = (state, events) => { Capture(state, events); return 0; }
            };
            var options = AutoSearch(new() { ["search_mode"] = "gumbel", ["rollout_k"] = "16",
                ["gumbel_m"] = "4", ["q_agg"] = "world2max", ["rollout_temp"] = "0" });
            var policy = new AutoStoneSeatPolicy(evaluator, 37, seat, null, 0, 0, options, trace, 0, 1);
            GumbelSearchSnapshot search = null;
            policy.ObserveGumbel = snapshot => search = snapshot;
            var prefix = trace.Log(seat).All();
            var legal = Legal(game, trace.Steps.Count);
            var task = policy.Choose(game, legal, recordPolicy: true);
            Require(trace.Log(seat).All().SequenceEqual(prefix) && search?.Visits.Sum() == 16 &&
                evaluator.ValueBatches.Count > 0 && search.AllRollouts.Select(x => x.Lane.WorldIndex).Distinct().Count() == 2,
                "Gumbel must explore both worlds without changing the decision prefix.");
            foreach (var root in new[] { search.Root, search.SecondRoot })
                Require(root.Facts.Opponent.Hand.All(c => c.CardId != "CAP_805t"), "Unrevealed hand card in search root.");
            foreach (var (lane, _) in search.AllRollouts)
            {
                var events = lane.Log.All();
                Require(events.Take(prefix.Length).SequenceEqual(prefix) && events.Length == prefix.Length + lane.Path.Count,
                    "A sibling changed this branch's history.");
                var (counts, recent) = lane.Log.PublicContext();
                var codes = events.Select(e => (e.Turn << 5) | (e.IsOwn ? 16 : 0) | e.EventType).ToArray();
                Require(recent.SequenceEqual(codes) && counts.Sum() == codes.Length, "Wrong public branch history.");
            }
            trace.BeforeTask(game, legal, task, true);
            rows.Add(JsonSerializer.Serialize(trace.Steps[^1], AutoJson));
            return rows;

            void Capture(AutoState state, AutoEvent[] events)
            {
                rows.Add(JsonSerializer.Serialize(state, AutoJson));
                rows.Add(JsonSerializer.Serialize(events, AutoJson));
            }
        }
    }
}

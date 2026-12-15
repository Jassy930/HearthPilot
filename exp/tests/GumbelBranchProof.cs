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
            var donors = Assemble(seat, false);
            Require(donors.SequenceEqual(Assemble(seat, true)), "Hidden assembly body changed a Gumbel input or result.");
            Console.WriteLine($"PASS Gumbel Assemble seat {seat}: {donors.Count} input and search records");
            var played = Watfin(seat, false);
            Require(played.All(row => !row.Contains(WatfinAnswer)) && played.SequenceEqual(Watfin(seat, true)),
                "Watfin's internal answer changed a Gumbel input or result after play.");
            Console.WriteLine($"PASS Gumbel Watfin seat {seat}: {played.Count} input and search records");
        }
        static List<string> Watfin(int seat, bool redact)
        {
            var game = FairFixture();
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var source = Add(owner, "JAIL_EVENT_100", Zone.HAND);
            var trace = FairTrace(game);
            game.SetRandomSeed(1);
            FairMove(game, trace, t => t.Source == source);
            var chosen = owner.Choice.Choices.Select(i => game.IdEntityDic[i]).Single(c => c.Card.Id == WatfinAnswer);
            var visible = DiscoverRealRules.VisibleBase(chosen.Card).Id;
            FairMove(game, trace, t => t is ChooseTask choice && choice.Choices.Contains(chosen.Id));
            // 在出牌前去掉内部定义，使出牌历史本身也不同。
            if (redact) DiscoverRealRules.RedactSuspiciousOffers(game);
            FairMove(game, trace, t => t.Source == chosen);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            Require(chosen.Zone == owner.BoardZone && chosen.Card.Id == (redact ? visible : WatfinAnswer),
                "Expected the played Watfin result on the board.");
            game.CurrentPlayer.BaseMana = 10;
            trace.BeforeDecision(game);
            Require(SrbEncode(game, trace, seat).State.Tokens.Any(t =>
                t.Zone == (seat == 1 ? 4 : 5) && t.CardId == visible), "Missing visible Watfin card.");
            return Evaluate(game, trace, seat);
        }
        static List<string> Assemble(int seat, bool change)
        {
            var game = FairFixture(CardClass.DRUID, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var player = game.CurrentPlayer;
            player.BaseMana = 10;
            var source = Add(player, "BE_851", Zone.HAND);
            FairMove(game, trace, t => t.Source == source);
            var body = game.IdEntityDic[game.Resolution.SuspendedEffect.Restore(game).Number];
            Require(player.Choice.Choices.Count == 2 && body.Zone == player.SetasideZone, "Expected two donors for an unseen body.");
            if (change) body.Card = game.IdEntityDic[player.Choice.Choices[0]].Card;
            return Evaluate(game, trace, seat);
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
            return Evaluate(game, trace, seat);
        }
        static List<string> Evaluate(Game game, AutoMatchTrace trace, int seat)
        {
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
                var codes = events.Where(e => e.EventType is 1 or 2 or 3 or 4 or 6 or 7 or 9 or 13)
                    .Select(e => (Math.Clamp(e.Turn, 0, 63) << 5) | (e.IsOwn ? 16 : 0) | e.EventType).ToArray();
                Require(recent.SequenceEqual(codes.TakeLast(256)) && counts.Length == 32
                    && counts.Select((n, i) => n == codes.Count(code => (code & 31) == i)).All(ok => ok),
                    "Wrong public branch history.");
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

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
        DepthLimit();
        RejectedSearches();
        foreach (int seat in new[] { 1, 2 })
        {
            OffTurnChoice(seat);
            OffTurnRewind(seat);
            RewindTurnStart(seat);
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
        static void DepthLimit()
        {
            var game = FairFixture(CardClass.DRUID, seed: 41);
            var player = game.CurrentPlayer;
            // 每次拼装包含打出和两轮选择。第 16 步后仍在本回合，且有待处理的选择。
            for (int i = 0; i < 6; i++)
                Add(player, "BE_851", Zone.HAND).Cost = 0;
            var trace = FairTrace(game);
            var evaluator = new BeamVerifyEvaluator
            {
                Prior = (_, _, a) => a.SourceCardId == "BE_851" ? 9 : 0,
                Value = (_, _) => 0.625f
            };
            var options = AutoSearch(new() { ["search_mode"] = "gumbel", ["rollout_k"] = "16",
                ["rollout_temp"] = "0", ["q_agg"] = "world2max" });
            var policy = new AutoStoneSeatPolicy(evaluator, 37, 1, null, 0, 0, options, trace, 0, 1);
            GumbelSearchSnapshot snapshot = null;
            policy.ObserveGumbel = run => snapshot = run;
            var tasks = LegalTasks(game);
            int play = Array.FindIndex(tasks, t => t.Source?.Card.Id == "BE_851");
            Require(play >= 0, "Expected a playable Assemble card.");
            int attempts = 0;
            Require(!UnusualVisits([0, 0], [0, 0]) && !UnusualVisits([1, 15], [0, 0]) &&
                !UnusualVisits([32, 32], [0, 0]) && !UnusualVisits([1, 0], [12, 0]) &&
                UnusualVisits([1, 0], [0, 12]) && UnusualVisits([64, 1], [12, 0]),
                "Separate zero visits, budgeted searches, high visited Q and unusual search totals.");
            var error = ProbeReplayRoot(game, trace, tasks, 37, 0, ref attempts);
            Require(error == null && attempts == 2 * tasks.Length, error ?? "Incomplete two-world root probe.");
            var result = policy.ChooseGumbelSearch(game, tasks, 0, new float[tasks.Length], false, true, requiredRoot: play);
            Require(result.Visits[play] == 16 && snapshot.AllRollouts.Count == 16 && evaluator.ValueBatches.Count > 0 &&
                snapshot.AllRollouts.All(r => r.Lane.Path.Count == 16 && r.Lane.State.HasPendingChoice &&
                    r.Lane.State.CurrentPlayerId == 1 && r.Lane.RecordedScore == 0.625),
                "A depth-limited branch must record its own value without forcing a turn end.");
            Require(trace.GumbelFailures(1, 0) == null, "Depth limit counted as simulation rejection.");
            // 把旧动作交给已移走该牌的副本，两世界都应拒绝，不能改写有效的搜索结果。
            var missing = game.CloneExact();
            var owner = missing.CurrentPlayer;
            owner.SetasideZone.Add(owner.HandZone.Remove(missing.IdEntityDic[tasks[play].Source.Id]));
            var fork = trace.ForkReplay();
            var probe = new AutoStoneSeatPolicy(evaluator, 37, 1, null, 0, 0, options, fork, 0, 1);
            var rejected = probe.ChooseGumbelSearch(missing, tasks, 0, new float[tasks.Length], false, true, requiredRoot: play);
            string report = fork.GumbelFailures(2, 7);
            Require(rejected.Visits.Sum() == 0 && report != null &&
                report.StartsWith("GUMBEL_REJECT seed=37 primary=2 group=7 worlds=0 actions=16 first actor=1 ") &&
                report.EndsWith($" recorded=0 root={play} depth=0") && trace.GumbelFailures(1, 0) == null,
                "A rejected path lost its root, seed or seat, or affected its parent.");
            fork.RejectGumbel(1, missing.Turn);
            Require(fork.GumbelFailures(2, 7) == report.Replace("worlds=0", "worlds=1"),
                "World rejections must retain the first action failure.");
            Console.WriteLine("PASS Gumbel depth limit: all 16 live paths evaluated at the pending choice");
        }
        static void RejectedSearches()
        {
            var game = FairFixture();
            var owner = game.CurrentPlayer;
            owner.BaseMana = 4;
            var spell = Add(owner, "CS2_029", Zone.HAND);
            var legal = LegalTasks(game);
            var own = legal.Single(t => t.Source == spell && t.ActionTarget == owner.Hero);
            var enemy = legal.Single(t => t.Source == spell && t.ActionTarget == owner.Opponent.Hero);
            var pass = legal.Single(t => t is EndTurnTask);
            // 保留旧动作但撤掉法力。先让两个目标都失败，再让同一游标上的结束回合成功。
            owner.BaseMana = 0;
            var trace = FairTrace(game);
            var evaluator = new BeamVerifyEvaluator { Prior = (_, _, a) => a.TargetIsEnemyHero ? 9 : 0 };
            var options = AutoSearch(new() { ["search_mode"] = "gumbel", ["rollout_k"] = "64",
                ["q_agg"] = "world2max", ["plan_reuse"] = "0" });
            var policy = new AutoStoneSeatPolicy(evaluator, 37, 1, null, 0, 0, options, trace, 0, 1);
            GumbelSearchSnapshot run = null;
            policy.ObserveGumbel = search => run = search;
            var picked = policy.Choose(game, [enemy, own], recordPolicy: false);
            Require(picked == enemy && policy.GumbelFallback && run.Chosen == -1 && run.Visits.Sum() == 0 && run.AllRollouts.Count == 0,
                "A fully rejected duel search must fall back to the root policy.");
            picked = policy.Choose(game, [enemy, pass], recordPolicy: false);
            Require(picked == pass && !policy.GumbelFallback && run.Chosen == 1 && run.Visits.SequenceEqual(new[] { 0, 32 }),
                "A partially rejected search discarded its scored action.");
            using var output = new StringWriter();
            trace.WriteGumbelFailures(output, 2, 0);
            var lines = output.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            string first = $"actor=1 turn={game.Turn} cursor=0 recorded=0 root=0 depth=0";
            string prefix = "GUMBEL_ROOT_REJECT seed=37 primary=2 group=0 " + first;
            Require(lines.SequenceEqual(new[] {
                $"GUMBEL_REJECT seed=37 primary=2 group=0 worlds=0 actions=96 first {first}",
                prefix + " worlds=0 actions=64 decision=1 budget=64 attempts=64 visits=0 fallback=1 timed=0",
                prefix + " worlds=0 actions=32 decision=2 budget=64 attempts=64 visits=32 fallback=0 timed=0"
            }) && trace.Steps.Count == 0 && trace.ForkReplay().GumbelFailures(2, 0) == null,
                "Rejections must stay separate by decision without changing duel records or replay siblings.");

            // 采集交换动作顺序，验证回退选择根策略的最高分，并保留原来的零访问标签。
            var rollout = trace.ForkReplay();
            var sampler = new AutoStoneSeatPolicy(evaluator, 37, 1, null, 0, 0,
                options with { RolloutK = 2, LethalK = 2 }, rollout, 0, 1);
            List<PlayerTask> stale = [own, enemy];
            var fallback = sampler.Choose(game, stale, recordPolicy: true);
            rollout.BeforeTask(game, stale, fallback, true);
            var step = rollout.Steps.Single();
            Require(fallback == enemy && step.ChosenIdx == 1 && step.SearchVisits is [0, 0] &&
                step.SearchQ is [0, 0] && step.RootValueLogit == 0, "Fallback fabricated a search label.");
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

using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void OffTurnChoice(int seat)
    {
        string[] cards = [.. Enumerable.Repeat("CS2_182", 28), "CS2_231", "CS2_200"];
        var game = FairFixture(own: cards);
        var trace = FairTrace(game);
        if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
        var active = game.CurrentPlayer;
        var responder = game.CurrentOpponent;
        Add(responder, "TSC_030", Zone.PLAY);
        Add(active, "BE_784", Zone.PLAY);
        game.DeathProcessingAndAuraUpdate();
        FairMove(game, trace, t => t is ActivateOldGodTask);
        bool Gaze(PlayerTask t) => t is ChooseTask pick && game.IdEntityDic[pick.Choices.Single()].Card.Id == "BE_784t1";
        var abilities = Legal(game, trace.Steps.Count).ToArray();
        int gaze = Array.FindIndex(abilities, Gaze);
        Require(gaze >= 0, "Expected the forced attack ability.");
        Search(abilities, gaze);
        FairMove(game, trace, Gaze);

        int other = responder.PlayerId;
        var answers = Legal(game, trace.Steps.Count).ToArray();
        Require(game.CurrentPlayer == active && game.Resolution.HasSuspendedEffect && answers.Length == 3 &&
            answers.All(t => t is ChooseTask && t.Controller == responder), "Only the off-turn dredge owner may answer.");
        var offered = responder.Choice.Choices.Select(id => game.IdEntityDic[id].Card.Id).ToArray();
        Require(offered.Distinct().Count() == 3 &&
            SrbEncode(game, trace, other).State.Tokens.Where(t => t.Zone == 8).Select(t => t.CardId).SequenceEqual(offered) &&
            !SrbEncode(game, trace, seat).State.Tokens.Any(t => t.Zone == 8),
            "Only the responder should see the three bottom cards.");
        var saved = game.SaveSnapshot();
        foreach (var answer in answers)
        {
            var tracker = new AutoAutopsyTracker(37, seat, "active", "other", trace, null, 1, 1, decisionViews: true);
            tracker.ObserveDecision(game, answers.ToList(), answer, null);
            var row = tracker.OnGameFinished(0, game.Turn).Single();
            var view = row.DecisionViews.Single();
            Require(row.ActorSeat == seat && row.Actions.Single() == $"Seat {other}: CHOOSE" &&
                view.ActorSeat == other && view.OppHandCount == responder.HandZone.Count &&
                view.OwnHandCardIds.SequenceEqual(active.HandZone.Select(AutoCardId)),
                "An off-turn private choice was attributed to the active player or exposed its answer.");
        }
        var prefix = trace.Log(seat).All();
        var waiting = GumbelTemplate(game, seat, trace).Instantiate(37);
        var waitGame = waiting.FingerprintGame;
        Require(waitGame.CurrentOpponent.Choice.Choices.All(id => string.IsNullOrEmpty(ReadEntity(waitGame, id)?.Card.Id)),
            "A private dredge identity survived projection for the active player.");
        var pick = BotAction.From(answers[0]);
        var end = BotAction.From(EndTurnTask.Any(active));
        Require(!waiting.CanExpand && !waiting.HasPendingChoice && waiting.Actions.Length == 0 &&
            waiting.OrderedActions.Length == 0 && AutoSearchTasks(waiting).Length == 0 && V7SearchTasks(waiting).Length == 0 &&
            waiting.ForReplyEndTurn() == waiting && TryFindLegalReplayTask(waiting, end) == null,
            "The current player must wait without inventing a pass.");
        Reject(waiting, pick);
        Reject(waiting, end);

        var expected = answers.Select(BotAction.From).ToHashSet();
        foreach (var original in new[] { game.CloneExact(), Game.LoadSnapshot(saved) })
        {
            var responding = GumbelTemplate(original, other, trace).Instantiate(37);
            var view = responding.FingerprintGame;
            var tasks = AutoSearchTasks(responding);
            Require(responding.CanExpand && responding.HasPendingChoice && responding.CurrentPlayerId == seat &&
                tasks.Length == 3 && tasks.All(t => t is ChooseTask && t.Controller == view.CurrentOpponent) &&
                expected.SetEquals(tasks.Select(BotAction.From)) && expected.SetEquals(responding.Actions) &&
                expected.SetEquals(responding.OrderedActions) && expected.SetEquals(V7SearchTasks(responding).Select(BotAction.From)) &&
                TryFindLegalReplayTask(responding, end) == null, "Wrong seat or extra off-turn moves in fair search.");
            Reject(responding, end);
            Reject(responding, BotAction.From(ChooseTask.Pick(responder, active.Hero.Id)));
            foreach (ChooseTask task in tasks)
            {
                int id = task.Choices.Single();
                var offer = view.IdEntityDic[id];
                var next = responding.ApplyLegal(BotAction.From(task));
                var world = next.FingerprintGame;
                Require(offer.Card.Id == game.IdEntityDic[id].Card.Id && world.CurrentOpponent.DeckZone.TopCard.Id ==
                    offer[DiscoverRealRules.BoundEntity] && !world.Resolution.HasSuspendedEffect &&
                    next.CurrentPlayerId == seat && !next.HasPendingChoice && !next.CanExpand &&
                    responding.HasPendingChoice, "Off-turn answer failed to bind, mutated a sibling or stole the turn.");
            }
            // 仅改变响应方的私选集合。两种键都应只在响应方变化。
            var text = V7EotKey(responding);
            var fast = FastV7EotKey(responding);
            original.CurrentOpponent.Choice.Choices.RemoveAt(0);
            var fewer = GumbelTemplate(original, other, trace).Instantiate(37);
            var hidden = GumbelTemplate(original, seat, trace).Instantiate(37);
            Require(V7EotKey(fewer) != text && !FastV7EotKey(fewer).Equals(fast) &&
                V7EotKey(hidden) == V7EotKey(waiting) && FastV7EotKey(hidden).Equals(FastV7EotKey(waiting)),
                "Off-turn endpoint keys ignored own picks or exposed the other seat's choices.");
        }
        int attempts = 0;
        string failure = ProbeReplayRoot(game, trace, answers, 37, trace.Steps.Count, ref attempts);
        Require(failure == null && attempts == 6, failure ?? "Incomplete off-turn two-world probe.");
        Search(answers, -1);
        Require(saved.SequenceEqual(game.SaveSnapshot()) && trace.Log(seat).All().SequenceEqual(prefix),
            "Search changed the live game or leaked a branch into the event prefix.");
        var publicViews = new HashSet<(string Input, string Text, AutoEndpointKey Fast)>();
        foreach (ChooseTask answer in answers)
        {
            var live = Game.LoadSnapshot(saved);
            var fork = trace.ForkReplay();
            FairMove(live, fork, BotAction.From(answer).Matches);
            var resumed = GumbelTemplate(live, seat, fork).Instantiate(37);
            var selected = game.IdEntityDic[answer.Choices.Single()].Card.Id;
            Require(live.CurrentPlayer.PlayerId == seat && !live.Resolution.HasSuspendedEffect &&
                live.CurrentOpponent.DeckZone.TopCard.Card.Id == selected && AutoSearchTasks(resumed).Any(t => t is EndTurnTask) &&
                fork.Log(seat).All()[^1] is { EventType: 5, IsOwn: false, SourceCardId: "", TargetCardId: "", TargetSide: 0 } &&
                fork.Log(other).All()[^1] is { EventType: 5, IsOwn: true, SourceCardId: "TSC_030" } own && own.TargetCardId == selected,
                "Answer leaked to the other seat or failed to resume the original turn.");
            var (state, history) = SrbEncode(live, fork, seat);
            publicViews.Add((JsonSerializer.Serialize(new { state, history }, AutoJson), V7EotKey(resumed), FastV7EotKey(resumed)));
        }
        Require(publicViews.Count == 1, "The waiting seat inferred the chosen bottom card after play resumed.");
        Console.WriteLine($"PASS Gumbel off-turn seat {seat}: forced attack, three private picks, both worlds");

        static void Reject(FairBotState state, BotAction illegal)
        {
            try { state.ApplyLegal(illegal); }
            catch (InvalidOperationException) { return; }
            throw new InvalidOperationException("Accepted a foreign answer, an unoffered entity or a pass over a pending choice.");
        }

        void Search(PlayerTask[] legal, int required)
        {
            int actor = legal[0].Controller.PlayerId;
            var options = AutoSearch(new() { ["search_mode"] = "gumbel", ["rollout_k"] = "16",
                ["rollout_temp"] = "0", ["q_agg"] = "world2max" });
            var policy = new AutoStoneSeatPolicy(new BeamVerifyEvaluator(), 37, actor, null, 0, 0, options, trace, 0, 1);
            GumbelSearchSnapshot run = null;
            policy.ObserveGumbel = snapshot => run = snapshot;
            var result = policy.ChooseGumbelSearch(game, legal, 0, new float[legal.Length], false, true, requiredRoot: required);
            Require(result.Visits.Sum() == 16 && (required >= 0 || result.Visits.All(n => n > 0)) &&
                run.AllRollouts.Count == 16 && trace.GumbelFailures(1, 0) == null &&
                run.AllRollouts.Select(r => r.Lane.WorldIndex).Distinct().Count() == 2 &&
                run.AllRollouts.All(r => r.Lane.Path.Count == 1 && !r.Lane.State.CanExpand &&
                    r.Lane.State.CurrentPlayerId == seat && r.Lane.State.FingerprintGame.Resolution.HasSuspendedEffect == (actor == seat)),
                $"Gumbel seat {actor} did not stop at the decision handoff.");
        }
    }
}

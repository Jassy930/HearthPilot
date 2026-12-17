using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void OffTurnRewind(int seat)
    {
        var game = FairFixture(CardClass.MAGE, seed: 41);
        var trace = FairTrace(game);
        if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
        var caster = game.CurrentPlayer;
        int turn = game.Turn;
        int hand = caster.Opponent.HandZone.Count, deck = caster.Opponent.DeckZone.Count;
        caster.BaseMana = 1;
        var sands = Add(caster, "TIME_EVENT_999", Zone.HAND);
        FairMove(game, trace, t => t.Source == sands);
        Require(game.Resolution.HasSuspendedEffect && game.Rewind != null, "Sands must suspend for Discover.");
        // 原局 9900020 中起源之石自动施放 JAIL_500。直接提交同一结束回合请求，不依赖发现池的随机顺序。
        AutoPlayRules.RequestTurnEnd(caster);
        FairMove(game, trace, t => t is ChooseTask);
        var legal = Legal(game, trace.Steps.Count);
        int other = 3 - seat;
        Require(game.CurrentPlayer.PlayerId == other && game.Turn == turn + 1 &&
            caster.Choice?.ChoiceAction == ChoiceAction.REWIND && legal.Count == 2 &&
            legal.All(t => t is ChooseTask && t.Controller == caster), "Turn changed without handing Rewind to its caster.");
        Require(SrbEncode(game, trace, seat).State.Tokens.Where(t => t.Zone == 8).Select(t => t.CardId)
            .SequenceEqual(["TIME_000tb", "TIME_000ta"]) && !SrbEncode(game, trace, other).State.Tokens.Any(t => t.Zone == 8),
            "Rewind choices must only reach the responder's model input.");
        var saved = game.SaveSnapshot();
        var offered = legal.Select(BotAction.From).ToArray();
        var pass = BotAction.From(EndTurnTask.Any(game.CurrentPlayer));
        int attempts = 0;
        string error = ProbeReplayRoot(game, trace, legal.ToArray(), 37, trace.Steps.Count, ref attempts);
        Require(error == null && attempts == 4, error ?? "Both actions must apply in both Rewind worlds.");

        foreach (var source in new[] { game.CloneExact(), Game.LoadSnapshot(saved) })
        {
            var waiting = GumbelTemplate(source, other, trace).Instantiate(37);
            var root = GumbelTemplate(source, seat, trace).Instantiate(37);
            Require(!waiting.OwnsDecision && !waiting.CanExpand && !waiting.HasPendingChoice &&
                !waiting.ForkForSearch(null).CanExpand && waiting.Actions.Length == 0 &&
                !waiting.FingerprintGame.IdEntityDic.Values.Any(c => c.Card.Id is "TIME_000tb" or "TIME_000ta") &&
                AutoSearchTasks(waiting).Length == 0 && waiting.ForReplyEndTurn() == waiting &&
                TryFindLegalReplayTask(waiting, pass) == null, "Active player could bypass the opposing Rewind.");
            Reject(waiting, pass);
            Reject(waiting, offered[0]);
            Reject(root, pass);
            var tasks = AutoSearchTasks(root);
            var world = root.FingerprintGame;
            Require(root.CanExpand && root.HasPendingChoice && world.Rewind == null && world.RewindDisabled &&
                world.CurrentPlayer.PlayerId == other && tasks.All(t => t.Controller == world.CurrentOpponent) &&
                root.Actions.SequenceEqual(offered) && tasks.Select(BotAction.From).SequenceEqual(offered) &&
                V7SearchTasks(root).Select(BotAction.From).SequenceEqual(offered) &&
                tasks.Cast<ChooseTask>().Select(t => world.IdEntityDic[t.Choices.Single()].Card.Id)
                    .SequenceEqual(["TIME_000tb", "TIME_000ta"]) && TryFindLegalReplayTask(root, pass) == null,
                "Only the caster may see and answer the two projected Rewind choices.");
            var retry = root.ForkForSearch(null).ApplyLegal(offered[0]);
            var keep = root.ApplyConsumable(offered[1]);
            Require(retry.CurrentPlayerId == seat && retry.FingerprintGame.Turn == turn && retry.HasPendingChoice &&
                retry.FingerprintGame.IdEntityDic[sands.Id].Card.Id == "TIME_EVENT_999t" &&
                AutoSearchTasks(retry).Length == 3 && retry.FingerprintGame.CurrentPlayer.RemainingMana == 0 &&
                keep.CurrentPlayerId == other && keep.FingerprintGame.Turn == turn + 1 && !keep.CanExpand &&
                !keep.HasPendingChoice && root.HasPendingChoice && root.CanExpand, "Rewind changed its parent or wrong turn.");
        }
        foreach (bool retry in new[] { false, true })
        {
            var live = Game.LoadSnapshot(saved);
            var fork = trace.ForkReplay();
            FairMove(live, fork, offered[retry ? 0 : 1].Matches);
            var opponent = Seat(live, other);
            Require(live.Turn == (retry ? turn : turn + 1) && live.CurrentPlayer.PlayerId == (retry ? seat : other) &&
                opponent.HandZone.Count == hand + (retry ? 0 : 1) && opponent.DeckZone.Count == deck - (retry ? 0 : 1) &&
                fork.Log(other).All()[^1] is { EventType: 5, IsOwn: false, SourceCardId: "", TargetCardId: "" },
                "Only a retry should undo the opponent draw; neither answer may disclose the private choice.");
        }

        var options = AutoSearch(new() { ["search_mode"] = "gumbel", ["rollout_k"] = "16",
            ["rollout_temp"] = "0", ["q_agg"] = "world2max" });
        var policy = new AutoStoneSeatPolicy(new BeamVerifyEvaluator(), 37, seat, null, 0, 0, options, trace, 0, 1);
        GumbelSearchSnapshot run = null;
        policy.ObserveGumbel = snapshot => run = snapshot;
        policy.Choose(game, legal, recordPolicy: false);
        Require(!policy.GumbelFallback && run?.Visits.Sum() == 16 && run.Visits.All(n => n > 0) &&
            run.AllRollouts.Select(r => r.Lane.WorldIndex).Distinct().Count() == 2 &&
            trace.GumbelFailures(seat, 0) == null && saved.SequenceEqual(game.SaveSnapshot()),
            "Off-turn Rewind must use the full two-world search without mutating the authoritative state.");
        Console.WriteLine($"PASS Gumbel off-turn Rewind seat {seat}: both actions, two worlds, 16 visits");

        static void Reject(FairBotState state, BotAction move)
        {
            try { state.ApplyLegal(move); }
            catch (InvalidOperationException) { return; }
            throw new InvalidOperationException("Accepted a pass or foreign choice during Rewind.");
        }
    }

    private static void RewindTurnStart(int seat)
    {
        Run(false, true);
        Run(true, false);
        Require(Run(true, true) == Run(true, true, swap: true),
            "A provisional turn-start draw changed a decision before it was confirmed.");
        ExtraTurn();
        Console.WriteLine($"PASS Rewind turn start seat {seat}: keep, retry, hidden draw, policy, EOT and extra turn");

        void ExtraTurn()
        {
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var caster = game.CurrentPlayer;
            // 三次回合起点分别有 0、1、3 甲，区分重来分支是否引用了错误的前一回合。
            caster.Hero.Armor = 1;
            FairMove(game, trace, t => t is EndTurnTask);
            FairMove(game, trace, t => t is EndTurnTask);
            int turn = game.Turn, draw = caster.DeckZone.TopCard.Id;
            caster.BaseMana = 1;
            caster.Hero.Armor = 3;
            TurnQueueRules.Prepend(game, caster);
            var sands = Add(caster, "TIME_EVENT_999", Zone.HAND);
            FairMove(game, trace, t => t.Source == sands);
            AutoPlayRules.RequestTurnEnd(caster);
            FairMove(game, trace, t => t is ChooseTask);
            Require(game.Turn == turn + 1 && game.CurrentPlayer.PlayerId == seat && trace.Ledger(seat).Observed(draw),
                "Missing extra turn before Rewind.");
            var answer = BotAction.From(ChooseTask.Pick(caster, game.Rewind.RewindEntityId));
            var branch = GumbelTemplate(game, seat, trace).Instantiate(37).ApplyLegal(answer);
            Require(trace.Temporal(branch.FingerprintGame, branch.FingerprintGame.CurrentPlayer, branch.Facts,
                trace.Log(seat).OpponentPlays)[5] == 3d / 15,
                "Projected retry used the cancelled extra turn as its previous turn.");
            var fork = trace.ForkReplay();
            FairMove(game, fork, answer.Matches);
            Require(game.Turn == turn && !fork.Ledger(seat).Observed(draw) &&
                SrbEncode(game, fork, seat).State.Dense128[89] == 3f / 15, "Extra turn leaked into a confirmed retry.");
        }

        string Run(bool cross, bool retry, bool swap = false)
        {
            var deck = Enumerable.Repeat("CS2_182", 30).ToArray();
            deck[15] = "CS2_029";
            var game = FairFixture(CardClass.MAGE, deck, seed: 41);
            var trace = FairTrace(game);
            void End() => FairMove(game, trace, t => t is EndTurnTask);
            if (seat == 2) End();
            int turn = game.Turn, other = 3 - seat;
            var pile = game.CurrentOpponent.DeckZone;
            if (swap)
            {
                var spell = pile.Single(c => c.Card.Id == "CS2_029");
                pile.SetEntity(Array.IndexOf(pile.ToArray(), spell), pile.TopCard);
                pile.SetEntity(pile.Count - 1, spell);
            }
            int draw = pile.TopCard.Id;
            Require(pile.TopCard.Card.Id == (swap ? "CS2_029" : "CS2_182") && !trace.Ledger(other).Observed(draw),
                "Expected two unseen top cards.");
            game.CurrentPlayer.BaseMana = 5;
            var sands = Add(game.CurrentPlayer, "TIME_EVENT_999", Zone.HAND);
            FairMove(game, trace, t => t.Source == sands);
            if (cross) AutoPlayRules.RequestTurnEnd(game.CurrentPlayer);
            FairMove(game, trace, t => t is ChooseTask);
            Require(game.Turn == turn + (cross ? 1 : 0) && game.CurrentPlayer.PlayerId == (cross ? other : seat) &&
                game.Rewind != null && trace.Ledger(other).Observed(draw) == cross, "Missing provisional Rewind boundary.");
            string offer = View(seat);
            int answer = retry ? game.Rewind.RewindEntityId : game.Rewind.KeepEntityId;
            FairMove(game, trace, t => t is ChooseTask pick && pick.Choices.Single() == answer);
            var waiting = Seat(game, other);
            Require(game.Turn == (retry ? turn : turn + 1) && trace.Ledger(other).Observed(draw) == !retry &&
                waiting.HandZone.Any(c => c.Id == draw) == !retry &&
                EncodeOwnDeck(trace.Facts(game, waiting).OwnDeckKnowledge).SequenceEqual(AutoCounts(waiting.DeckZone.Select(c => c.Card.Id))) &&
                trace.Log(other).All()[^1] is { EventType: 5, IsOwn: false, SourceCardId: "", TargetCardId: "", TargetSide: 0 },
                "Rewind failed to restore the deck or exposed a private answer.");
            string beforeDraw = retry ? View(seat) + View(other) : "";
            if (retry) FairMove(game, trace, t => t is ChooseTask);
            // 重来时在 T 铺场，保留时等 T+2 再铺场。T+3 的敌方场攻变化分别是 0 和 4。
            void Yeti() => FairMove(game, trace, t => t is PlayCardTask && t.Source.Card.Id == "CS2_182");
            if (retry) { Yeti(); End(); }
            Require(game.Turn == turn + 1 && game.CurrentPlayer.PlayerId == other && trace.Ledger(other).Observed(draw) &&
                game.CurrentPlayer.HandZone.Any(c => c.Id == draw) && AutoStats.Read(game.CurrentPlayer).EnemyAttack == (retry ? 4 : 0),
                "Missing confirmed turn-start draw or board.");
            End();
            if (!retry) Yeti();
            End();
            var actor = game.CurrentPlayer;
            var facts = trace.Facts(game, actor);
            var tasks = AutoFilterActions(Legal(game, trace.Steps.Count), facts, false);
            Require(game.Turn == turn + 3 && actor.PlayerId == other && tasks.Length > 1 &&
                AutoStats.Read(actor).EnemyAttack == 4, "Expected a searchable turn with the enemy Yeti.");
            var policy = new AutoStoneSeatPolicy(new BeamVerifyEvaluator(), 37, other, null, 0, 0, default, trace, 0, 1);
            policy.EvaluateRoot(game, actor, facts, tasks, out var root);
            End();
            float expected = retry ? 0 : 4f / 15;
            Require(root.Dense128[92] == expected && trace.Steps[^1].State.Dense128[92] == expected &&
                trace.EotSamples[^1].State.Dense128[92] == expected, "Incorrect previous turn in policy, step or EOT.");
            return offer + beforeDraw;

            string View(int viewer)
            {
                var (state, history) = SrbEncode(game, trace, viewer);
                return JsonSerializer.Serialize(new { state, history }, AutoJson);
            }
        }
    }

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

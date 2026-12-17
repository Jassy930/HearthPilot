using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    public static int AutoStoneReplayVerify(string[] args)
    {
        try { return ReplayFile(args); }
        catch (Exception ex) when (ex is InvalidDataException or JsonException or IOException)
        {
            Console.Error.WriteLine(ex.Message);
            return 1;
        }
    }

    private static int ReplayFile(string[] args)
    {
        var options = V7Options(args);
        bool skipPostgameSearch = Flag("skip_postgame_search");
        if (options.ContainsKey("skip_postgame_search") && string.IsNullOrWhiteSpace(options.GetValueOrDefault("turn_log")))
            throw new InvalidDataException("skip_postgame_search requires a complete duel with turn_log.");
        var plan = MatchPlan.Read(options) ?? throw new ArgumentException("Expected matchups=plan.json");
        var run = new AutoRun(options, 1, plan);
        AutoDuelGame ReadDuel(string line)
        {
            var duel = JsonSerializer.Deserialize(line, WorkerJson.Default.AutoDuelGame);
            if (duel == null || (uint)(duel.Seed - plan.First) >= plan.Pairs.Length)
                throw new InvalidDataException("Duel seed outside matchups.");
            return duel;
        }

        bool hasVisitProbe = options.ContainsKey("verify_unvisited") || options.ContainsKey("verify_unusual");
        bool verifyAllRoots = Flag("verify_all_roots");
        bool decisionViews = Flag("decision_views");
        if (options.ContainsKey("decision_views") && string.IsNullOrWhiteSpace(options.GetValueOrDefault("turn_log")))
            throw new InvalidDataException("decision_views requires a complete duel with turn_log.");
        if (Flag("failed_prefix"))
        {
            if (options.ContainsKey("turn_log") || hasVisitProbe || options.ContainsKey("verify_all_roots"))
                throw new InvalidDataException("A failed duel prefix has neither a result nor rollout visits.");
            int prefixes = 0;
            foreach (var line in File.ReadLines(V7Path(V7Required(options, "in"))))
            {
                ReplayDuel(run, ReadDuel(line), failedPrefix: Console.Out);
                prefixes++;
            }
            if (prefixes == 0) throw new InvalidDataException("Empty duel input.");
            Console.WriteLine($"PASS failed_prefixes={prefixes}");
            return 0;
        }
        if (options.ContainsKey("turn_log"))
        {
            if (hasVisitProbe)
                throw new InvalidDataException("Duel logs contain actions, not rollout visits.");
            var input = V7Path(V7Required(options, "in"));
            var path = V7Required(options, "turn_log");
            if (File.Exists(path)) throw new InvalidDataException($"Output already exists: {path}");
            var pending = path + ".partial";
            var file = File.Open(pending, FileMode.CreateNew, FileAccess.Write);
            try
            {
                int count = 0;
                using (var output = new StreamWriter(file))
                foreach (var line in File.ReadLines(input))
                {
                    foreach (var turn in ReplayDuel(run, ReadDuel(line), probes: verifyAllRoots ? Console.Out : null,
                        decisionViews: decisionViews, skipPostgameSearch: skipPostgameSearch))
                        AutoWrite(output, turn);
                    count++;
                }
                if (count == 0) throw new InvalidDataException("Empty duel input.");
                File.Move(pending, path);
                if (skipPostgameSearch) Console.WriteLine("SKIPPED postgame lethal and defense searches");
                Console.WriteLine($"PASS duels={count}");
            }
            finally { File.Delete(pending); }
            return 0;
        }
        bool Flag(string name) => options.GetValueOrDefault(name, "0") switch
        {
            "0" => false, "1" => true, _ => throw new InvalidDataException($"Expected {name}=0 or 1.")
        };
        bool verifyUnvisited = Flag("verify_unvisited"), verifyUnusual = Flag("verify_unusual");
        int games = 0;
        foreach (var line in File.ReadLines(V7Path(V7Required(options, "in"))))
        {
            var item = JsonSerializer.Deserialize(line, WorkerJson.Default.AutoRolloutGame);
            if (item is not { Seat: 1 or 2, Turn0Samples.Length: 2, Steps.Length: > 0 } ||
                (uint)(item.Seed - plan.First) >= plan.Pairs.Length)
                throw new InvalidDataException("Invalid opening or seed.");
            var (primary, opponent) = run.DeckPair(item.Seed);
            if (primary.Label != item.Primary || opponent.Label != item.Opponent)
                throw new InvalidDataException("Recorded decks do not match the plan.");
            ReplayRollout(run, item, primary, opponent, verifyUnvisited, verifyUnusual, verifyAllRoots);
            games++;
        }
        if (games == 0) throw new InvalidDataException("Empty replay input.");
        return 0;
    }

    private static AutoAutopsyTurn[] ReplayDuel(AutoRun run, AutoDuelGame item, TextWriter failedPrefix = null,
        TextWriter probes = null, bool decisionViews = false, bool skipPostgameSearch = false)
    {
        var (primary, opponent) = run.DeckPair(item.Seed);
        if (item.Seat is not (1 or 2) || item.DecisionTimes is not { Count: > 0 } ||
            (failedPrefix != null ? string.IsNullOrEmpty(item.Error) || item.Winner != -1 : item.Error != null) ||
            item.Primary != primary.Label || item.Opponent != opponent.Label)
            throw new InvalidDataException("Invalid duel or mismatched decks.");
        var game = CreateGame(primary, opponent, item.Seat, item.Seed, run.Meta);
        var trace = ComboTrace(run, item.Seed, item.Seat, primary, opponent);
        var tracker = new AutoAutopsyTracker(item.Seed, item.Seat, item.Primary, item.Opponent, trace, null, 4000, 2500,
            decisionViews);
        int[] steps = new int[3];
        int roots = 0, attempts = 0;
        string failure = null;
        for (int i = 0; i < item.DecisionTimes.Count; i++)
        {
            if (game.State == State.COMPLETE) throw new InvalidDataException($"Extra decision at {i}.");
            var legal = Legal(game, i);
            trace.BeforeDecision(game);
            var decision = item.DecisionTimes[i];
            int turn = game.Step == Step.BEGIN_MULLIGAN ? 0 : game.Turn;
            if (decision.LegalCount != legal.Count || (uint)decision.LegalIndex >= legal.Count ||
                decision.Turn != turn || decision.Seat != legal[0].Controller.PlayerId)
                throw new InvalidDataException($"Duel {item.Seed}/{item.Seat} action mismatch at {i}.");
            if (turn > 0) steps[decision.Seat]++;
            if (probes != null && turn > 0 && failure == null)
            {
                // 双座共用原动作下标，搜索日志的 decision 则从各自换牌后第一手计起。
                var tasks = CfRerankLegal(game, trace, legal);
                if (tasks.Length > 1)
                {
                    roots++;
                    var error = ProbeReplayRoot(game, trace, tasks, item.Seed, i, ref attempts);
                    if (error != null)
                        failure = $"actor={decision.Seat} turn={turn} decision={steps[decision.Seat]} {error}";
                }
            }
            var task = legal[decision.LegalIndex];
            var missed = trace.BeforeEndTurn(game, legal, task);
            trace.BeforeTask(game, legal, task, record: false);
            tracker.ObserveDecision(game, legal, task, missed);
            Apply(game, task);
            trace.AfterTask(game);
            tracker.AfterTask(game);
        }
        if (failedPrefix != null)
        {
            // DecisionTimes 在 Apply 之前写入。验证最后一手后停在下一次选择，不代选或补写胜负。
            if (game.State == State.COMPLETE) throw new InvalidDataException("Expected an unfinished duel.");
            var next = Legal(game, item.DecisionTimes.Count);
            int turn = game.Step == Step.BEGIN_MULLIGAN ? 0 : game.Turn;
            failedPrefix.WriteLine($"PREFIX seed={item.Seed} seat={item.Seat} decisions={item.DecisionTimes.Count} " +
                $"turn={turn} actor={next[0].Controller.PlayerId} legal={next.Count}");
            return Array.Empty<AutoAutopsyTurn>();
        }
        if (game.State != State.COMPLETE || game.Turn != item.Turns || Winner(game) != item.Winner ||
            trace.FirstSeat != item.FirstSeat || steps[item.Seat] != item.Steps || steps[3 - item.Seat] != item.OpponentSteps ||
            trace.TurnsSeat1 != item.TurnsSeat1 || trace.TurnsSeat2 != item.TurnsSeat2 ||
            trace.MissedFreeDamageSeat1 != item.MissedFreeDamageSeat1 || trace.MissedFreeDamageSeat2 != item.MissedFreeDamageSeat2)
            throw new InvalidDataException($"Duel {item.Seed}/{item.Seat} result mismatch.");
        var rows = tracker.OnGameFinished(item.Winner, item.Turns, skipPostgameSearch).ToArray();
        CheckReplayTurns(item, rows, failure);
        if (decisionViews && (rows.Any(row => row.DecisionViews?.Count != row.ActionCount) ||
            !rows.SelectMany(row => row.DecisionViews).Select(view => view.ActorSeat)
                .SequenceEqual(item.DecisionTimes.Where(d => d.Turn > 0).Select(d => d.Seat))))
            throw new InvalidDataException($"Duel {item.Seed}/{item.Seat} decision views do not match recorded actions.");
        probes?.WriteLine($"PROBE duel={item.Seed} seat={item.Seat} roots={roots} attempts={attempts}");
        return rows;
    }

    private static void CheckReplayTurns(AutoDuelGame item, AutoAutopsyTurn[] rows, string failure = null)
    {
        var failed = rows.FirstOrDefault(t => t.TelemetryErrorCount != 0);
        if (failed != null)
            throw new InvalidDataException($"Duel {item.Seed}/{item.Seat} incomplete turn analysis at turn " +
                $"{failed.Turn}, actor {failed.ActorSeat}: {failed.TelemetryError}" +
                (failure == null ? "" : $" ({failure})"));
        if (failure != null) throw new InvalidDataException($"Duel {item.Seed}/{item.Seat}: {failure}");
        // 被接管的回合可能没有决策，回合外答复也仍记在当前回合。只核对逐手所属回合。
        var expected = item.DecisionTimes.Where(d => d.Turn > 0).Select(d => d.Turn);
        if (!rows.SelectMany(t => Enumerable.Repeat(t.Turn, t.ActionCount)).SequenceEqual(expected))
            throw new InvalidDataException($"Duel {item.Seed}/{item.Seat} turn actions do not match recorded decisions.");
    }

    private static void ReplayRollout(AutoRun run, AutoRolloutGame item, ImportedDeck primary, ImportedDeck opponent,
        bool verifyUnvisited, bool verifyUnusual, bool verifyAllRoots)
    {
        var (deck1, deck2) = item.Seat == 1 ? (primary, opponent) : (opponent, primary);
        string opening = JsonSerializer.Serialize(item.Turn0Samples, AutoJson);
        bool privileged = item.Steps[0].OppDeckCounts != null;
        string error = "opening";
        int limit = 1;
        // 轨迹的动作从换牌后开始。遍历两座合法换牌，同一开局编码可能对应多个牌库顺序。
        for (int trial = 0; trial < limit; trial++)
        {
            var game = CreateGame(primary, opponent, item.Seat, item.Seed, run.Meta);
            var trace = new AutoMatchTrace(item.Seed, deck1, deck2, run.Brain, captureOpening: true, privileged);
            int step = 0, combinations = 1;
            while (game.Step == Step.BEGIN_MULLIGAN)
            {
                var legal = Legal(game, step++);
                trace.BeforeDecision(game);
                ComboApply(game, trace, legal, legal[trial / combinations % legal.Count]);
                combinations = checked(combinations * legal.Count);
            }
            limit = combinations;
            trace.BeforeDecision(game);
            if (JsonSerializer.Serialize(trace.Openings, AutoJson) != opening) continue;
            int aliases = 0, unvisited = 0, unusual = 0, roots = 0, attempts = 0;
            string failure = null;
            error = null;
            for (int i = 0; i < item.Steps.Length; i++)
            {
                if (game.State == State.COMPLETE) { error = $"early end at {i}"; break; }
                var legal = Legal(game, step++);
                if (i > 0) trace.BeforeDecision(game);
                var ctrl = legal[0].Controller;
                var tasks = AutoFilterActions(legal, trace.Facts(game, ctrl), ctrl.Choice != null);
                var expected = item.Steps[i];
                if ((uint)expected.ChosenIdx >= tasks.Length) { error = $"chosen index at {i}"; break; }
                if ((verifyAllRoots || verifyUnvisited || verifyUnusual) && tasks.Length > 1 && failure == null)
                {
                    var visits = expected.SearchVisits;
                    if (visits == null || visits.Length != tasks.Length || visits.Any(v => v < 0))
                        failure = $"invalid visits at {i}";
                    else if (verifyUnusual && (expected.SearchQ?.Length != visits.Length || expected.SearchQ.Any(q => !double.IsFinite(q))))
                        failure = $"invalid search Q at {i}";
                    else
                    {
                        bool empty = visits.All(v => v == 0);
                        bool odd = !empty && verifyUnusual && UnusualVisits(visits, expected.SearchQ);
                        if (verifyAllRoots || empty && verifyUnvisited || odd)
                        {
                            roots++;
                            if (empty) unvisited++;
                            if (odd) unusual++;
                            // 只有原局完整匹配后才报告，避免将换牌歧义误报为搜索故障。
                            failure = ProbeReplayRoot(game, trace, tasks, item.Seed, i, ref attempts);
                        }
                    }
                }
                var task = tasks[expected.ChosenIdx];
                trace.BeforeEndTurn(game, legal, task);
                trace.BeforeTask(game, legal, task, true);
                // 只核对模拟器和编码器。没有重新运行策略或搜索。
                var recorded = expected with { SoftProbs = null, OldLogProb = null, OldValueProb = null,
                    PbrsEotValue = null, SearchQ = null, SearchVisits = null, RootValueLogit = null };
                if (JsonSerializer.Serialize(recorded, AutoJson) != JsonSerializer.Serialize(trace.Steps[i], AutoJson))
                { error = $"decision at {i}"; break; }
                int before = trace.EotSamples.Count;
                Apply(game, task);
                trace.AfterTask(game);
                if (trace.EotSamples.Count != before)
                {
                    var eot = trace.EotSamples[before];
                    int extra = ExcessAfterProjection(game, eot);
                    if (extra < 0) { error = $"known deck at EOT {before}"; break; }
                    aliases += extra;
                }
            }
            if (error != null) continue;
            if (game.State != State.COMPLETE || Winner(game) != item.Winner || game.Turn != item.Turns)
            { error = "outcome"; continue; }
            if (JsonSerializer.Serialize(item.EotSamples, AutoJson) != JsonSerializer.Serialize(trace.EotSamples.ToArray(), AutoJson)
                || JsonSerializer.Serialize(item.EventsSeat1, AutoJson) != JsonSerializer.Serialize(trace.Log(1).All(), AutoJson)
                || JsonSerializer.Serialize(item.EventsSeat2, AutoJson) != JsonSerializer.Serialize(trace.Log(2).All(), AutoJson))
            { error = "end-of-turn states or events"; continue; }
            if (failure != null) throw new InvalidDataException($"Seed {item.Seed} seat {item.Seat}: {failure}");
            if (verifyAllRoots || verifyUnvisited || verifyUnusual)
            {
                string counts = (verifyUnvisited ? $" unvisited={unvisited}" : "") + (verifyUnusual ? $" unusual={unusual}" : "");
                if (verifyAllRoots) counts += $" roots={roots}";
                Console.WriteLine($"PROBE seed={item.Seed} seat={item.Seat}{counts} attempts={attempts}");
            }
            Console.WriteLine($"PASS seed={item.Seed} seat={item.Seat} trial={trial + 1}/{limit} steps={item.Steps.Length} eot={trace.EotSamples.Count} aliases={aliases}");
            return;
        }
        throw new InvalidDataException($"Seed {item.Seed} seat {item.Seat} mismatch: {error}");
    }

    // 与 check_matchups.py 的 K16/K64 审计一致。只有已访问的动作可能提供提前获胜的证据。
    private static bool UnusualVisits(int[] visits, double[] q)
    {
        long total = 0;
        bool high = false;
        for (int i = 0; i < visits.Length; i++)
        {
            total += visits[i];
            high |= visits[i] > 0 && q[i] == 12;
        }
        return total is not (0 or 16 or 64) && (total > 64 || !high);
    }

    private static string ProbeReplayRoot(Game game, AutoMatchTrace trace, PlayerTask[] tasks, int seed, int index, ref int attempts)
    {
        int actor = tasks[0].Controller.PlayerId, world = 0, action = -1;
        try
        {
            var template = GumbelTemplate(game, actor, trace);
            for (; world < 2; world++)
            {
                action = -1;
                var root = template.Instantiate(world == 0 ? Salt(seed, actor, game.Turn)
                    : Salt(seed, actor, game.Turn, world));
                if (!root.CanExpand) throw new InvalidDataException("Cannot expand root.");
                if (root.FingerprintGame.Auras.Any(a => a is SabberStoneCore.Auras.MultiAura &&
                    a.Owner is SabberStoneCore.Model.Entities.Unknown))
                    throw new InvalidDataException("Masked entity retained a composite aura.");
                for (action = 0; action < tasks.Length; action++)
                {
                    root.Apply(BotAction.From(tasks[action]));
                    attempts++;
                }
            }
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            var cause = e.GetBaseException();
            return $"step={index} world={world} action={action} {cause.GetType().Name}: {cause.Message}";
        }
        return null;
    }

    // 仅在离线回放中读取实局作核对。相同数量的伪装槽不足以证明它就是缺少的那张牌。
    private static int ExcessAfterProjection(Game game, AutoEot eot)
    {
        var deck = Seat(game, eot.Seat).DeckZone;
        int aliases = 0;
        foreach (var known in eot.State.OwnDeck)
        {
            int raw = deck.Count(c => AutoLabelId(c) == known.Id);
            if (raw >= known.Count) continue;
            if (deck.Count(c => AutoCardId(c) == known.Id) < known.Count) return -1;
            aliases += known.Count - raw;
        }
        return aliases;
    }
}

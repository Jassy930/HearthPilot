using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    public static int AutoStoneReplayVerify(string[] args)
    {
        try { return ReplayFile(args); }
        catch (Exception ex) when (ex is InvalidDataException or JsonException)
        {
            Console.Error.WriteLine(ex.Message);
            return 1;
        }
    }

    private static int ReplayFile(string[] args)
    {
        var options = V7Options(args);
        var plan = MatchPlan.Read(options) ?? throw new ArgumentException("Expected matchups=plan.json");
        var run = new AutoRun(options, 1, plan);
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
            ReplayRollout(run, item, primary, opponent, verifyUnvisited, verifyUnusual);
            games++;
        }
        if (games == 0) throw new InvalidDataException("Empty replay input.");
        return 0;
    }

    private static void ReplayRollout(AutoRun run, AutoRolloutGame item, ImportedDeck primary, ImportedDeck opponent,
        bool verifyUnvisited, bool verifyUnusual)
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
            int aliases = 0, unvisited = 0, unusual = 0, attempts = 0;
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
                if ((verifyUnvisited || verifyUnusual) && tasks.Length > 1 && failure == null)
                {
                    var visits = expected.SearchVisits;
                    if (visits == null || visits.Length != tasks.Length || visits.Any(v => v < 0))
                        failure = $"invalid visits at {i}";
                    else if (verifyUnusual && (expected.SearchQ?.Length != visits.Length || expected.SearchQ.Any(q => !double.IsFinite(q))))
                        failure = $"invalid search Q at {i}";
                    else
                    {
                        bool empty = visits.All(v => v == 0);
                        if (empty ? verifyUnvisited : verifyUnusual && UnusualVisits(visits, expected.SearchQ))
                        {
                            if (empty) unvisited++; else unusual++;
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
            if (verifyUnvisited || verifyUnusual)
            {
                string counts = (verifyUnvisited ? $" unvisited={unvisited}" : "") + (verifyUnusual ? $" unusual={unusual}" : "");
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

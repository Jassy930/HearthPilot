#nullable enable
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Text.Json.Nodes;
#if !ENGINE_SOURCE
using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Runtime.Loader;

var dll = Path.GetFullPath(args.Single());
AssemblyLoadContext.Default.Resolving += (context, name) =>
{
    var path = Path.Combine(Path.GetDirectoryName(dll)!, name.Name + ".dll");
    return File.Exists(path) ? context.LoadFromAssemblyPath(path) : null;
};
var assembly = AssemblyLoadContext.Default.LoadFromAssemblyPath(dll);
ClientWireTest.Run(assembly);
#else
using static TurnValueExperiment;
#endif

internal static class ClientWireTest
{
#if ENGINE_SOURCE
    internal static void Run()
    {
        static AutoState State(float marker)
        {
            var dense = new float[128];
            dense[0] = marker;
            var attrs = new float[44];
            attrs[1] = -2.25f;
            return new(9, dense, [new("TEST", 2)], [new("TEST", 1)],
                [new("TEST", 4, 3, attrs, ["TEST"], [5])]);
        }
        static AutoEvent[] History(int kind = 6, int side = 2, float[]? delta = null, int turn = 2) =>
            [new(turn, 3, kind, true, "TEST", "", side, delta ?? new float[6])];
        static AutoAction[] Actions(int position) =>
            [new(5, 1, -1, "TEST", "", position, 0, false, true, false, false)];
        static AutoStoneGpuClient Client(WireServer server) => new($"gpu:127.0.0.1:{server.Port}/0");
        static (float Value, float[] Policy)[] Eval(AutoStoneGpuClient client,
            params (float Marker, AutoEvent[] History, int Position)[] rows) =>
            client.EvaluateSteps(rows.Select(row => State(row.Marker)).ToArray(),
                rows.Select(row => row.History).ToArray(), rows.Select(row => Actions(row.Position)).ToArray());
#else
    internal static void Run(Assembly assembly)
    {
        Type Nested(string name) => assembly.GetType("TurnValueExperiment+" + name, throwOnError: true)!;

        Array TypedArray(Type type, object[] values)
        {
            var array = Array.CreateInstance(type, values.Length);
            for (int i = 0; i < values.Length; i++) array.SetValue(values[i], i);
            return array;
        }

        object New(string name, params object[] fields) => Activator.CreateInstance(Nested(name), fields)!;
        object State(float marker)
        {
            var dense = new float[128];
            dense[0] = marker;
            var attrs = new float[44];
            attrs[1] = -2.25f;
            return New("AutoState", 9, dense,
                TypedArray(Nested("CountAtom"), [New("CountAtom", "TEST", 2)]),
                TypedArray(Nested("CountAtom"), [New("CountAtom", "TEST", 1)]),
                TypedArray(Nested("AutoToken"), [New("AutoToken", "TEST", 4, 3, attrs, new[] { "TEST" }, new[] { 5 })]));
        }
        Array History(int kind = 6, int side = 2, float[]? delta = null, int turn = 2) =>
            TypedArray(Nested("AutoEvent"), [New("AutoEvent", turn, 3, kind, true, "TEST", "", side, delta ?? new float[6])]);
        Array Actions(int position) =>
            TypedArray(Nested("AutoAction"), [New("AutoAction", 5, 1, -1, "TEST", "", position, 0, false, true, false, false)]);

        var clientType = Nested("AutoStoneGpuClient");
        var evaluate = clientType.GetMethod("EvaluateSteps")!;
        IDisposable Client(WireServer server) =>
            (IDisposable)Activator.CreateInstance(clientType, $"gpu:127.0.0.1:{server.Port}/0")!;

        (float Value, float[] Policy)[] Eval(IDisposable client, params (float Marker, Array History, int Position)[] rows)
        {
            try
            {
                return ((float, float[])[])evaluate.Invoke(client, [
                    TypedArray(Nested("AutoState"), rows.Select(row => State(row.Marker)).ToArray()),
                    TypedArray(Nested("AutoEvent").MakeArrayType(), rows.Select(row => row.History).ToArray()),
                    TypedArray(Nested("AutoAction").MakeArrayType(), rows.Select(row => Actions(row.Position)).ToArray()),
                ])!;
            }
            catch (TargetInvocationException error) when (error.InnerException != null)
            {
                ExceptionDispatchInfo.Throw(error.InnerException);
                throw;
            }
        }
#endif

        static void Check(bool condition, string message)
        {
            if (!condition) throw new Exception(message);
        }

        static void ExpectInvalid(Action action)
        {
            try { action(); }
            catch (InvalidDataException) { return; }
            throw new Exception("Expected InvalidDataException.");
        }

        byte[]? legacyRow = null;
        foreach (var (fixedWeights, mode, optIn) in new (JsonNode?, JsonNode?, string?)[]
        {
            (true, "none", null), (null, "none", "1"), (false, "none", "1"), ("true", "none", "1"),
            (true, "full", "1"), (true, "prev_turns", "1"), (true, null, "1"), (true, 0, "1"),
        })
        {
            Environment.SetEnvironmentVariable("AUTOSTONE_BENCH_CLIENT_CACHE", optIn);
            using var server = new WireServer(fixedWeights, mode);
            using var client = Client(server);
            var row = (1f, History(), 2);
            Eval(client, row, row);
            Eval(client, row);
            var batches = server.Batches.ToArray();
            Check(batches.Select(batch => batch.Length).SequenceEqual(new[] { 2, 1 }), "Legacy batch changed.");
            Check(batches.SelectMany(batch => batch).All(wire => wire.Events == 1), "History dropped without opt-in.");
            legacyRow = batches[0][0].WithoutEvents;
        }

        Environment.SetEnvironmentVariable("AUTOSTONE_BENCH_CLIENT_CACHE", "1");
        using (var server = new WireServer(true, "none"))
        using (var client = Client(server))
        {
            var a = (1f, History(), 2);
            var b = (2f, History(), 2);
            var c = (1f, History(), 3);
            var result = Eval(client, a, b, (1f, History(turn: 10), 2), c);
            Check(result.Select(row => row.Value).SequenceEqual(new[] { 1f, 2f, 1f, 1f }), "Result order changed.");
            Check(result.Select(row => row.Policy[0]).SequenceEqual(new[] { 2f, 2f, 2f, 3f }), "Action bytes omitted from key.");
            var sent = server.Batches.Single();
            Check(sent.Length == 3 && sent.All(row => row.Events == 0), "Expected three zero-event rows.");
            Check(sent[0].WithoutEvents.SequenceEqual(legacyRow!), "Non-event wire bytes changed.");
            result[0].Policy[0] = -99;
            Check(result[2].Policy[0] == 2 && Eval(client, a)[0].Policy[0] == 2, "Policy array aliases cached results.");
            var mixed = Eval(client, c, (3f, History(), 4), a, (3f, History(), 4));
            Check(mixed.Select(row => row.Policy[0]).SequenceEqual(new[] { 3f, 4f, 2f, 4f })
                && server.Batches.Last().Length == 1, "Mixed hit/miss scatter failed.");
            int requests = server.Batches.Count;
            ExpectInvalid(() => Eval(client, (1f, History(kind: 16), 2)));
            ExpectInvalid(() => Eval(client, (1f, History(side: 7), 2)));
            ExpectInvalid(() => Eval(client, (1f, History(delta: new float[5]), 2)));
            ExpectInvalid(() => Eval(client, (1f, History(delta: [float.NaN, 0, 0, 0, 0, 0]), 2)));
            ExpectInvalid(() => Eval(client, (1f, null!, 2)));
            Check(server.Batches.Count == requests, "An all-hit call used the server.");

            server.RejectNext = true;
            var first = (4f, History(), 4);
            var second = (5f, History(), 4);
            ExpectInvalid(() => Eval(client, first, second));
            Eval(client, first, second);
            Check(server.Batches.Last().Length == 2, "An invalid server response seeded the cache.");

            var many = Enumerable.Range(1000, 513).Select(i => ((float)i, History(), 2)).ToArray();
            Eval(client, many);
            requests = server.Batches.Count;
            Eval(client, many[^1]);
            Check(server.Batches.Count == requests, "Most recent row was lost.");
            Eval(client, many[0]);
            Check(server.Batches.Count == requests + 1, "Oldest row exceeded the row limit.");

            Eval(client, (0f, History(), 2), (float.NegativeZero, History(), 2));
            Check(server.Batches.Last().Length == 2, "Exact byte equality collapsed +0 and -0.");
#if ENGINE_SOURCE
            var node = new PolicyInput(State(7), History(), Actions(7));
            var same = new PolicyInput(State(7), History(), Actions(7));
            client.EvaluateInputs([node, same, node]);
            var bytes = server.Batches.Last().Single().WithoutEvents;
            Eval(client, (8f, History(), 8));
            requests = server.Batches.Count;
            Check(client.EvaluateInputs([same, node]).All(x => x.PolicyLogits[0] == 7)
                && server.Batches.Count == requests, "A reused node points at scratch bytes.");
            Eval(client, many);
            client.EvaluateInputs([node]);
            Check(server.Batches.Last().Single().WithoutEvents.SequenceEqual(bytes), "Eviction lost a reusable input.");
            var large = new PolicyInput(State(7), Enumerable.Repeat(History()[0], 256).ToArray(), Actions(7));
            client.EvaluateInputs([large]);
            ExpectInvalid(() => client.EvaluateInputs(Enumerable.Repeat(large, 7000).ToArray()));
            using var otherServer = new WireServer(true, "none", alternate: true);
            using var other = Client(otherServer);
            other.EvaluateInputs([node]);
            Check(!otherServer.Batches.Single().Single().WithoutEvents.SequenceEqual(bytes),
                "A node reused card indices from another vocabulary.");
#endif
        }
#if ENGINE_SOURCE
        using (var server = new WireServer(true, "none", deckContext: true))
        using (var client = Client(server))
        {
            ExpectInvalid(() => Eval(client, (1f, History(), 2)));
            var log = new AutoEventLog(1);
            log.SeedHistory([History(1)[0], History(5)[0], History(8)[0], History(10)[0]], 2);
            var branch = log.Clone();
            for (int i = 0; i < 257; i++) branch.AddStartOfGame(2, "TEST", 0);
            var child = branch.Clone();
            branch.AddStartOfGame(2, "TEST", 0);
            log.AddStartOfGame(1, "TEST", 0);
            var counts = child.VisibleCounts();
            Check(counts[17] == 1 && counts[12] == 257 && counts.Sum() == 258,
                "Public counts must use only the complete branch prefix.");
            AutoState DeckState(int copies, AutoEventLog events) =>
                State(1) with { StartingCards = [1, copies, 0, 1], EventCounts = events.VisibleCounts() };
            var states = new[] { DeckState(1, child), DeckState(2, child), DeckState(1, branch), DeckState(1, child) };
            for (int i = 0; i < 2; i++)
                client.EvaluateSteps(states, states.Select(_ => History()).ToArray(), states.Select(_ => Actions(2)).ToArray());
            var sent = server.Batches.Single();
            Check(sent.Length == 3 && BitConverter.ToInt32(sent[1].WithoutEvents, 8) == 2 &&
                BitConverter.ToInt32(sent[2].WithoutEvents, 20 + 12 * 4) == 258,
                "Step cache mixed starting decks or public counts.");
        }
        using (var server = new WireServer(true, "public", deckContext: true, publicHistory: "recent"))
        using (var client = Client(server))
        {
            AutoState PublicState(IEnumerable<AutoEvent> events)
            {
                var log = new AutoEventLog(1);
                log.SeedHistory(events, 2);
                var (counts, window) = log.PublicContext();
                return State(1) with { StartingCards = [1, 1, 0, 1], EventCounts = counts, PublicEvents = window };
            }
            var a = History(1)[0];
            var b = History(2)[0] with { IsOwn = false };
            var states = new[] { PublicState([a, b]), PublicState([b, a]), PublicState([a, History(8)[0], b]) };
            var longPrefix = Enumerable.Repeat(a, 255).Append(b);
            var extended = PublicState(longPrefix.Concat([History(5)[0], History(8)[0], History(10)[0]]));
            Check(extended.PublicEvents.Length == 256 && extended.EventCounts[17] == 255 &&
                extended.PublicEvents.SequenceEqual(PublicState(longPrefix).PublicEvents),
                "A private action displaced a public event.");
            var branch = new AutoEventLog(1);
            branch.SeedHistory(longPrefix, 2);
            var child = branch.Clone();
            branch.AddStartOfGame(1, "TEST", 0);
            child.AddStartOfGame(2, "TEST", 0);
            var (counts, window) = child.PublicContext();
            Check(counts.SequenceEqual(extended.EventCounts) && window.SequenceEqual(extended.PublicEvents) &&
                branch.PublicContext().Window.SequenceEqual(window), "Unverified opening trigger affected a public prefix.");
            ExpectInvalid(() => client.EvaluateSteps([states[0] with { PublicEvents = null }], [History()], [Actions(2)]));
            client.EvaluateSteps(states, states.Select(_ => History()).ToArray(), states.Select(_ => Actions(2)).ToArray());
            var rows = server.Batches.Single();
            var bytes = rows[0].History;
            Check(rows.Length == 3 && rows.All(r => r.Events == 2) &&
                rows[0].WithoutEvents.SequenceEqual(rows[1].WithoutEvents) &&
                bytes.SequenceEqual(rows[2].History) && !bytes.SequenceEqual(rows[1].History),
                "Public order was lost, private action exposed or cache reused across histories.");
            Check(bytes.Take(16).All(b => b == 0) && bytes.Skip(26).All(b => b == 0) &&
                bytes[16..26].SequenceEqual(new byte[] { 1, 1, 0, 0, 2, 2, 0, 0, 0, 2 }),
                "Public wire must only convey event type, owner and turn.");
        }
        using (var server = new WireServer(true, "none", deckContext: true, publicHistory: "recent"))
        using (var client = Client(server))
            ExpectInvalid(() => _ = client.UsesPublicHistory);
        using (var server = new WireServer(true, "public", deckContext: true, publicHistory: "public_counts"))
        using (var client = Client(server))
            Check(client.UsesPublicHistory, "Public count control did not use the public wire.");
#endif
        Console.WriteLine("Client wire self-test passed.");
    }
}

sealed class WireServer : IDisposable
{
    internal sealed record Row(int Events, byte[] WithoutEvents, byte[] History);
    private readonly TcpListener listener = new(IPAddress.Loopback, 0);
    private readonly Task run;
    public int Port => ((IPEndPoint)listener.LocalEndpoint).Port;
    public ConcurrentQueue<Row[]> Batches { get; } = new();
    public volatile bool RejectNext;

    public WireServer(JsonNode? fixedWeights, JsonNode? mode, bool alternate = false, bool deckContext = false,
        string? publicHistory = null)
    {
        var vocab = new JsonObject
        {
            ["vocab"] = alternate ? new JsonObject { ["OTHER"] = 1, ["TEST"] = 2 } : new JsonObject { ["TEST"] = 1 },
            ["dense_dim"] = 128, ["tok_attr_dim"] = 44, ["max_comp"] = 6,
        };
        if (fixedWeights != null) vocab["static_weights"] = fixedWeights;
        if (mode != null) vocab["history_mode"] = mode;
        if (deckContext) vocab["use_deck_context"] = true;
        if (publicHistory != null) vocab["public_history"] = publicHistory;
        listener.Start();
        run = Task.Run(() => Serve(vocab, deckContext));
    }

    private void Serve(JsonObject vocab, bool deckContext)
    {
        using var client = listener.AcceptTcpClient();
        client.NoDelay = true;
        using var stream = client.GetStream();
        var header = new byte[4];
        while (stream.Read(header, 0, 1) != 0)
        {
            stream.ReadExactly(header.AsSpan(1));
            var payload = new byte[BinaryPrimitives.ReadInt32BigEndian(header)];
            stream.ReadExactly(payload);
            using var response = new MemoryStream();
            using var writer = new BinaryWriter(response);
            writer.Write((byte)0);
            if (payload[0] == 0)
                writer.Write(System.Text.Encoding.UTF8.GetBytes(vocab.ToJsonString()));
            else
            {
                using var request = new MemoryStream(payload);
                using var reader = new BinaryReader(request);
                if (reader.ReadByte() != (deckContext ? 0x83 : 3) || reader.ReadByte() != 0)
                    throw new Exception("Unexpected opcode or slot.");
                var rows = new Row[reader.ReadUInt16()];
                writer.Write(rows.Length);
                for (int i = 0; i < rows.Length; i++)
                {
                    int start = (int)request.Position;
                    if (deckContext)
                    {
                        int cards = reader.ReadInt32();
                        request.Position += cards * 16 + 32 * 4;
                    }
                    float value = reader.ReadSingle();
                    request.Position += 127 * 4;
                    int own = reader.ReadInt32();
                    request.Position += own * 8;
                    int opp = reader.ReadInt32();
                    request.Position += opp * 8;
                    int tokens = reader.ReadInt32();
                    request.Position += tokens * (6 + 4 * 44 + 5 * 6);
                    int eventsStart = (int)request.Position;
                    int events = reader.ReadInt32();
                    request.Position += events * 37;
                    int actionsStart = (int)request.Position;
                    int actions = reader.ReadInt32();
                    if (actions != 1) throw new Exception("Unexpected action count.");
                    request.Position += 6;
                    short position = reader.ReadInt16();
                    request.Position = actionsStart + 4 + 34;
                    rows[i] = new Row(events, [.. payload[start..eventsStart], .. payload[actionsStart..(int)request.Position]],
                        payload[(eventsStart + 4)..actionsStart]);
                    writer.Write(RejectNext && i == rows.Length - 1 ? float.NaN : value);
                    writer.Write(actions);
                    writer.Write((float)position);
                }
                if (request.Position != request.Length) throw new Exception("Trailing request bytes.");
                RejectNext = false;
                Batches.Enqueue(rows);
            }
            BinaryPrimitives.WriteInt32BigEndian(header, (int)response.Length);
            stream.Write(header);
            stream.Write(response.GetBuffer().AsSpan(0, (int)response.Length));
        }
    }

    public void Dispose()
    {
        try { run.WaitAsync(TimeSpan.FromSeconds(5)).GetAwaiter().GetResult(); }
        finally { listener.Stop(); }
    }
}

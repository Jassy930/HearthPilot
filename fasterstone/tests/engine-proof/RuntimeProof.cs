using System.IO.Compression;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Util = SabberStoneCore.Model.Util;

internal static class RuntimeProof
{
    private enum Order { Last = 2, Negative = -1, First = 0 }
    private enum Small : sbyte { Negative = -7 }
    private enum Narrow : short { Negative = -278 }
    private enum Unsigned : ushort { High = 65432 }
    private enum Wide : long { Negative = -234567899999 }
    private enum Flags64 : ulong { High = 0x735400001fffffff }
    [ThreadStatic] private static object threadRoot;
    private class Container<T>
    {
        internal enum Code : short { Last = 3, Negative = -1, First = 1 }
    }

    private static class Registry
    {
        internal static readonly int Count = 1;
        internal static int Counter => Count;
    }

    private sealed class Fault
    {
        public Fault() => throw new InvalidDataException();
        public static int Value => throw new InvalidDataException();
    }

    private sealed class EmptyAttributeData : CustomAttributeData { }

    private sealed class MarkerAttribute(int code) : Attribute
    {
        public int Code => code;
        public string Label { get; set; }
    }

    private class Publisher
    {
        [NonSerialized] public int Transient = 3;

        [Marker(7, Label = "parent")]
        public virtual event Action Changed { add { } remove { } }
    }

    private sealed class Subscriber : Publisher
    {
        public override event Action Changed { add { } remove { } }
    }

    private static void Expect<T>(Action call) where T : Exception
    {
        try { call(); }
        catch (T error) when (error is not TargetInvocationException || error.InnerException is InvalidDataException) { return; }
        throw new Exception("Expected " + typeof(T).Name);
    }

    private static void CheckCompression()
    {
        byte[] data = new byte[32769];
        new Random(41).NextBytes(data);
        using var packed = new MemoryStream();
        for (int start = 0; start < data.Length; start += 16384)
        {
            using var gzip = new GZipStream(packed, CompressionLevel.Fastest, leaveOpen: true);
            gzip.Write(data, start, Math.Min(16384, data.Length - start));
        }
        byte[] Read(byte[] input)
        {
            using var gzip = new GZipStream(new MemoryStream(input), CompressionMode.Decompress);
            using var unpacked = new MemoryStream();
            gzip.CopyTo(unpacked, 1024);
            return unpacked.ToArray();
        }
        byte[] bytes = packed.ToArray();
        Core2026Proof.Check(data.SequenceEqual(Read(bytes)), "concatenated gzip members");
        bytes[^8] ^= 1;
        Expect<InvalidDataException>(() => Read(bytes));
    }

    [GroupProof("runtime")]
    internal static void Run()
    {
        var args = Environment.GetCommandLineArgs();
        CheckArithmetic(args.Length);
        CheckCompression();
        CheckRoots();
        CheckGenericUtilities();
        CheckExceptionDispatch();
        CheckExceptionTrace();
        CheckConstructors();
        CheckResourceStrings();
        var transient = typeof(Publisher).GetField(nameof(Publisher.Transient));
        Core2026Proof.Check(transient.IsDefined(typeof(NonSerializedAttribute), false) &&
            transient.GetCustomAttributesData().Single().AttributeType == typeof(NonSerializedAttribute) &&
            transient.GetCustomAttributes(false).Single() is NonSerializedAttribute, "field metadata from flags");
        var data = new EmptyAttributeData();
        Core2026Proof.Check(data.ConstructorArguments == null && data.NamedArguments == null,
            "base attribute data has no arguments");
        var channel = typeof(Publisher).GetEvent(nameof(Publisher.Changed));
        var child = typeof(Subscriber).GetEvent(nameof(Publisher.Changed));
        var marker = channel.GetCustomAttributesData().Single(x => x.AttributeType == typeof(MarkerAttribute));
        Core2026Proof.Check((int)marker.ConstructorArguments.Single().Value == 7 &&
            (string)marker.NamedArguments.Single().TypedValue.Value == "parent" &&
            channel.IsDefined(typeof(MarkerAttribute), false) && !child.IsDefined(typeof(MarkerAttribute), false) &&
            child.GetCustomAttribute<MarkerAttribute>(true) is { Code: 7, Label: "parent" },
            "event metadata and inherited attributes");
        var literal = "开\0局🃏";
        var copy = new string(literal.ToCharArray());
#if HEARTHPILOT_NATIVE_AOT
        // NativeAOT 的驻留表不会自动登记程序集里的字符串字面量。
        Core2026Proof.Check(ReferenceEquals(string.Intern(literal), literal), "NativeAOT registers UTF-16 literal");
#endif
        Core2026Proof.Check(ReferenceEquals("", string.Empty) && !ReferenceEquals(copy, literal) &&
            ReferenceEquals(string.IsInterned(copy), literal) && ReferenceEquals(string.Intern(copy), literal),
            "interned UTF-16 literal");
        Expect<ArgumentNullException>(() => string.Intern(null));
        Expect<ArgumentNullException>(() => string.IsInterned(null));
        Expect<ArgumentException>(() => typeof(List<>).MakeGenericType(typeof(int), typeof(string)));
        Expect<ArgumentNullException>(() => typeof(List<>).MakeGenericType(new Type[] { null }));
        object stats = new Dictionary<string, Dictionary<string, object>>
        {
            ["turn"] = new() { ["count"] = 2, ["ids"] = new SortedSet<string>(StringComparer.Ordinal) { "b", "a" } }
        };
        Core2026Proof.Check(JsonSerializer.Serialize(stats) == """{"turn":{"count":2,"ids":["a","b"]}}""",
            "boxed JSON collections must keep their concrete shape");
        Core2026Proof.Check(!typeof(Order).IsPrimitive && typeof(int).IsPrimitive &&
            !typeof(List<Order[]>).IsVisible && typeof(List<string>).IsVisible &&
            typeof(List<string>).GetDefaultMembers().Single() is PropertyInfo { Name: "Item" },
            "enum, type visibility and collection indexer metadata");
        var sorted = (SortedSet<string>)typeof(SortedSet<string>).GetConstructor(Type.EmptyTypes)?.Invoke(null);
        Core2026Proof.Check(sorted != null && sorted.Add("b") && sorted.Add("a") && sorted.Min == "a",
            "set constructor and order");
        Core2026Proof.Check(!typeof(string[]).IsDefined(typeof(SerializableAttribute), true) &&
            typeof(string[]).GetCustomAttributes(false).Length == 0 &&
#if HEARTHPILOT_NATIVE_AOT
            // NativeAOT 只保留数组的可序列化标记，特性列表为空。
            (typeof(int[,]).Attributes & TypeAttributes.Serializable) != 0 &&
            typeof(int[,]).GetCustomAttributesData().Count == 0 &&
#else
            typeof(int[,]).GetCustomAttributesData().Single().AttributeType == typeof(SerializableAttribute) &&
#endif
            typeof(string).IsDefined(typeof(SerializableAttribute), false) &&
            typeof(string).GetCustomAttributesData().Count(a => a.AttributeType == typeof(SerializableAttribute)) == 1 &&
            typeof(System.Collections.IDictionary).GetCustomAttribute<DefaultMemberAttribute>()?.MemberName == "Item",
            "array and interface metadata");
        var property = typeof(Fault).GetProperty(nameof(Fault.Value));
        var getter = property.GetMethod;
        Expect<TargetInvocationException>(() => getter.Invoke(null, null));
        Expect<TargetInvocationException>(() => property.GetValue(null));
        Expect<TargetInvocationException>(() => typeof(Fault).GetConstructor(Type.EmptyTypes).Invoke(null));
        Expect<InvalidDataException>(() => getter.Invoke(null, BindingFlags.DoNotWrapExceptions, null, null, null));
        Expect<TargetParameterCountException>(() => getter.Invoke(null, new object[] { 1 }));
        Core2026Proof.Check(args.Length > 0 && !string.IsNullOrEmpty(args[0]), "argument zero names the executable");
        args[0] = "";
        Core2026Proof.Check(!string.IsNullOrEmpty(Environment.GetCommandLineArgs()[0]), "command line array is a copy");

        Func<int> first = () => args.Length;
        Func<int> last = Answer;
        Expect<PlatformNotSupportedException>(() => first.BeginInvoke(null, null));
        Expect<PlatformNotSupportedException>(() => first.EndInvoke(null));
        var pattern = new System.Text.RegularExpressions.Regex(@"^值=(\d+)$", System.Text.RegularExpressions.RegexOptions.Compiled);
        Core2026Proof.Check(pattern.Match("值=19").Groups[1].Value == "19", "compiled regex or interpreter fallback");
        Core2026Proof.Check((first + last).Method.Name == nameof(Answer) &&
            (last + first).Target == first.Target && !(last + first).Method.IsStatic,
            "multicast delegate reports its last method and target");

        const BindingFlags flags = BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        var members = typeof(Registry).GetMember("count*", flags | BindingFlags.IgnoreCase);
        Core2026Proof.Check(members.Length == 2 && members[0] is PropertyInfo && members[1] is FieldInfo &&
            typeof(Registry).GetMember(nameof(Registry.Count), MemberTypes.Field, flags) is FieldInfo[] &&
            typeof(RuntimeProof).GetMember(nameof(Registry), flags).Single().MemberType == MemberTypes.NestedType &&
            typeof(Registry).GetConstructors(flags).Single().IsStatic, "declared static and nested members");

        var fields = typeof(Order).GetFields(BindingFlags.Public | BindingFlags.Static);
        Core2026Proof.Check(fields.Select(f => f.Name).SequenceEqual(new[] { "Last", "Negative", "First" }),
            "reflection preserves declaration order");
        const BindingFlags hidden = BindingFlags.Instance | BindingFlags.NonPublic;
        Core2026Proof.Check(ReferenceEquals(typeof(string).GetField(nameof(string.Empty))?.GetValue(null), string.Empty) &&
            typeof(string).GetField("_stringLength", hidden)?.GetValue(literal) is int length && length == literal.Length &&
            typeof((int, int, int, int)).GetField("Item4")?.GetValue((1, 2, 3, 4)) is 4,
            "string and tuple field metadata");
        var dict = new Dictionary<int, int> { [23] = 47 };
        var entries = (Array)typeof(Dictionary<int, int>).GetField("_entries", hidden)?.GetValue(dict);
        var entry = entries?.GetValue(0);
        Core2026Proof.Check(entry?.GetType().GetField("value")?.GetValue(entry) is 47 &&
            ReferenceEquals(typeof(Dictionary<int, int>.KeyCollection).GetField("_dictionary", hidden)?.GetValue(dict.Keys), dict) &&
            ReferenceEquals(typeof(Dictionary<int, int>.ValueCollection).GetField("_dictionary", hidden)?.GetValue(dict.Values), dict),
            "dictionary entry and view fields");
        Core2026Proof.Check(Enum.GetNames<Order>().SequenceEqual(new[] { "First", "Last", "Negative" }) &&
            Enum.GetValues<Order>().SequenceEqual(new[] { Order.First, Order.Last, Order.Negative }) &&
            !Enum.TryParse<Order>("value__", out _),
            "enum constants use unsigned value order without the instance field");
        Core2026Proof.Check(Enum.GetName(typeof(Order), 2) == "Last" &&
            Enum.GetName(typeof(Order), (short)-1) == "Negative" && Enum.GetName(typeof(Order), uint.MaxValue) == null,
            "numeric enum lookup preserves the input width and signedness");
        var nested = typeof(Container<>.Code);
        Core2026Proof.Check(new Container<int>().GetType().GetGenericTypeDefinition() == typeof(Container<>),
            "constructed container retains its generic definition");
        Core2026Proof.Check(nested.GetEnumNames().SequenceEqual(new[] { "First", "Last", "Negative" }) &&
            nested.GetEnumName((short)-1) == "Negative", "constants in open generic types");
        var pair = MemberTypes.Constructor | MemberTypes.Method;
        Core2026Proof.Check(pair.ToString() == "Constructor, Method" && $"{pair}" == pair.ToString() &&
            $"{(Small)(-11)}" == "-11" && Small.Negative.ToString("X") == "F9", "composite and signed enums");
        CheckHash(Order.Negative, -1);
        CheckHash(Small.Negative, -7);
        CheckHash(Narrow.Negative, -278);
        CheckHash(Unsigned.High, 65432);
        CheckHash(Wide.Negative, ((long)Wide.Negative).GetHashCode());
        CheckHash(Flags64.High, ((ulong)Flags64.High).GetHashCode());
        Console.WriteLine("PASS arithmetic, GC roots, exception traces, event attributes, array constructors, resource strings, command line, multicast delegates and enums");
    }

    private static void CheckResourceStrings()
    {
        var missing = Path.Combine(Path.GetTempPath(), $"HearthPilot-{Guid.NewGuid():N}-未创建.xml");
        try
        {
            File.ReadAllText(missing);
            throw new Exception("Expected a missing file");
        }
        catch (FileNotFoundException error)
        {
            Core2026Proof.Check(error.FileName == missing && error.Message.Contains(missing, StringComparison.Ordinal),
                "file error includes the original path");
        }
        try
        {
            Array.Empty<int>().First();
            throw new Exception("Expected an empty sequence");
        }
        catch (InvalidOperationException error)
        {
            Core2026Proof.Check(!string.IsNullOrEmpty(error.Message) && error.Message != "NoElements",
                "LINQ resolves its own resource strings");
        }
    }

    private static void CheckConstructors()
    {
        var vector = typeof(string[]).GetConstructor([typeof(int)]);
        var jagged = (int[][])typeof(int[][]).GetConstructor([typeof(int), typeof(int)]).Invoke([2, 3]);
        var nested = (int[][][])Activator.CreateInstance(typeof(int[][][]), 2, (short)3);
        Core2026Proof.Check(vector.Invoke([3]) is string[] { Length: 3 } &&
            jagged.Length == 2 && jagged[0].Length == 3 && jagged[1].Length == 3 &&
            !ReferenceEquals(jagged[0], jagged[1]) && nested[1].Length == 3 && nested[1][0] == null,
            "vector and jagged array constructors");
        Expect<MissingMethodException>(() => Activator.CreateInstance(typeof(int[]), 2, 3));
        Expect<OverflowException>(() => vector.Invoke(BindingFlags.DoNotWrapExceptions, null, [-1], null));
        var matrix = (int[,])Activator.CreateInstance(typeof(int[,]), 2, 3);
        Core2026Proof.Check(matrix.GetLength(0) == 2 && matrix.GetLength(1) == 3, "matrix dimensions");
        typeof(int[,]).GetMethod("Set").Invoke(matrix, [0, 1, 9]);
        Core2026Proof.Check(typeof(int[,]).GetMethod("Get").Invoke(matrix, [0, 1]) is 9 &&
            matrix[0, 1] == 9 && matrix[1, 0] == 0, "reflected matrix access");
        var regular = typeof(int[,]).GetConstructor([typeof(int), typeof(int)]);
        Expect<OutOfMemoryException>(() =>
            regular.Invoke(BindingFlags.DoNotWrapExceptions, null, [65536, 65536], null));
        var bounded = typeof(int[,]).GetConstructor([typeof(int), typeof(int), typeof(int), typeof(int)]);
#if HEARTHPILOT_NATIVE_AOT
        // NativeAOT 保留构造签名，但无法创建非零下界数组。
        Expect<PlatformNotSupportedException>(() =>
            bounded.Invoke(BindingFlags.DoNotWrapExceptions, null, [1, 2, -3, 4], null));
#else
        Expect<ArgumentOutOfRangeException>(() =>
            bounded.Invoke(BindingFlags.DoNotWrapExceptions, null, [int.MaxValue, 2, -2, 0], null));
        var shifted = (int[,])bounded.Invoke([1, 2, -3, 4]);
        shifted[2, -1] = 7;
        Core2026Proof.Check(shifted.Length == 8 && shifted.GetLowerBound(0) == 1 &&
            shifted.GetLowerBound(1) == -3 && shifted.GetUpperBound(1) == 0 &&
            shifted[2, -1] == 7 && shifted[1, -1] == 0, "matrix lower bounds and indexing");
#endif
        var element = typeof(JsonElement).GetConstructors(BindingFlags.Instance | BindingFlags.NonPublic).Single();
        using var document = JsonDocument.Parse("123");
        Core2026Proof.Check(((JsonElement)element.Invoke([document, 0])).GetInt32() == 123,
            "JSON document element constructor");
        var json = (JsonObject)typeof(JsonObject).GetConstructor([typeof(JsonNodeOptions?)]).Invoke([null]);
        Core2026Proof.Check(typeof(JsonObject).GetConstructors().Length == 2 && json.Count == 0,
            "JSON object constructors");
    }

    private static void CheckExceptionDispatch()
    {
        var original = new InvalidDataException();
        int handled = 0;
        try
        {
            try { throw original; }
            catch (Exception error) when (ReferenceEquals(error, original)) { handled++; throw; }
            catch (Exception) { throw new Exception("A sibling caught a rethrow"); }
        }
        catch (Exception) when (BrokenFilter()) { throw new Exception("A throwing filter was accepted"); }
        catch (InvalidDataException error)
        {
            Core2026Proof.Check(ReferenceEquals(error, original) && handled == 1,
                "failed filter keeps the original exception");
        }
        Expect<InvalidDataException>(() =>
        {
            try { throw new FormatException(); }
            catch (FormatException) { throw original; }
            catch (InvalidDataException) { throw new Exception("A sibling caught a replacement exception"); }
        });

        static bool BrokenFilter() => throw new InvalidOperationException();
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowWithTrace() => throw new InvalidDataException("trace");

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void CheckExceptionTrace()
    {
        Expect<NullReferenceException>(() => throw null);
        try { ThrowWithTrace(); }
        catch (InvalidDataException error)
        {
            Core2026Proof.Check(error.StackTrace?.Contains(nameof(ThrowWithTrace)) == true &&
                error.StackTrace.Contains(nameof(CheckExceptionTrace)) &&
                error.ToString().Contains(nameof(ThrowWithTrace)), "exception trace includes throw site and caller");
#if !HEARTHPILOT_NATIVE_AOT
            Core2026Proof.Check(error.TargetSite?.Name == nameof(ThrowWithTrace), "exception target site");
#endif
            return;
        }
        throw new Exception("Missing trace exception");
    }

    private static void CheckGenericUtilities()
    {
        var values = new List<int> { 3, 5, 7, 9 };
        var expected = values[new Random(7).Next(values.Count)];
        Core2026Proof.Check(Util.RandomElement(values, new Random(7)) == expected &&
            Util.Choose(values, new Random(7)) == expected, "seeded selection");
        var all = Util.ChooseNElements(values, 5, new Random(7));
        Core2026Proof.Check(all.Order().SequenceEqual(values), "sampling without replacement");
        var sets = Util.GetDiscoverSets(values).Select(set => string.Join(",", set));
        Core2026Proof.Check(sets.SequenceEqual(new[] { "3,5,7", "3,5,9", "3,7,9", "5,7,9" }), "discover combinations");
        int calls = 0;
        var read = Util.Remember(() => ++calls);
        Core2026Proof.Check(read() == 1 && read() == 1 && calls == 1, "memoized delegate");
        var copy = values.ToArray();
        Util.Shuffle(values, new Random(7));
        Util.Shuffle(copy.AsSpan(), new Random(7));
        Core2026Proof.Check(copy.SequenceEqual(values), "list and span shuffle order");
    }

    private static void CheckRoots()
    {
        var table = new ConditionalWeakTable<object, byte[]>();
        var handle = GCHandle.Alloc(new object());
        try
        {
            var thread = new Thread(() =>
            {
                threadRoot = handle.Target;
                table.Add(threadRoot, new byte[] { 17 });
                GC.Collect();
                GC.WaitForPendingFinalizers();
            });
            thread.Start();
            thread.Join();
            GC.Collect();
            Core2026Proof.Check(threadRoot == null && table.TryGetValue(handle.Target, out var bytes) &&
                bytes[0] == 17 && table.Remove(handle.Target), "GC handle keeps its dependent across threads");
        }
        finally { handle.Free(); }
    }

    private static void CheckArithmetic(int n)
    {
        float one = n > 0 ? 1 : 0, zero = one - 1;
        Core2026Proof.Check(one + float.Epsilon == one && 16777216f + one - 16777216f == 0 &&
            16777216d + one - 16777216d == one && one / zero == float.PositiveInfinity &&
            float.IsNaN(one % zero) && (int)(one / zero) == int.MaxValue &&
            BitConverter.SingleToInt32Bits(float.Epsilon) == 1 && BitConverter.DoubleToInt64Bits(double.Epsilon) == 1,
            "floating-point operations round at their declared precision");
    }

    private static int Answer() => 42;

    private static void CheckHash<T>(T value, int expected) where T : struct, Enum =>
        Core2026Proof.Check(value.GetHashCode() == expected && ((object)value).GetHashCode() == expected &&
            EqualityComparer<T>.Default.GetHashCode(value) == expected, "enum hashes match the underlying integer");
}

using System.Reflection;

internal static class RuntimeProof
{
    private enum Order { Last = 2, Negative = -1, First = 0 }
    private enum Small : sbyte { Negative = -7 }
    private enum Narrow : short { Negative = -278 }
    private enum Unsigned : ushort { High = 65432 }
    private enum Wide : long { Negative = -234567899999 }
    private enum Flags64 : ulong { High = 0x735400001fffffff }

    [GroupProof("runtime")]
    internal static void Run()
    {
        var args = Environment.GetCommandLineArgs();
        Core2026Proof.Check(args.Length > 0 && !string.IsNullOrEmpty(args[0]), "argument zero names the executable");
        args[0] = "";
        Core2026Proof.Check(!string.IsNullOrEmpty(Environment.GetCommandLineArgs()[0]), "command line array is a copy");

        Func<int> first = () => args.Length;
        Func<int> last = Answer;
        Core2026Proof.Check((first + last).Method.Name == nameof(Answer) &&
            (last + first).Target == first.Target && !(last + first).Method.IsStatic,
            "multicast delegate reports its last method and target");

        var fields = typeof(Order).GetFields(BindingFlags.Public | BindingFlags.Static);
        Core2026Proof.Check(fields.Select(f => f.Name).SequenceEqual(new[] { "Last", "Negative", "First" }),
            "reflection preserves declaration order");
        Core2026Proof.Check(Enum.GetNames<Order>().SequenceEqual(new[] { "First", "Last", "Negative" }) &&
            Enum.GetValues<Order>().SequenceEqual(new[] { Order.First, Order.Last, Order.Negative }) &&
            !Enum.TryParse<Order>("value__", out _),
            "enum constants use unsigned value order without the instance field");
        Core2026Proof.Check(Enum.GetName(typeof(Order), 2) == "Last" &&
            Enum.GetName(typeof(Order), (short)-1) == "Negative" && Enum.GetName(typeof(Order), uint.MaxValue) == null,
            "numeric enum lookup preserves the input width and signedness");
        CheckHash(Order.Negative, -1);
        CheckHash(Small.Negative, -7);
        CheckHash(Narrow.Negative, -278);
        CheckHash(Unsigned.High, 65432);
        CheckHash(Wide.Negative, ((long)Wide.Negative).GetHashCode());
        CheckHash(Flags64.High, ((ulong)Flags64.High).GetHashCode());
        Console.WriteLine("PASS command line, multicast delegates and enums");
    }

    private static int Answer() => 42;

    private static void CheckHash<T>(T value, int expected) where T : struct, Enum =>
        Core2026Proof.Check(value.GetHashCode() == expected && ((object)value).GetHashCode() == expected &&
            EqualityComparer<T>.Default.GetHashCode(value) == expected, "enum hashes match the underlying integer");
}

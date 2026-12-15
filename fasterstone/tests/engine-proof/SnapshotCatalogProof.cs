using System.Reflection;
using System.Security.Cryptography;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Events;
using SabberStoneCore.Model.Snapshots;

internal static class SnapshotCatalogProof
{
    [GroupProof("snapshot-definitions", ProofKind.Native)]
    internal static void Definitions()
    {
        int count = 0, unimplemented = 0;
        using var catalog = new MemoryStream();
        using var writer = new BinaryWriter(catalog);
        foreach (var original in Cards.All.OrderBy(card => card.Id, StringComparer.Ordinal))
        {
            var encoded = SnapshotCodec.EncodeDefinition(original, detached: true);
            var restored = SnapshotCodec.DecodeDefinition(encoded);
            Core2026Proof.Check(!ReferenceEquals(original, restored) && restored.Id == original.Id &&
                restored.AssetId == original.AssetId && restored.Type == original.Type &&
                restored.Class == original.Class && restored.Cost == original.Cost,
                "detached definition identity " + original.Id);
            Core2026Proof.Check(SnapshotCodec.EncodeDefinition(restored) == encoded,
                "detached definition bytes " + original.Id);
            // 两端都能往返仍可能编码不同。对照脚本只需比较一行，避免写出整库定义。
            writer.Write(original.Id);
            writer.Write(encoded);
            if (!original.Implemented) unimplemented++;
            count++;
        }
        Core2026Proof.Check(count > 0, "empty installed catalog");
        Console.WriteLine($"PASS snapshot definitions: {count} cards, {unimplemented} unimplemented, " +
            Convert.ToHexString(SHA256.HashData(catalog.ToArray())));
    }

    [GroupProof("snapshot-field-metadata", ProofKind.Native)]
    internal static void FieldMetadata()
    {
        var types = (Type[])typeof(SnapshotSchema).GetField("Types", BindingFlags.Static | BindingFlags.NonPublic).GetValue(null);
        int count = 0, transient = 0;
        foreach (var type in types)
        {
            var saved = SnapshotSchema.Fields(type);
            foreach (var field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
#pragma warning disable SYSLIB0050
                bool marked = (field.Attributes & FieldAttributes.NotSerialized) != 0;
#pragma warning restore SYSLIB0050
                int attributes = field.GetCustomAttributesData().Count(a => a.AttributeType == typeof(NonSerializedAttribute));
                Core2026Proof.Check(attributes == (marked ? 1 : 0) && field.IsDefined(typeof(NonSerializedAttribute), false) == marked,
                    "NonSerialized metadata " + type.FullName + "." + field.Name);
                bool excluded = marked || type == typeof(GameEventBus) && field.Name == "<Trace>k__BackingField";
                Core2026Proof.Check(saved.Any(f => f.DeclaringType == type && f.Name == field.Name) == !excluded,
                    "snapshot inclusion " + type.FullName + "." + field.Name);
                if (marked) transient++;
                count++;
            }
        }
        Core2026Proof.Check(transient > 0 && transient < count, "empty snapshot field coverage");
        Console.WriteLine($"PASS snapshot field metadata: {types.Length} types, {count} declared fields, {transient} NonSerialized");
    }
}

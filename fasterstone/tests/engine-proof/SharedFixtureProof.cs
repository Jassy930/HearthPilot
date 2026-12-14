using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;

internal static class SharedFixtureProof
{
    [GroupProof("shared-fixtures")]
    internal static void Run()
    {
        var game = QuestNativeProof.Fixture();
        var card = QuestNativeProof.Add(game.Player2, "CS2_182");
        int matches = 0;
        game.Player2.HandZone.ForEach((item, id) => { if (item.Id == id) ++matches; }, card.Id);
        Core2026Proof.Check(matches == 1, "zone visitor receives the extra argument exactly once per card");
        var state = FairBotState.Create(game, 1, 17, DeckStyle.Control, new FairOptions { MaskOpponentHand = true });
        FairViewHiddenOfferProof.AssertHiddenActors(game, state.FingerprintGame, 2, card.Id);
        var fault = new NativeAdmission.Fault("private", 1, 2, card.Id, "hidden");
        Core2026Proof.Check(fault.SourceCard == "" && fault.Entity == card.Id, "fault must not infer a card");

        var shop = LocalShop.Default;
        using (new CosmeticsFixture(coins: true))
            Core2026Proof.Check(LocalShop.Default.Product("coin-3").Price == 800, "fixture coin price");
        Core2026Proof.Check(ReferenceEquals(LocalShop.Default, shop), "restore the original shop");

        var root = Directory.CreateTempSubdirectory().FullName;
        try
        {
            File.WriteAllText(Path.Combine(root, "one.txt"), "A_1 B_2");
            Core2026Proof.Check(StandardBatchData.Load(root)["one"].SequenceEqual(new[] { "A_1", "B_2" }), "batch ids");
            foreach (var bad in new[] { "A_1", "", "1_bad" })
            {
                File.WriteAllText(Path.Combine(root, "two.txt"), bad);
                try { StandardBatchData.Load(root); }
                catch (InvalidOperationException) { continue; }
                throw new Exception("Invalid batch accepted: " + bad);
            }
            string path = Path.Combine(root, "profile.xml");
            var options = new ProfileOptions { AllCards = true };
            using (var created = new LocalProfile(path, options))
                created.PersistNewProfile(options);
            using var profile = new LocalProfile(path, options);
            var deck = StandardDeckFixture.Deck(profile, "HERO_08");
            Core2026Proof.Check(deck.Count == 30 && deck.GroupBy(id => id).All(g => g.Count() <= profile.Collection[g.Key]),
                "standard deck uses owned cards");
        }
        finally { Directory.Delete(root, true); }
        Core2026Proof.Check(RepoRoot.Find("tests/engine-proof") != null, "locate proof sources");
        Console.WriteLine("PASS shared fixtures");
    }

    private static int Length(string value) => Math.Abs(value.Length);

    internal static void CheckIl(string path)
    {
        using var file = File.OpenRead(path);
        using var pe = new PEReader(file);
        var reader = pe.GetMetadataReader();
        var type = reader.TypeDefinitions.Select(reader.GetTypeDefinition)
            .Single(t => reader.GetString(t.Name) == nameof(SharedFixtureProof));
        var method = type.GetMethods().Select(reader.GetMethodDefinition)
            .Single(m => reader.GetString(m.Name) == nameof(Length));
        var body = pe.GetMethodBody(method.RelativeVirtualAddress);
        Core2026Proof.Check(IlCalls.Calls(body.GetILBytes(), reader).SequenceEqual(new[] { "String.get_Length", "Math.Abs" }),
            "read callvirt and call from reference IL");
        Console.WriteLine("PASS IL call targets");
    }
}

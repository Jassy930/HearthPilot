using SabberStoneCore.CardSets.Client;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using static Core2026Proof;

internal static class CorruptedSpiritsProof
{
    [GroupProof("corrupted-spirits")]
    internal static void Run()
    {
        const string id = "DMF_186a";
        var filter = OfflinePoolFilter.Random(type: CardType.MINION, minCost: 7, maxCost: 7);
        foreach (var hero in new[] { CardClass.PALADIN, CardClass.PRIEST })
        {
            var game = hero == CardClass.PALADIN ? KnownMetaProofFixture.BlackEmpireGame(hero) : ImbueProof.Make(hero);
            var player = game.Player1;
            if (hero == CardClass.PALADIN)
            {
                var held = Add(player, "BE_EVENT_104");
                Play(game, player, "CS2_182");
                game.SetRandomSeed(12);
                PlayEntity(game, player, held);
                Core2026Proof.Check(player.Choice?.Choices.Any(e => game.IdEntityDic[e].Card.Id == id) == true,
                    "The First Corrupted must offer Auspicious Spirits for seed 12.");
                CthunRulesProof.Pick(game, id);
            }
            else Add(player, id);

            var spell = player.HandZone.Single();
            Core2026Proof.Check(spell.Card.Id == id && spell.Card.AssetId == 61668 && spell.Card.Class == CardClass.PRIEST,
                "The generated spell must retain its printed identity.");
            var pool = OfflineCardPools.Candidates(game, hero, filter, spell.Card.AssetId, PoolDestination.Summon);
            Core2026Proof.Check(pool.Count >= 3, "Expected an admitted 7-Cost summon pool.");
            game.SetRandomSeed(1);
            var random = game.Random.Clone();
            var expected = pool[random.Next(pool.Count)];
            PoolPilotProof.Resume(game, g => PlayEntity(g, g.Player1, g.IdEntityDic[spell.Id]));
            var child = BEPoolProof.Children(player, spell).Single();
            Core2026Proof.Check(child.Card.Id == expected.Id && child.Card.Cost == 7 && child.Card[(GameTag)2247] == 0 &&
                game.Random.CaptureState().Equals(random.CaptureState()), "Expected exactly one legal random summon.");

            BEPoolProof.Location(player);
            while (!player.BoardZone.IsFull) Summon(player, "CS2_182");
            var slots = player.BoardZone.Slots.Select(c => c.Id).ToArray();
            var before = game.Random.CaptureState();
            var full = Play(game, player, id);
            Core2026Proof.Check(player.BoardZone.Slots.Select(c => c.Id).SequenceEqual(slots) &&
                BEPoolProof.Children(player, full).Length == 0 && game.Random.CaptureState().Equals(before),
                "A full board including a location must skip the random draw and summon.");
        }
        var recipe = OfflinePoolDeclarations.Cards.Single(d => d.CardId == id).Pools.Single();
        Core2026Proof.Check(recipe.Filter == filter && recipe.Destination == PoolDestination.Summon &&
            recipe.ClassDomain.SequenceEqual(new[] { "PRIEST" }), "Wrong Corrupted summon declaration.");
        Console.WriteLine("PASS DMF_186a: Paladin Discover, Priest, summon RNG, snapshot and full board");
    }
}

using SabberStoneCore.Enums;
using static Core2026Proof;

internal static class CorruptedSecretProof
{
    [GroupProof("corrupted-secret")]
    internal static void Run()
    {
        foreach (var hero in new[] { CardClass.PALADIN, CardClass.MAGE, CardClass.DRUID })
        {
            var game = ImbueProof.Make(hero);
            var player = game.CurrentPlayer;
            Play(game, player, "DMF_105t");
            for (int i = 0; i < 2; i++)
            {
                var options = player.Choice.Choices.Select(id => game.IdEntityDic[id]).ToArray();
                Core2026Proof.Check(options.Length is > 0 and <= 3 && options.All(c => c.Card.IsSecret) &&
                    options.Select(c => c.Card.Id).Distinct().Count() == options.Length, "Expected distinct Secret choices.");
                if (hero == CardClass.DRUID)
                    Core2026Proof.Check(options.All(c => c.Card.Class == CardClass.MAGE), "Empty class pool should use the source class.");
                var selected = options.First(c => !player.SecretZone.Any(s => s.Card.Id == c.Card.Id));
                PoolPilotProof.Resume(game, g => CoreCostProof.Answer(g, selected.Id));
                Core2026Proof.Check(player.SecretZone.Count == i + 1 && player.SecretZone.Any(s => s.Card.Id == selected.Card.Id),
                    "The selected Secret should cast before the next discovery.");
            }
            Core2026Proof.Check(player.Choice == null && player.HandZone.Count == 0 && game.HistoryFacts.Query.Discoveries().Count() == 2,
                "Corrupted Ring Toss must finish both discoveries without adding a hand card.");
        }
        Console.WriteLine("PASS DMF_105t: two Secret choices, casts, empty class fallback and snapshot continuation");
    }
}

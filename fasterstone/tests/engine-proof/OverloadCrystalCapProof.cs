using SabberStoneCore.Enums;

internal static class OverloadCrystalCapProof
{
    [GroupProof("overload-crystal-cap")]
    internal static void Run()
    {
        VerifyTurnStart(overloadOwed: 4, expectedLocked: 3);
        VerifyTurnStart(overloadOwed: 2, expectedLocked: 2);
        Console.WriteLine("PASS Overload locks at most the available Mana Crystals");
    }

    private static void VerifyTurnStart(int overloadOwed, int expectedLocked)
    {
        var game = HistoryFactsProof.Fixture();
        var player = game.Player1;
        player[GameTag.MAXRESOURCES] = 10;
        player.BaseMana = 2;
        player.OverloadOwed = overloadOwed;
        game.CurrentPlayer = player;

        game.MainRessources();

        Core2026Proof.Check(player.BaseMana == 3 && player.OverloadOwed == 0,
            "turn start must add a Mana Crystal and clear owed Overload");
        Core2026Proof.Check(player.OverloadLocked == expectedLocked && player.RemainingMana == 3 - expectedLocked,
            $"Overload {overloadOwed} on three crystals locked {player.OverloadLocked} and left {player.RemainingMana} Mana");
    }
}

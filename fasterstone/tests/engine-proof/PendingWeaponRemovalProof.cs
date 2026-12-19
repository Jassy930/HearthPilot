using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

internal static class PendingWeaponRemovalProof
{
    [GroupProof("pending-weapon-removal")]
    internal static void Run()
    {
        var game = HistoryFactsProof.Fixture();
        var player = game.Player1;
        var oldWeapon = (Weapon)Entity.FromCard(player, Cards.FromId("CS2_106"));
        player.Hero.AddWeapon(oldWeapon);
        oldWeapon.ToBeDestroyed = true;
        var newWeapon = (Weapon)Entity.FromCard(player, Cards.FromId("CS2_106"));
        player.Hero.AddWeapon(newWeapon);
        game.DeathProcessingAndAuraUpdate();
        Core2026Proof.Check(player.Hero.Weapon == newWeapon && oldWeapon.Zone == player.GraveyardZone,
            "pending removal must leave the replacement weapon equipped");

        newWeapon.ToBeDestroyed = true;
        game.DeathProcessingAndAuraUpdate();
        Core2026Proof.Check(player.Hero.Weapon == null && newWeapon.Zone == player.GraveyardZone,
            "pending removal must remove the marked weapon when it is still equipped");
        Console.WriteLine("PASS pending weapon removal follows the marked entity");
    }
}

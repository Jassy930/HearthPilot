using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

internal static class WeaponDeathrattleTagProof
{
    [GroupProof("weapon-deathrattle-tag")]
    internal static void Run()
    {
        var player = HistoryFactsProof.Fixture().Player1;
        var weapon = (Weapon)Entity.FromCard(player, Cards.FromId("CS2_106"));
        Core2026Proof.Check(!weapon.HasDeathrattle, "plain weapon starts without Deathrattle");
        weapon.HasDeathrattle = true;
        Core2026Proof.Check(weapon.HasDeathrattle, "weapon must report Deathrattle granted to the entity");

        var native = (Weapon)Entity.FromCard(player, Cards.FromId("FP1_021"));
        Core2026Proof.Check(native.HasDeathrattle, "Death's Bite starts with its printed Deathrattle");
        native.HasDeathrattle = false;
        Core2026Proof.Check(!native.HasDeathrattle, "explicit entity tag must suppress printed Deathrattle");
        Console.WriteLine("PASS weapon Deathrattle uses the entity tag when present");
    }
}

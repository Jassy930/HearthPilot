using SabberStoneCore.Model;
using static Core2026Proof;

internal static class LegacySpellProof
{
    [GroupProof("legacy-spell-targets")]
    internal static void BoardTargets()
    {
        var failures = new List<string>();
        foreach (string id in new[] { "LOE_113", "TRL_249", "LOOT_364" })
        foreach (bool second in new[] { false, true })
        try
        {
            var cls = Cards.FromId(id).Class;
            var game = HeraldProof.New(cls, 31, cls);
            if (second) End(game);
            var owner = game.CurrentPlayer;
            Summon(owner, "CS2_182");
            Summon(owner, "EX1_506");
            Summon(owner.Opponent, "CS2_182");
            Summon(owner.Opponent, "EX1_506");
            if (id == "LOOT_364") owner.Hero.Armor = 3;
            PoolPilotProof.Resume(game, branch =>
            {
                var p = branch.CurrentPlayer;
                var ally = p.BoardZone[0];
                var murloc = p.BoardZone[1];
                var enemy = p.Opponent.BoardZone[0];
                var other = p.Opponent.BoardZone[1];
                var spell = Add(p, id);
                if (id == "LOE_113") Core2026Proof.Check(spell.Cost == 6, "only the friendly Murloc discounts Everyfin");
                PlayEntity(branch, p, spell, id == "TRL_249" ? murloc : null);
                if (id == "LOOT_364")
                {
                    Core2026Proof.Check(p.Hero.Armor == 0 && ally.Damage == 3 && enemy.Damage == 3 &&
                        murloc.Zone == p.GraveyardZone && other.Zone == p.Opponent.GraveyardZone,
                        "Reckless Flurry spends Armor and hits both boards");
                    return;
                }
                int gain = id == "LOE_113" ? 2 : 1;
                Core2026Proof.Check(ally.AttackDamage == 4 + gain && ally.Health == 5 + gain &&
                    enemy.AttackDamage == 4 && enemy.Health == 5 && other.AttackDamage == 2 && other.Health == 1,
                    id + " buffs friendly minions only");
                Core2026Proof.Check(id == "LOE_113" ? murloc.AttackDamage == 4 && murloc.Health == 3 :
                    murloc.Zone == p.GraveyardZone && murloc.AttackDamage == 2, id + " friendly Murloc outcome");
            });
        }
        catch (Exception e) { failures.Add($"{id} second={second}: {e.Message}"); }
        Core2026Proof.Check(failures.Count == 0, string.Join("\n", failures));
        Console.WriteLine("PASS legacy spell targets: friendly buffs and two-sided damage, both seats, clone/snapshot");
    }
}

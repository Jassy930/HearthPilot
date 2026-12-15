using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class LegacySpellDamageProof
{
    [GroupProof("legacy-spell-damage")]
    internal static void Run()
    {
        // The two Spellstone families include the tiers that already scaled correctly.
        var spells = new (string Id, int Damage)[] {
            ("BRM_011", 2), ("LOOT_060", 8), ("BOT_246", 1), ("DAL_009", 1),
            ("CFM_690", 2), ("DAL_716", 4), ("EX1_124", 2), ("EX1_137", 2),
            ("EX1_320", 2), ("EX1_596", 2), ("GVG_019", 5),
            ("LOOT_043", 3), ("LOOT_043t2", 5), ("LOOT_043t3", 7),
            ("LOOT_051", 2), ("LOOT_051t1", 4), ("LOOT_051t2", 6), ("EX1_578", 4),
            ("KAR_076", 5), ("TRL_313", 4), ("DAL_371", 4), ("EX1_624", 5),
            ("EX1_607", 1), ("LOOT_285t2", 5)
        };
        var failures = new List<string>();
        int cases = 0;
        foreach (var (id, damage) in spells)
        foreach (bool second in new[] { false, true })
        foreach (bool combo in id is "CFM_690" or "EX1_124" or "EX1_137" ? new[] { false, true } : new[] { false })
        foreach (var (bonus, multiplier) in new[] { (0, 1), (1, 1), (1, 2) })
        {
            try { Cast(id, combo && id == "EX1_124" ? 4 : damage, second, combo, bonus, multiplier); }
            catch (Exception e) { failures.Add($"{id} second={second} combo={combo} +{bonus} x{multiplier}: {e.Message}"); }
            cases++;
        }
        Core2026Proof.Check(failures.Count == 0, string.Join("\n", failures));
        FriendlyDemons();
        Console.WriteLine($"PASS legacy spell damage: {spells.Length} spells, {cases} cases, both seats, clone/snapshot");
    }

    private static void Cast(string id, int damage, bool second, bool combo, int bonus, int multiplier)
    {
        var cls = Cards.FromId(id).Class;
        var game = HeraldProof.New(cls, 73, cls);
        if (second) End(game);
        var p = game.CurrentPlayer;
        p.Hero.Damage = 20;
        if (bonus != 0) Summon(p, "CS2_197");
        if (multiplier == 2) Summon(p, "EX1_350");
        if (combo) Play(game, p, "GAME_005");
        if (id == "EX1_578") Play(game, p, "EX1_570");
        if (id == "BRM_011") p.OverloadLocked = p.OverloadOwed = 1;
        var victim = Summon(p.Opponent, "CS2_182");
        victim.BaseHealth = 40;
        var spell = Add(p, id);
        PoolPilotProof.Resume(game, branch =>
        {
            var actor = branch.CurrentPlayer;
            var target = (Minion)branch.IdEntityDic[victim.Id];
            var held = branch.IdEntityDic[spell.Id];
            PlayEntity(branch, actor, held, id is "BOT_246" or "DAL_009" or "EX1_137" ? null : target);
            int actual = id == "EX1_137" ? actor.Opponent.Hero.Damage : target.Damage;
            int expected = (damage + bonus) * multiplier;
            Core2026Proof.Check(actual == expected, $"expected {expected} damage, got {actual}");
            if (id == "BRM_011") Core2026Proof.Check(actor.OverloadLocked == 0 && actor.OverloadOwed == 0, "unlock both turns");
            if (id == "LOOT_060") Core2026Proof.Check(actor.OverloadOwed == 3, "Overload remains 3");
            if (id == "BOT_246") Core2026Proof.Check(actor.OverloadOwed == 2, "Overload remains 2");
            if (id == "LOOT_285t2") Core2026Proof.Check(actor.Hero.Armor == 5, "Armor remains 5");
            if (id == "CFM_690") Core2026Proof.Check(actor.JadeGolem == (combo ? 1 : 0), "only Combo summons a Jade Golem");
            if (id == "EX1_607") Core2026Proof.Check(target.AttackDamage == 6, "Attack buff remains +2");
            if (id == "EX1_624") Core2026Proof.Check(actor.Hero.Damage == 20 - 5 * multiplier, "only Velen doubles healing");
            if (id.StartsWith("LOOT_043") && multiplier == 1)
                Core2026Proof.Check(actor.Hero.Damage == 20 - expected, "Lifesteal uses damage dealt");
        });
    }

    [GroupProof("imp-losion")]
    internal static void ImpLosion()
    {
        var failures = new List<string>();
        foreach (bool second in new[] { false, true })
        foreach (bool shield in new[] { false, true })
        foreach (bool velen in new[] { false, true })
        foreach (bool power in new[] { false, true })
        {
            var game = HeraldProof.New(CardClass.WARLOCK, 37, CardClass.WARLOCK);
            if (second) End(game);
            var owner = game.CurrentPlayer;
            if (velen) Summon(owner, "EX1_350");
            if (power) Summon(owner, "CS2_197");
            Summon(owner.Opponent, "EX1_350");
            var victim = Summon(owner.Opponent, second ? "CS2_171" : "CS2_200");
            victim.HasDivineShield = shield;
            var spell = Add(owner, "GVG_045");
            PoolPilotProof.Resume(game, branch =>
            {
                var p = branch.CurrentPlayer;
                var body = (Minion)branch.IdEntityDic[victim.Id];
                int free = p.BoardZone.FreeSpace;
                int roll = branch.Random.Clone().Next(2, 5);
                int damage = shield ? 0 : (roll + (power ? 1 : 0)) * (velen ? 2 : 1);
                PlayEntity(branch, p, branch.IdEntityDic[spell.Id], body);
                int imps = p.BoardZone.Count(m => m.Card.Id == "GVG_045t");
                if (body.HasDivineShield || body.Damage != damage || imps != Math.Min(free, damage))
                    failures.Add($"second={second} shield={shield} Velen={velen} power={power} damage={body.Damage}/{damage} imps={imps}/{Math.Min(free, damage)}");
            });
        }
        Core2026Proof.Check(failures.Count == 0, string.Join("\n", failures.Distinct()));
        Console.WriteLine("PASS Imp-losion: dealt damage, shield, overkill, board space, both seats, clone/load");
    }

    private static void FriendlyDemons()
    {
        foreach (var (id, gain) in new[] { ("EX1_596", 2), ("GVG_019", 5) })
        {
            var game = HeraldProof.New(CardClass.WARLOCK);
            var p = game.Player1;
            Summon(p, "CS2_197");
            var demon = Summon(p, "EX1_301");
            Play(game, p, id, demon);
            Core2026Proof.Check(demon.Damage == 0 && demon.AttackDamage == 3 + gain && demon.Health == 5 + gain,
                id + " gives a friendly Demon the printed buff without Spell Damage");
        }
    }
}

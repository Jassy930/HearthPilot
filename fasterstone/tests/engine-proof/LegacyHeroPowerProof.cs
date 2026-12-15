using SabberStoneCore.Enums;
using static Core2026Proof;

internal static class LegacyHeroPowerProof
{
    [GroupProof("legacy-power-multipliers")]
    internal static void Run()
    {
        var failures = new List<string>();
        foreach (var cls in new[] { CardClass.MAGE, CardClass.HUNTER, CardClass.PRIEST })
        foreach (bool second in new[] { false, true })
        foreach (bool velen in new[] { false, true })
        foreach (bool automaton in new[] { false, true })
        foreach (bool atiesh in new[] { false, true })
        {
            try { Cast(cls, second, velen, automaton, atiesh); }
            catch (Exception e)
            {
                failures.Add($"{cls} second={second} Velen={velen} Automaton={automaton} Atiesh={atiesh}: {e.Message}");
            }
        }
        Core2026Proof.Check(failures.Count == 0, string.Join("\n", failures));
        Console.WriteLine("PASS hero power multipliers: Fireblast, Steady Shot, Lesser Heal, spell control, both seats, clone/snapshot");
    }

    private static void Cast(CardClass cls, bool second, bool velen, bool automaton, bool atiesh)
    {
        var game = HeraldProof.New(cls, 41, cls);
        if (second) End(game);
        var p = game.CurrentPlayer;
        Summon(p.Opponent, "EX1_350");
        Summon(p.Opponent, "GIL_646");
        Summon(p, "CS2_197");
        if (velen) Summon(p, "EX1_350");
        if (automaton) Summon(p, "GIL_646");
        if (atiesh) Play(game, p, "TIME_890t");
        p.UsedMana = 0;
        p.Hero.Damage = 20;
        if (second) p.Hero.HeroPowerDamage = 1;
        PoolPilotProof.Resume(game, branch =>
        {
            var owner = branch.CurrentPlayer;
            var hero = owner.Hero;
            var enemy = owner.Opponent.Hero;
            B15HeroPowersProof.Use(branch, hero.HeroPower,
                cls == CardClass.PRIEST ? hero : cls == CardClass.MAGE ? enemy : null);
            int actual = cls == CardClass.PRIEST ? 20 - hero.Damage : enemy.Damage;
            int amount = cls == CardClass.PRIEST ? 2 : (cls == CardClass.MAGE ? 1 : 2) + (second ? 1 : 0);
            int expected = amount * (velen ? 2 : 1) * (automaton ? 2 : 1);
            Core2026Proof.Check(actual == expected, $"power expected {expected}, got {actual}");

            hero.Damage = 25;
            int before = enemy.Damage;
            Play(branch, owner, "EX1_624", enemy);
            int factor = (velen ? 2 : 1) * (atiesh ? 2 : 1);
            Core2026Proof.Check(enemy.Damage - before == 6 * factor && 25 - hero.Damage == 5 * factor,
                "Holy Fire uses only spell modifiers and excludes Spell Damage from healing");
        });
    }
}

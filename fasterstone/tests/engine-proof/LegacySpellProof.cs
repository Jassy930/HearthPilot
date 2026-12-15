using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using static Core2026Proof;

internal static class LegacySpellProof
{
    [GroupProof("ancestors-call")]
    internal static void AncestorsCall()
    {
        foreach (bool second in new[] { false, true })
        foreach (int own in new[] { 0, 1, 3 })
        foreach (int enemy in new[] { 1, 0, 3 })
        foreach (int full in new[] { 0, 1, 2, 3 })
        {
            var g = CorpseProof.NewGame(CardClass.SHAMAN, enabled: false);
            if (second) End(g);
            foreach (var p in new[] { g.CurrentPlayer, g.CurrentOpponent })
            {
                PoolPilotProof.EmptyHand(p);
                Add(p, "CS2_008");
                for (int i = 0; i < (p == g.CurrentPlayer ? own : enemy); ++i) Add(p, "CS2_182");
                if ((full & (p == g.CurrentPlayer ? 1 : 2)) != 0)
                    while (!p.BoardZone.IsFull) Summon(p, "CS2_231");
            }
            PoolPilotProof.Resume(g, branch =>
            {
                var caster = branch.CurrentPlayer;
                var rng = branch.Random.Clone();
                var summoned = new List<int>();
                foreach (var p in new[] { caster, caster.Opponent })
                {
                    var minions = p.HandZone.Where(c => c.Card.Id == "CS2_182").ToArray();
                    if (minions.Length == 0) continue;
                    var pick = minions[minions.Length == 1 ? 0 : rng.Next(minions.Length)];
                    if (!p.BoardZone.IsFull) summoned.Add(pick.Id);
                }
                Play(branch, caster, "GVG_029");
                string label = $"Ancestor's Call P{caster.PlayerId} {own}/{enemy} full={full}";
                foreach (var p in new[] { caster, caster.Opponent })
                {
                    var board = p.BoardZone.Where(m => m.Card.Id == "CS2_182").ToArray();
                    Core2026Proof.Check(board.All(m => summoned.Contains(m.Id) && m.Controller == p) &&
                        board.Length + p.HandZone.Count == 1 + (p == caster ? own : enemy) &&
                        p.HandZone.All(c => !summoned.Contains(c.Id)), label + " transfer the selected minion only");
                }
                Core2026Proof.Check(branch.Random.CaptureState().Equals(rng.CaptureState()), label + " per-hand RNG");
            });
        }
        Console.WriteLine("PASS Ancestor's Call: both seats, zero, one and three minions, either board full");
    }

    [GroupProof("raiding-party")]
    internal static void RaidingParty()
    {
        foreach (bool second in new[] { false, true })
        foreach (bool combo in new[] { true, false })
        foreach (int pirates in new[] { 0, 1, 2, 3 })
        foreach (int weapons in new[] { 1, 0, 2 })
        {
            var g = CorpseProof.NewGame(CardClass.ROGUE, enabled: false);
            if (second) End(g);
            var p = g.CurrentPlayer;
            PoolPilotProof.EmptyHand(p);
            VhWindowEventsProof.Deck(p, Enumerable.Repeat("NEW1_018", pirates)
                .Concat(Enumerable.Repeat("CS2_080", weapons)).Append("CS2_008").ToArray());
            if (combo) Play(g, p, "GAME_005");
            PoolPilotProof.Resume(g, branch =>
            {
                var owner = branch.CurrentPlayer;
                var before = owner.DeckZone.ToArray();
                var rng = branch.Random.Clone();
                var options = before.Take(pirates).ToArray();
                var expected = (pirates > 2 ? options.ChooseNElements(2, rng) : options).ToList();
                if (combo && weapons > 0) expected.Add(before[pirates + (weapons == 1 ? 0 : rng.Next(weapons))]);
                int draws = owner.NumCardsDrawnThisTurn;
                var spell = Play(branch, owner, "TRL_124");
                string label = $"Raiding Party P{owner.PlayerId} combo={combo} pirates={pirates} weapons={weapons}";
                Core2026Proof.Check(owner.HandZone.SequenceEqual(expected) && owner.DeckZone.SequenceEqual(before.Where(c => !expected.Contains(c))) &&
                    owner.NumCardsDrawnThisTurn == draws + expected.Count, label + " independent draws in order");
                Core2026Proof.Check(branch.Random.CaptureState().Equals(rng.CaptureState()) &&
                    branch.HistoryFacts.Query.Combos().Count(f => f.CardEntityId == spell.Id) == (combo ? 1 : 0),
                    label + " RNG and Combo fact");
            });
        }
        Console.WriteLine("PASS Raiding Party: both seats, Combo and ordinary cast, zero to three Pirates and zero to two weapons");
    }

    [GroupProof("sabotage")]
    internal static void Sabotage()
    {
        foreach (bool second in new[] { false, true })
        foreach (bool combo in new[] { true, false })
        foreach (bool equipped in new[] { true, false })
        foreach (int count in new[] { 0, 1, 3 })
        {
            var g = CorpseProof.NewGame(CardClass.ROGUE, enabled: false);
            if (second) End(g);
            var p = g.CurrentPlayer;
            Play(g, p, "CS2_080");
            End(g);
            if (equipped) Play(g, p.Opponent, "CS2_080");
            End(g);
            Summon(p, "CS2_231");
            for (int i = 0; i < count; i++) Summon(p.Opponent, "CS2_182");
            if (combo) Play(g, p, "GAME_005");
            PoolPilotProof.Resume(g, branch =>
            {
                var owner = branch.CurrentPlayer;
                var enemy = owner.Opponent;
                var rng = branch.Random.Clone();
                var victim = count == 0 ? null : enemy.BoardZone[count == 1 ? 0 : rng.Next(count)];
                var weapon = enemy.Hero.Weapon;
                var spell = Play(branch, owner, "GVG_047");
                string label = $"Sabotage P{owner.PlayerId} combo={combo} equipped={equipped} minions={count}";
                Core2026Proof.Check(enemy.Hero.Weapon == (combo ? null : weapon) &&
                    (!combo || !equipped || weapon.Zone == enemy.GraveyardZone) &&
                    owner.Hero.Weapon != null && owner.BoardZone.Count == 1, label + " independent Combo");
                Core2026Proof.Check(enemy.BoardZone.Count == Math.Max(0, count - 1) &&
                    (victim == null || victim.Zone == enemy.GraveyardZone) && branch.Random.CaptureState().Equals(rng.CaptureState()) &&
                    branch.HistoryFacts.Query.Combos().Count(f => f.CardEntityId == spell.Id) == (combo ? 1 : 0),
                    label + " random target and Combo fact");
            });
        }
        Console.WriteLine("PASS Sabotage: both seats, Combo and ordinary cast, zero, one and three candidates");
    }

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

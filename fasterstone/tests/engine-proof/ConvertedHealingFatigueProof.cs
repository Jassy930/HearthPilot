using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;

internal static class ConvertedHealingFatigueProof
{
    [GroupProof("converted-healing-fatigue")]
    internal static void Run()
    {
        foreach (bool history in new[] { false, true })
        foreach (bool ruby in new[] { true, false })
        foreach (bool priorDraw in new[] { false, true })
        {
            var game = HeroDivineShieldProof.NewGame(history); var p = game.Player1;
            foreach (var card in p.DeckZone.ToArray()) p.SetasideZone.Add(p.DeckZone.Remove(card));
            if (priorDraw) Generic.Draw(p);
            Play(game, p, "BE_000");
            if (ruby) LocationProofs.Use(LocationProofs.Play(p, "CATA_301"));
            else Summon(p, "EX1_591"); // Auchenai Soulpriest's persistent conversion.
            var target = Summon(p.Opponent, "CS2_182"); target.AttackDamage = 0;
            p.Hero.Damage = 5; p.Opponent.Hero.Damage = 5;
            p.Hero.Weapon.AttackDamage = 2; p.Hero.IsExhausted = false;
            Core2026Proof.Check(game.Process(HeroAttackTask.Any(p, target)), "converted Lightcaller attack accepted");
            Core2026Proof.Check(p.Hero.Damage == 7, $"Lightcaller converts two healing into two self-damage: got {p.Hero.Damage}");
            p.Hero.RemoveWeapon();
            int before = p.Hero.Damage;
            Generic.Draw(p);
            int expected = priorDraw ? 2 : 1;
            Core2026Proof.Check(p.Hero.Damage - before == expected,
                $"converted heal must not advance fatigue: expected next draw {expected}, got {p.Hero.Damage - before} (history={history}, Ruby={ruby})");
            Core2026Proof.Check(p.Hero.Fatigue == expected, "only empty-deck draws advance fatigue counter");
        }
        foreach (bool history in new[] { false, true })
        foreach (string sourceCard in new[] { "HERO", "CS1_130", "CS2_231" })
        {
            var game = HeroDivineShieldProof.NewGame(history); var p = game.Player1;
            IPlayable source = sourceCard == "HERO" ? p.Hero
                : sourceCard == "CS1_130" ? Add(p, sourceCard) : Summon(p, sourceCard);
            p.RestoreToDamage = true;
            p.Hero.TakeHeal(source, 2);
            Core2026Proof.Check(p.Hero.Damage == 2 && p.Hero.Fatigue == 0, "converted healing never writes fatigue, regardless of source");
            p.Hero.TakeDamage(p.Hero, 3);
            Core2026Proof.Check(p.Hero.Damage == 5 && p.Hero.Fatigue == 0, "ordinary hero self-damage never writes fatigue");
            foreach (var card in p.DeckZone.ToArray()) p.SetasideZone.Add(p.DeckZone.Remove(card));
            p.Hero.IsImmune = true; Generic.Draw(p);
            Core2026Proof.Check(p.Hero.Damage == 5 && p.Hero.Fatigue == 1, "prevented fatigue still advances draw counter");
            p.Hero.IsImmune = false; Generic.Draw(p);
            Core2026Proof.Check(p.Hero.Damage == 7 && p.Hero.Fatigue == 2, "second draw deals two after prevented first fatigue");
        }
        foreach (bool history in new[] { false, true })
        foreach (int seat in new[] { 1, 2 })
        {
            foreach (var id in new[] { "CORE_BT_921", "RLK_067", "BE_000", "TIME_020t1", "CATA_530" })
                EmptyDeck(history, seat, id);
            OtherSources(history, seat);
        }
        Console.WriteLine("PASS converted healing/fatigue: Lightcaller + Ruby/Auchenai, hero/weapon Lifesteal, redirected fatigue, both seats, history on/off");
    }

    private static void EmptyDeck(bool history, int seat, string id)
    {
        var game = HistoryFactsProof.Fixture(history);
        if (seat == 2) End(game);
        var p = game.CurrentPlayer;
        Play(game, p, id);
        if (id != "CATA_530") End(game);
        VhWindowEventsProof.Deck(p);
        p.Hero.Damage = 4;
        int heals = 0;
        game.TriggerManager.HealTrigger += _ => heals++;
        Generic.Draw(p);
        Core2026Proof.Check(p.Hero.HasLifeSteal && p.Hero.Fatigue == 1 && p.Hero.Damage == 5 && heals == 0,
            $"{id}: ordinary fatigue must not heal (damage={p.Hero.Damage}, heals={heals})");
        var source = Summon(p, "BE_859");
        source.AttackDamage = InfinityRules.Value;
        p.Hero.TakeDamageTrigger += _ => Core2026Proof.Check(p.Hero.Fatigue <= 7, "fatigue survived lethal through Lifesteal");
        Kill(game, source);
        Core2026Proof.Check(p.Hero.IsDead && p.Hero.Damage == 32 && p.Hero.Fatigue == 7 && heals == 0 &&
            game.HistoryFacts.Query.Damage().Count(f => f.Cause == HistoryDamageCause.Fatigue) == 7,
            $"{id}: all seven fatigue hits must resolve without Lifesteal");
    }

    private static void OtherSources(bool history, int seat)
    {
        var game = HistoryFactsProof.Fixture(history);
        if (seat == 2) End(game);
        var p = game.CurrentPlayer;
        Play(game, p, "CORE_BT_921");
        p.Hero.Damage = 10;
        End(game);
        Play(game, p.Opponent, "BE_227");
        Play(game, p.Opponent, "CORE_RLK_087");
        End(game);
        Core2026Proof.Check(p.Hero.Fatigue == 1 && p.Hero.Damage == 11 && game.HistoryFacts.Query.Damage().Last().Cause == HistoryDamageCause.Fatigue,
            "Blade deals fatigue even with a nonempty deck and an equipped Lifesteal weapon");
        Core2026Proof.Check(game.Process(HeroAttackTask.Any(p, p.Opponent.Hero)) && p.Hero.Damage == 9,
            "weapon combat after fatigue still heals");
        var leech = Summon(p, "GIL_558");
        p.Hero.PreDamageTrigger += _ => p.Opponent.Hero.TakeDamage(leech, 2);
        var bolf = Summon(p, "AT_124");
        VhWindowEventsProof.Deck(p);
        p.Hero.Armor = 1;
        Generic.Draw(p);
        Core2026Proof.Check(bolf.Damage == 1 && p.Hero.Armor == 0 && p.Hero.Damage == 7 && p.Hero.Fatigue == 2 &&
            game.HistoryFacts.Query.Damage().TakeLast(3).Select(f => f.Cause).SequenceEqual(new[] {
                HistoryDamageCause.SpellOrEffect, HistoryDamageCause.Fatigue, HistoryDamageCause.Fatigue }),
            "only nested Leech damage heals, neither the redirected hit nor the armor portion grants Lifesteal");
    }
}

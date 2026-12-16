using SabberStoneCore.Actions;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;
using static StandardSetsProof;

internal static class ForagingSlyvernProof
{
    internal static void Run() => StandardSetsProof.Case("BE_859", (g, p, id) => {
        var source = (Minion)Play(g, p, id); Core2026Proof.Check(source.HasTaunt, "printed Taunt"); int before = p.HandZone.Count;
        source.AttackDamage = 4; Kill(g, source); Core2026Proof.Check(p.HandZone.Count == before + 4, "Deathrattle draws buffed Attack");
        source = Summon(p, id); source.AttackDamage = 0; before = p.HandZone.Count; Kill(g, source); Core2026Proof.Check(p.HandZone.Count == before, "zero Attack draws none");
        while (p.HandZone.Count < 9) Add(p, "CS2_182"); source = Summon(p, id); int deck = p.DeckZone.Count; Kill(g, source);
        Core2026Proof.Check(p.HandZone.Count == 10 && p.DeckZone.Count == deck - 2, "hand cap burns excess draw");
        foreach (var card in p.DeckZone.ToArray()) { p.DeckZone.Remove(card); p.SetasideZone.Add(card); }
        source = Summon(p, id); source.AttackDamage = 4; int health = p.Hero.Health; Kill(g, source);
        Core2026Proof.Check(p.Hero.Fatigue == 4 && p.Hero.Health == health - 10, "four-Attack Deathrattle attempts all draws: 1+2+3+4 fatigue");
    });

    [GroupProof("slyvern-infinity")]
    internal static void Infinity()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (bool immune in new[] { false, true })
        {
            var game = HistoryFactsProof.Fixture();
            if (seat == 2) End(game);
            var p = game.CurrentPlayer;
            var enemy = p.Opponent;
            Play(game, p, "END_012");
            var raider = (Minion)Play(game, p, "CORE_NEW1_018");
            End(game);
            var slyvern = (Minion)Play(game, enemy, "BE_859");
            if (immune) Summon(enemy, "CORE_CATA_001");
            End(game);
            Play(game, p, "JAIL_326", raider);
            Core2026Proof.Check(slyvern.AttackDamage == InfinityRules.Value, "Judgment copies the Raider's permanent infinite Attack");
            if (immune) Effects.Attack_N(-1).ApplyTo(slyvern);
            PoolPilotProof.FillHand(enemy, 9);
            VhWindowEventsProof.Deck(enemy, "CS2_182", "CS2_182", "CS2_182");
            enemy.Hero.HasDivineShield = !immune || seat == 1;
            enemy.Hero.Armor = 5;
            int draws = enemy.NumCardsDrawnThisTurn;
            var attack = p.Options().Single(t => t is MinionAttackTask && t.Source == raider && t.Target == slyvern);
            var action = BotAction.From(attack);
            var saved = Game.LoadSnapshot(game.SaveSnapshot());
            var root = FairBotState.CreateTemplate(game, seat, DeckStyle.Control, new FairOptions {
                TrackOwnDeck = true, RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true
            }).Instantiate(37);

            // Fail a regression at the first extra hit, before it can iterate billions of times.
            enemy.Hero.TakeDamageTrigger += _ => Core2026Proof.Check(enemy.Hero.Fatigue <= 8, "Slyvern kept drawing after lethal fatigue");
            Core2026Proof.Check(game.Process(attack), "legal infinite Attack accepted");
            Core2026Proof.Check(game.PowerHistory.Last.OfType<PowerHistoryBlockStart>().Count(b => b.BlockType == BlockType.FATIGUE)
                == (immune ? 1 : 8), "only the inert immune tail shares one fatigue block");
            Core2026Proof.Check(saved.Process(action.Resolve(saved.CurrentPlayer.Options())), "snapshot attack accepted");
            foreach (var result in new[] { game, saved, root.Apply(action).FingerprintGame })
            {
                var victim = seat == 1 ? result.Player2 : result.Player1;
                var hero = victim.Hero;
                Core2026Proof.Check(victim.HandZone.Count == 10 && victim.DeckZone.IsEmpty && victim.NumCardsDrawnThisTurn == draws + 3,
                    "one card drawn and two burned before fatigue");
                if (!immune)
                    Core2026Proof.Check(hero.Fatigue == 8 && hero.Health == 0 && hero.Armor == 0 && !hero.HasDivineShield &&
                        result.State == State.COMPLETE, "shield, armor and lethal fatigue must resolve in order");
                else
                {
                    Core2026Proof.Check(hero.IsImmune && hero.HasDivineShield == (seat == 1) && hero.Armor == 5 && hero.Health == 30 &&
                        hero.Fatigue == InfinityRules.Value - 4, "prevention still advances all remaining draw attempts");
                    for (int i = 0; i < 5; i++) Generic.Draw(victim);
                    Core2026Proof.Check(hero.Fatigue == InfinityRules.Value, "subsequent fatigue must not wrap");
                }
            }
            Core2026Proof.Check(root.FingerprintGame.CurrentPlayer.Opponent.DeckZone.Count == 3, "simulation preserves parent deck");
        }
        foreach (bool history in new[] { false, true }) TailReactions(history);
        Console.WriteLine("PASS BE_859 infinite Attack: both seats, combat, snapshot, fair branch, burns, lethal and immunity");
    }

    private static void TailReactions(bool history)
    {
        var game = HistoryFactsProof.Fixture(history);
        var p = game.Player1;
        Play(game, p, "EX1_295");
        End(game);
        VhWindowEventsProof.Deck(p);
        var source = Summon(p, "BE_859");
        source.AttackDamage = InfinityRules.Value;
        var golem = Summon(p, "EX1_556");
        source.ToBeDestroyed = golem.ToBeDestroyed = true;
        game.DeathProcessingAndAuraUpdate();
        Core2026Proof.Check(p.Hero.IsImmune && p.Hero.Health == 2 && p.Hero.Fatigue == InfinityRules.Value &&
            p.SecretZone.Count == 0, "Ice Block must intercept the eighth hit before folding the immune tail");
        Core2026Proof.Check(p.BoardZone.Single().Card.Id == "skele21" && game.TaskQueue.IsEmpty && game.TaskQueue.CurrentTask == null,
            "the following Deathrattle still resolves in the same queue");
        End(game);
        Core2026Proof.Check(p.Hero.Fatigue == InfinityRules.Value && p.Hero.IsDead, "unprotected next draw still deals lethal fatigue");

        game = HistoryFactsProof.Fixture(history);
        p = game.Player1;
        VhWindowEventsProof.Deck(p);
        p.Hero.Damage = 29;
        source = Summon(p, "BE_859");
        source.AttackDamage = 4;
        Kill(game, source);
        Core2026Proof.Check(p.Hero.Fatigue == 4 && p.Hero.Damage == 39, "ordinary overkill keeps all four original hits");
    }
}

using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;

internal static class RetailEventProof
{
    [GroupProof("retail-event-cards", ProofKind.Cards)]
    internal static void Run()
    {
        StandardSetsProof.Case("BE_EVENT_103", (g, p, id) => {
            Play(g, p, id);
            Core2026Proof.Check(p.HandZone.Count == 2, "Treasure Fiend draws a pair");
            var pair = p.HandZone.ToArray();
            var unrelated = Add(p, pair[0].Card.Id);
            PlayEntity(g, p, unrelated);
            Core2026Proof.Check(p.HandZone.Count == 2, "another copy does not trigger the binding");
            PlayEntity(g, p, pair[1]);
            Core2026Proof.Check(pair[0].Zone == p.GraveyardZone && pair[1].Zone == p.BoardZone && p.HandZone.Count == 0,
                "playing the second card discards its bound partner");
        });
        StandardSetsProof.Case("BE_EVENT_104", (g, p, id) => {
            KnownMetaProofFixture.UseBlackEmpire(g);
            Play(g, p, "CS2_182");
            var held = Add(p, id);
            Core2026Proof.Check(!PoweredUp.IsMet(held), "plays before hand entry do not corrupt");
            Play(g, p, "CS2_182");
            Core2026Proof.Check(PoweredUp.IsMet(held), "a higher paid cost while held unlocks the Discover");
            PlayEntity(g, p, held);
            var offers = p.Choice.Choices.Select(x => g.IdEntityDic[x].Card).ToArray();
            Core2026Proof.Check(offers.Select(card => card.Id).Distinct().Count() == 3 &&
                offers.All(card => card[(GameTag)1551] != 0 && card.Id != "DMF_117t2"),
                "three distinct Corrupted results from the dependency pool");
            CthunRulesProof.Pick(g, offers[1].Id);
            Core2026Proof.Check(p.HandZone.Single().Card.Id == offers[1].Id, "chosen form enters hand");
        });
        StandardSetsProof.Case("BE_EVENT_105", (g, p, id) => {
            KnownMetaProofFixture.UseBlackEmpire(g);
            var held = Add(p, id);
            Core2026Proof.Check(!PoweredUp.IsMet(held), "no wheel before playing an Old God");
            var god = (Minion)Play(g, p, "BE_013");
            var enemy = Summon(p.Opponent, "CS2_182");
            Core2026Proof.Check(PoweredUp.IsMet(held), "Old God in play history unlocks the wheel");
            g.SetRandomSeed(1); // roll 31, Devouring Hunger
            PlayEntity(g, p, held);
            var survivor = p.BoardZone.Single();
            Core2026Proof.Check(g.Random.DrawCount == 1 && survivor.Id == held.Id && p.Opponent.BoardZone.Count == 0 &&
                survivor.AttackDamage == held.Card.ATK + god.Card.ATK + enemy.Card.ATK &&
                survivor.Health == held.Card.Health + god.Card.Health + enemy.Card.Health,
                "one wheel roll consumes both boards except the source");
        });
        StandardSetsProof.Case("BE_EVENT_106", (g, p, id) => {
            p.BaseMana = 5;
            var seal = Add(p, id);
            Core2026Proof.Check(g.Process(PlayCardTask.Any(p, seal)) && p.BaseMana == 6 && p.RemainingMana == 1 &&
                p.Choice == null, "Arcane Seal grants an empty crystal without C'Thun in the starting deck");
        });
        StandardSetsProof.Case("BE_EVENT_107", (g, p, id) => {
            p.Hero.Armor = 2;
            Play(g, p, id);
            Core2026Proof.Check(p.Hero.Armor == 2 && p.Choice == null, "insufficient Armor is not spent");
            p.Hero.Armor = 3;
            Play(g, p, id);
            Core2026Proof.Check(p.Hero.Armor == 0 && p.Choice.Choices.Count == 4, "three Armor unlocks the ability");
            CthunRulesProof.Pick(g, "BE_013t4");
            Core2026Proof.Check(p.BoardZone.Count(m => m.Card.Id == "BE_013t5") == 2, "selected ability resolves");
        });
        StandardSetsProof.Case("BE_EVENT_108", (g, p, id) => {
            var held = Add(p, "BE_013");
            var enemy = Add(p.Opponent, "BE_013");
            Play(g, p, id);
            Core2026Proof.Check(p.HandZone.Count == 3 && held.Cost == held.Card.Cost - 2 && enemy.Cost == enemy.Card.Cost &&
                p.HandZone.Where(c => c.Id != held.Id).All(c => c.Cost == c.Card.Cost),
                "draw two and discount only friendly Old Gods");
            var later = Add(p, "BE_784");
            g.DeathProcessingAndAuraUpdate();
            Core2026Proof.Check(later.Cost == later.Card.Cost - 2, "the discount applies to later additions");
        });
    }
}

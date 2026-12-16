using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class GeneratedResummonProof
{
    [GroupProof("generated-resummon")]
    internal static void Run()
    {
        var game = KnownMetaProofFixture.BlackEmpireGame(CardClass.HUNTER);
        game.SetRandomSeed(11);
        var owner = game.Player1;
        Play(game, owner, "BE_553");
        PlayerDecisionProof.Answer(game, owner.Choice.Choices.Single(id => game.IdEntityDic[id].Card.Id == "CORE_LOOT_413"));
        int donor = Cards.FromId("CORE_LOOT_413").AssetId;
        PlayerDecisionProof.Answer(game, owner.Choice.Choices.Single(id => game.IdEntityDic[id].Card[AssembleRules.SecondHalf] == donor));
        var body = (Minion)owner.HandZone.Single(c => c.Card.Id == "BE_207");
        var discard = game.CloneExact(true);
        Play(discard, discard.Player1, "CATA_494");
        var held = (Minion)discard.IdEntityDic[body.Id];
        held.AttackDamage = 9;
        Generic.DiscardBlock(discard.Player1, held);

        PlayEntity(game, owner, body);
        body.Silence();
        Kill(game, body);
        foreach (var next in B16AutoplayProof.Futures(game))
        {
            var army = next.CloneExact(true);
            B16OldGodProof.Use(army, Summon(army.Player1, "BE_017"), "BE_017t5");
            CheckMech(army, "BE_017t5", 1);
            var felhunter = next.CloneExact(true);
            Kill(felhunter, (Minion)Play(felhunter, felhunter.Player1, "EDR_891"));
            CheckMech(felhunter, "EDR_891", 2);
            Play(next, next.Player1, "CATA_560");
            CheckMech(next, "CATA_560", 1);
        }
        CheckMech(discard, "CATA_494", 1);

        var dragons = ImbueProof.Make(CardClass.DEATHKNIGHT);
        var creation = GeneratedDefinitionRules.Creation(Cards.FromId("EX1_043"), Cards.FromId("CORE_EX1_012"));
        var dead = (Minion)Entity.FromCard(dragons.Player1, creation);
        Generic.SummonBlock(dragons, dead, -1, null);
        dead.Silence();
        Kill(dragons, dead);
        foreach (var next in B16AutoplayProof.Futures(dragons))
        {
            Play(next, next.Player1, "TIME_852t3");
            var raised = next.Player1.BoardZone.Single();
            Core2026Proof.Check(raised[GameTag.MODULAR_ENTITY_PART_1] == creation[GameTag.MODULAR_ENTITY_PART_1] &&
                raised[GameTag.MODULAR_ENTITY_PART_2] == creation[GameTag.MODULAR_ENTITY_PART_2] &&
                raised.Health == creation.Health && raised.HasDeathrattle, "Oathstone lost Creation definition");
        }
        Console.WriteLine("PASS generated resummons retain intrinsic parts and reset instance state");
    }

    private static void CheckMech(Game game, string source, int count)
    {
        var p = game.Player1;
        var mechs = p.BoardZone.Where(m => m.Card.Id == "BE_207").ToArray();
        Core2026Proof.Check(mechs.Length == count && mechs.All(m => m[AssembleRules.SecondHalf] == Cards.FromId("CORE_LOOT_413").AssetId &&
            !m.IsSilenced && m.AttackDamage == m.Card.ATK), source + " lost assembled definition or copied a hand buff");
        int armor = p.Hero.Armor;
        Kill(game, mechs[0]);
        Core2026Proof.Check(p.Hero.Armor == armor + 3, source + " did not execute the assembled Deathrattle");
    }
}

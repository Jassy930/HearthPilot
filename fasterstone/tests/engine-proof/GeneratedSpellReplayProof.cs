using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class GeneratedSpellReplayProof
{
    private const GameTag First = GameTag.TAG_SCRIPT_DATA_NUM_1, Second = GameTag.TAG_SCRIPT_DATA_NUM_2;

    [GroupProof("generated-spell-replay")]
    internal static void Run()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string id in new[] { "CATA_464t", "TLC_829t", "CATA_585" })
        {
            var game = CthunRulesProof.Fixture();
            if (seat == 2) End(game);
            var p = game.CurrentPlayer;
            ICharacter target;
            if (id == "CATA_464t")
            {
                var body = Summon(p, "CATA_464");
                body.AttackDamage = 7;
                Kill(game, body);
                target = p.Opponent.Hero;
            }
            else if (id == "TLC_829t")
                target = (Minion)Play(game, p, "TLC_252", Summon(p, "CS2_182"));
            else
            {
                var first = Summon(p.Opponent, "CS2_182");
                first.Damage = 1;
                Play(game, p, id, first);
                End(game); End(game);
                target = Summon(p.Opponent, "EX1_563");
                target.Damage = 1;
            }

            var held = p.HandZone.Single(c => c.Card.Id == id);
            int value = id == "CATA_464t" ? 7 : 4, health = id == "TLC_829t" ? 5 : 0;
            var printed = Cards.FromId(id);
            int original = printed[First];
            bool HasValues(Card card) => card[First] == value && card[Second] == health;
            Core2026Proof.Check(held[First] == value && held[Second] == health, id + " generation");
            CheckHand(game, held);
            var discard = game.CloneExact(true);
            Generic.DiscardBlock(discard.CurrentPlayer, discard.IdEntityDic[held.Id]);
            held.Cost = 0;
            held[GameTag.TAG_SCRIPT_DATA_NUM_6] = 77;
            PlayEntity(game, p, held, target);
            var history = game.HistoryFacts.Query;
            var play = history.Plays().Last().Definition.Materialize();
            Core2026Proof.Check(HasValues(play) && play.Cost == printed.Cost && play[GameTag.TAG_SCRIPT_DATA_NUM_6] != 77 &&
                HasValues(history.Casts().Last().Definition.Materialize()) &&
                HasValues(discard.HistoryFacts.Query.Discards().Last().Definition.Materialize()), id + " lost replay values");
            foreach (int viewer in new[] { 1, 2 })
            {
                var world = FairBotState.Create(game, viewer, 47, DeckStyle.Control).FingerprintGame;
                Core2026Proof.Check(HasValues(world.HistoryFacts.Query.Plays().Last().Definition.Materialize()),
                    id + " public play lost in projected history");
            }
            foreach (var next in B16AutoplayProof.Futures(game))
            {
                if (id != "TLC_829t")
                {
                    var replay = next.CloneExact(true);
                    var enemy = replay.CurrentPlayer.Opponent;
                    if (id == "CATA_585")
                    {
                        var overkill = next.CloneExact(true);
                        var caster = overkill.CurrentPlayer;
                        caster.Opponent.BoardZone.Single().Damage += 5;
                        Play(overkill, caster, "JAIL_500");
                        var excess = caster.HandZone.Single(c => c.Card.Id == id);
                        Core2026Proof.Check(excess[First] == 2 && excess.Card[First] == 8, "replayed Torch changed the face of its next copy");
                    }
                    Play(replay, replay.CurrentPlayer, "JAIL_500");
                    Core2026Proof.Check(id == "CATA_464t" ? enemy.Hero.Damage == 14 :
                        enemy.BoardZone.Count == 1 && enemy.BoardZone[0].Health == 3, id + " wrong replay damage");
                }
                End(next); End(next);
                var owner = next.CurrentPlayer;
                var frog = Play(next, owner, "CORE_TRL_345");
                var copy = owner.HandZone.Single(c => c.Card.Id == id && c[GameTag.DISPLAYED_CREATOR] == frog.Id);
                Core2026Proof.Check(copy.Cost == printed.Cost && copy.NativeTags[First] == value &&
                    copy[Second] == health && copy[GameTag.TAG_SCRIPT_DATA_NUM_6] != 77, id + " wrong returned spell");
                CheckHand(next, copy);
            }
            Core2026Proof.Check(printed[First] == original && printed[Second] == 0, id + " changed catalogue");
        }
        Console.WriteLine("PASS generated spell replay values, both seats, discard, public play, cast, return and snapshot");
    }

    private static void CheckHand(Game game, IPlayable spell)
    {
        var p = spell.Controller;
        var own = FairBotState.Create(game, p.PlayerId, 47, DeckStyle.Control).Facts.Own.Hand.Single(c => c.CardId == spell.Card.Id);
        var other = FairBotState.Create(game, p.Opponent.PlayerId, 47, DeckStyle.Control).Facts.Opponent.Hand;
        var printed = Cards.FromId(spell.Card.Id);
        Core2026Proof.Check(own.ScriptData1 == spell[First] && own.ScriptData2 == spell[Second] &&
            spell.Card[First] == printed[First] && spell.Card[Second] == printed[Second] &&
            other.All(c => c.Unknown && c.ScriptData1 == 0 && c.ScriptData2 == 0), spell.Card.Id + " hand visibility");
    }
}

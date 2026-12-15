using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class FairScriptProof
{
    private const string Pair = "BE_EVENT_103e";

    [GroupProof("fair-script-data")]
    internal static void Run()
    {
        foreach (bool history in new[] { false, true })
        foreach (int seat in new[] { 1, 2 })
            HandBinding(seat, history);
        Payloads();
        Console.WriteLine("PASS fair script data");
    }

    private static void Payloads()
    {
        const GameTag reference = GameTag.TAG_SCRIPT_DATA_NUM_1;
        var g = LocationProofs.Game(41);
        var p = g.Player1;
        Add(p, "CS2_005");
        Play(g, p, "EDR_259");
        var aura = p.SecretZone.Auras.Single();
        int stored = PayloadRules.Entries(aura, 1).Single().Id;
        var own = Root(g, p);
        var enemy = Root(g, p.Opponent);
        var direct = new FairFacts(g, p.Opponent, 0, null, hideOpponentHand: true);
        foreach (var shown in new[] { direct.Opponent.Auras.Single(), own.Facts.Own.Auras.Single(), enemy.Facts.Opponent.Auras.Single() })
            Core2026Proof.Check(shown.ScriptData1 == 0 && !shown.Tags.ContainsKey(reference) && shown.ScriptData2 == 3,
                "Ursol shows duration but not the stored spell entity");
        Core2026Proof.Check(aura[reference] == stored && own.FingerprintGame.Player1.SecretZone.Auras.Single()[reference] == stored,
            "the owner's executable world retains Ursol's spell");
        var reply = Reply(own);
        foreach (var other in new[] { enemy, reply })
        {
            var projection = other.FingerprintGame.Player1.SecretZone.Auras.Single();
            Core2026Proof.Check(projection[reference] == 0 && PayloadRules.Entries(projection, 1).Length == 0,
                "neither opponent root nor reply can follow the private spell");
        }
        Core2026Proof.Check(reply.Facts.Opponent.Hero.Armor == 2 && reply.Facts.Opponent.Auras.Single().ScriptData2 == 2,
            "Ursol casts the known spell before flipping the viewer");
        End(g);
        Core2026Proof.Check(p.Hero.Armor == 2 && aura[reference] == stored, "real Ursol still casts Claw");

        foreach (string id in new[] { "MEND_046t", "TIME_704t", "BE_055t" })
        {
            g = LocationProofs.Game(41);
            p = g.Player1;
            var host = Add(p, id);
            int key = id == "BE_055t" ? PayloadRules.WeaponSpell : 1;
            var payload = PayloadRules.StoreCard(host, key, Cards.FromId("CS2_005"), PayloadPolicy.Copy | PayloadPolicy.ShowOwner);
            host[reference] = payload.Id;
            var card = Root(g, p).Facts.Own.Hand.Single(c => c.CardId == id);
            Core2026Proof.Check(card.ScriptData1 == 0 && !card.Tags.ContainsKey(reference) && FastFinish.CarriesCard(card) &&
                host[reference] == payload.Id, id + " preserves carried-card detection without numeric identity");
        }
        g = LocationProofs.Game(41);
        p = g.Player1;
        var dragon = Summon(p, "EX1_043");
        LocationProofs.Use(LocationProofs.Play(p, "EDR_454"), dragon);
        var egg = p.BoardZone.Single(m => m.Card.Id == "EDR_454t");
        var visible = new FairFacts(g, p.Opponent, 0, null, hideOpponentHand: true).Opponent.Board.Single(c => c.CardId == egg.Card.Id);
        Core2026Proof.Check(visible.ScriptData1 == 0 && !visible.Tags.ContainsKey(reference) && egg[reference] != 0,
            "the copied Dragon is public, its entity number is not a stat");
        Kill(g, egg);
        Core2026Proof.Check(p.BoardZone.Count(m => m.Card.Id == dragon.Card.Id) == 2, "real egg still summons a copy");
    }

    private static FairBotState Root(Game g, Controller p) =>
        FairBotState.CreateTemplate(g, p.PlayerId, DeckStyle.Control,
            new FairOptions { TrackOwnDeck = true, RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                ShowOwnCarriedCards = true, ShowPublicCaptures = true }).Instantiate(37);

    private static FairBotState Reply(FairBotState root)
    {
        var game = root.FingerprintGame;
        int count = game.CurrentPlayer.Opponent.HandZone.Count(c => c is Unknown);
        var turn = root.Determinize(Enumerable.Repeat("CS2_231", count).ToArray(), 37).ForReplyEndTurn();
        var actor = turn.FingerprintGame.CurrentPlayer;
        foreach (var c in actor.HandZone.Where(c => c is Unknown).ToArray())
            FairBotState.ReplaceUnknown(actor.Game, actor, c, "CS2_231");
        return turn.ForReply();
    }

    private static void HandBinding(int seat, bool history)
    {
        var g = LocationProofs.Game(28, history);
        if (seat == 2) End(g);
        var p = g.CurrentPlayer;
        Play(g, p, "BE_EVENT_103");
        var hand = p.HandZone.ToArray();
        var binding = p.AppliedEnchantments.Single(e => e.Card.Id == Pair);
        var own = Root(g, p);
        var shown = own.Facts.Own.PlayerEffects.Single(c => c.CardId == Pair);
        Core2026Proof.Check(shown.ScriptData1 == hand[^2].Id && shown.ScriptData2 == hand[^1].Id,
            "owner retains both references for hand-slot mapping");
        var played = own.Apply(own.Actions.First(a => a.Source == hand[^1].Id));
        Core2026Proof.Check(played.Facts.Own.Hand.Count == hand.Length - 2 && played.Facts.Own.PlayerEffects.All(c => c.CardId != Pair),
            "owner can play the binding and discard the other card");
        Core2026Proof.Check(Reply(own).Facts.Opponent.PlayerEffects.All(c => c.CardId != Pair),
            "reply cannot inherit the root player's binding");

        End(g);
        var other = Root(g, p.Opponent);
        var reply = Reply(other);
        var sampled = reply.FingerprintGame.CurrentPlayer.HandZone;
        // 种子 28 下，先手原本第 5 和 6 张绑定，重新编号后 35 和 36 落在第 4 和 5 张。
        var unrelated = reply.Apply(reply.Actions.First(a => a.Source == sampled[3].Id));
        Core2026Proof.Check(unrelated.Facts.Own.Hand.Count == sampled.Count - 1,
            "playing an unrelated sample must not discard a card through a reused entity id");
        var raw = new FairFacts(g, p.Opponent, 0, null, hideOpponentHand: true);
        Core2026Proof.Check(raw.Opponent.PlayerEffects.All(c => c.CardId != Pair) &&
            other.Facts.Opponent.PlayerEffects.All(c => c.CardId != Pair) && reply.Facts.Own.PlayerEffects.All(c => c.CardId != Pair) &&
            !other.FingerprintGame.IdEntityDic.Values.Any(c => c.Card.Id == Pair) &&
            !other.FingerprintGame.Triggers.Any(t => t.SourceId == binding.Id), "opponent cannot read or activate a private pair");
        End(g);
        PlayEntity(g, p, hand[^2]);
        Core2026Proof.Check(hand[^1].Zone == p.GraveyardZone && !p.AppliedEnchantments.Contains(binding),
            "projection must not detach the real trigger");
    }
}

using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class FairScriptProof
{
    private const string Pair = "BE_EVENT_103e";

    [GroupProof("fair-creators")]
    internal static void Creators()
    {
        var g = LocationProofs.Game(41);
        var p = g.Player1;
        Add(p, "CS2_005");
        var ursol = (Minion)Play(g, p, "EDR_259");
        var aura = p.SecretZone.Auras.Single();
        var hidden = PayloadRules.Entries(aura, 1).Single();
        var other = Add(p, "BE_146");
        other[GameTag.CREATOR] = other[GameTag.DISPLAYED_CREATOR] = hidden.Id;
        PlayEntity(g, p, other);
        Core2026Proof.Check(!PayloadRules.SharedWith(hidden, p.Opponent.PlayerId) && hidden.Zone == p.SetasideZone,
            "Ursol stores a private spell");
        foreach (var branch in new[] { Root(g, p.Opponent), Reply(Root(g, p)) })
        {
            var entities = branch.FingerprintGame.IdEntityDic;
            Core2026Proof.Check(entities[aura.Id][GameTag.DISPLAYED_CREATOR] == ursol.Id,
                "the public creator survives projection");
            Core2026Proof.Check(entities[other.Id][GameTag.CREATOR] == 0 && entities[other.Id][GameTag.DISPLAYED_CREATOR] == 0,
                "both creator tags must forget a private spell in roots and replies");
        }
        Core2026Proof.Check(other[GameTag.CREATOR] == hidden.Id && other[GameTag.DISPLAYED_CREATOR] == hidden.Id,
            "the original creator links remain intact");

        Play(g, p, "EX1_144", ursol);
        Play(g, p, "TIME_EVENT_998");
        Core2026Proof.Check(ursol.Zone == p.SetasideZone && aura[GameTag.DISPLAYED_CREATOR] == ursol.Id,
            "Runi holds the returned creator offboard");
        var view = Root(g, p.Opponent).FingerprintGame;
        Core2026Proof.Check(view.IdEntityDic[aura.Id][GameTag.DISPLAYED_CREATOR] == 0,
            "the public aura must not point into a renumbered escrow slot");
        Console.WriteLine("PASS fair creators");
    }

    [GroupProof("fair-effect-keys")]
    internal static void EffectKeys()
    {
        var g = new Game(new SabberStoneCore.Config.GameConfig {
            RandomSeed = 37, StartPlayer = 1, Shuffle = false, DrawWithRandom = false, SkipMulligan = true,
            History = true, Logging = false, FormatType = FormatType.FT_WILD,
            Player1HeroClass = CardClass.DRUID, Player2HeroClass = CardClass.DRUID,
            Player1Deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList(),
            Player2Deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList()
        });
        g.StartGame();
        g.Player1.BaseMana = 10;
        var bashana = Entity.FromCard(g.Player1, Cards.FromId("MEND_046"), zone: g.Player1.HandZone);
        var missiles = Entity.FromCard(g.Player1, Cards.FromId("EX1_277"), zone: g.Player1.HandZone);
        LocationProofs.Minion(g.Player2);
        var root = Root(g, g.Player1, 13);
        FairBotState EndAfter(int first, int second)
        {
            var next = root.Apply(root.Actions.First(a => a.Source == first));
            return next.Apply(next.Actions.First(a => a.Source == second)).ForReplyEndTurn();
        }
        var left = EndAfter(bashana.Id, missiles.Id);
        var right = EndAfter(missiles.Id, bashana.Id);
        static IEnumerable<string> Spells(FairBotState state) => state.FingerprintGame.Player1.HandZone
            .Where(c => c.Card.Id == "MEND_046t").Select(c => PayloadRules.Entries(c, 1).Single().Card.Id);
        Core2026Proof.Check(Spells(left).Count() == 3 && !Spells(left).SequenceEqual(Spells(right)) &&
            GoldenPublicKey.For(left, false) == GoldenPublicKey.For(right, false), "same endpoint except for the carved spells");
        Core2026Proof.Check(GoldenPublicKey.For(left) != GoldenPublicKey.For(right),
            "the same world can reach different visible Treants after swapping two legal plays");
        foreach (string id in new[] { "TIME_704t", "MEND_046t", "BE_055t", "EDR_454t", "EDR_259e1" })
        {
            bool egg = id == "EDR_454t";
            (string Own, string Other) Keys(bool alternate, bool extra)
            {
                var game = LocationProofs.Game(41);
                var p = game.Player1;
                var host = egg ? Summon(p, id) : id == "EDR_259e1" ?
                    Entity.FromCard(p, Cards.FromId(id)) : Add(p, id);
                if (extra) Entity.FromCard(p, Cards.FromId("CS2_182"), zone: p.SetasideZone);
                var definition = Cards.FromId(egg ? alternate ? "EX1_561" : "EX1_043" : alternate ? "CS2_009" : "CS2_005");
                var stored = PayloadRules.StoreCard(host, id == "BE_055t" ? PayloadRules.WeaponSpell : 1, definition,
                    PayloadPolicy.Copy | (egg ? PayloadPolicy.ShowAll : PayloadPolicy.ShowOwner));
                host[GameTag.TAG_SCRIPT_DATA_NUM_1] = stored.Id;
                if (id == "EDR_259e1") AuraSpellRules.Install((Spell)host);
                return (Root(game, p).OwnVisibleEffectsKey(), Root(game, p.Opponent).OwnVisibleEffectsKey());
            }
            var original = Keys(false, false);
            var changed = Keys(true, false);
            Core2026Proof.Check(original.Own != changed.Own && (original.Other != changed.Other) == egg,
                id + " keys distinguish only authorized stored names");
            Core2026Proof.Check(original == Keys(false, true), id + " stored entity allocation cannot change the key");
        }
        var pair = LocationProofs.Game(28, false);
        Play(pair, pair.Player1, "BE_EVENT_103");
        var binding = pair.Player1.AppliedEnchantments.Single(e => e.Card.Id == Pair);
        string Key(int first, int second)
        {
            binding[GameTag.TAG_SCRIPT_DATA_NUM_1] = first;
            binding[GameTag.TAG_SCRIPT_DATA_NUM_2] = second;
            return GoldenPublicKey.For(Root(pair, pair.Player1));
        }
        int a = binding.ScriptTag1, b = binding.ScriptTag2;
        string bound = Key(a, b);
        string opponent = GoldenPublicKey.For(Root(pair, pair.Player2));
        Core2026Proof.Check(bound == Key(b, a) && bound != Key(pair.Player1.HandZone[0].Id, b),
            "a pair key uses sorted hand positions, including distinct copies of the same card");
        Core2026Proof.Check(opponent == GoldenPublicKey.For(Root(pair, pair.Player2)),
            "opponent key cannot distinguish a binding");
        Core2026Proof.Check(bound != Key(pair.Player1.Hero.Id, b) && Key(pair.Player1.Hero.Id, b) == Key(pair.Player2.Hero.Id, b),
            "different departed references map to the same empty position");
        Console.WriteLine("PASS fair effect keys");
    }

    [GroupProof("fair-hand-links")]
    internal static void HandLinks()
    {
        var g = LocationProofs.Game(28, false);
        var p = g.Player1;
        var body = (Minion)Play(g, p, "TLC_603");
        var drawn = p.HandZone.Last();
        var own = Root(g, p).FingerprintGame;
        Kill(own, (Minion)own.IdEntityDic[body.Id]);
        Core2026Proof.Check(own.IdEntityDic[drawn.Id].Zone == own.Player1.GraveyardZone, "owner still discards the drawn card");
        End(g);
        var enemy = Root(g, g.Player2);
        int count = p.HandZone.Count;
        var sample = enemy.Determinize(Enumerable.Repeat("CS2_231", count).ToArray(), 37).FingerprintGame;
        var target = (Minion)sample.IdEntityDic[body.Id];
        var effect = target.AppliedEnchantments.Single(e => e.Card.Id == "TLC_603e");
        Kill(sample, target);
        Core2026Proof.Check(effect.ScriptTag1 == 0 && sample.Player1.HandZone.Count == count,
            "Platysaur's public deathrattle cannot discard a sampled card through a private id");
        Kill(g, body);
        Core2026Proof.Check(drawn.Zone == p.GraveyardZone, "the real Platysaur still discards its own draw");
        Map("TLC_435", CardClass.DEATHKNIGHT);
        Map("TLC_442", CardClass.PALADIN);
        Map("TLC_900", CardClass.DEMONHUNTER);
        Console.WriteLine("PASS fair hand links");
    }

    private static void Map(string id, CardClass hero)
    {
        var g = GiftedDiscoverProof.New(17, hero);
        var p = g.Player1;
        Play(g, p, id);
        int[] offers = p.Choice.Choices.ToArray();
        Core2026Proof.Check(offers.Length == 3, id + " has three offers");
        LostCityPoolProof.Answer(g, offers[1]);
        p.UsedMana = 0;
        Summon(p, "CS2_182");
        Summon(g.Player2, "CS2_182");
        var own = Root(g, p);
        var seen = own.Facts.Own.PlayerEffects.Single(e => e.CardId == id + "e");
        var alternative = g.CloneExact();
        var map = alternative.Player1.AppliedEnchantments.Single(e => e.Card.Id == id + "e");
        map[GameTag.TAG_SCRIPT_DATA_NUM_2] = offers[2];
        map[GameTag.TAG_SCRIPT_DATA_ENT_1] = offers[0];
        Core2026Proof.Check(own.OwnVisibleEffectsKey() == Root(alternative, alternative.Player1).OwnVisibleEffectsKey(),
            id + " pending candidates are not binding slots");
        map[GameTag.TAG_SCRIPT_DATA_NUM_1] = offers[0];
        Core2026Proof.Check(own.OwnVisibleEffectsKey() != Root(alternative, alternative.Player1).OwnVisibleEffectsKey(),
            id + " distinguish the selected card in hand from a departed one");
        Core2026Proof.Check(seen.ScriptData1 == offers[1] && seen.ScriptData2 == 0 && !seen.Tags.ContainsKey(GameTag.TAG_SCRIPT_DATA_ENT_1),
            id + " only the selected hand link is needed for slot mapping");
        foreach (int rejected in new[] { offers[0], offers[2] })
            Core2026Proof.Check(own.FingerprintGame.IdEntityDic.TryGetValue(rejected, out var card) &&
                card.Zone == own.FingerprintGame.Player1.SetasideZone && card.Card.Id == g.IdEntityDic[rejected].Card.Id,
                id + " preserve the original bonus candidates for the owner");
        var bonus = own.Apply(own.Actions.First(a => a.Source == offers[1]));
        var choices = bonus.FingerprintGame.Player1.Choice;
        while (choices?.SourceId == offers[1]) choices = choices.NextChoice;
        Core2026Proof.Check(choices?.Choices.SequenceEqual(new[] { offers[0], offers[2] }) == true,
            id + " the owner can play the selected card and recover the other two choices");
        var enemy = Root(g, g.Player2);
        Core2026Proof.Check(!enemy.Facts.Opponent.PlayerEffects.Any(e => e.CardId == id + "e") &&
            !enemy.FingerprintGame.OneTurnEffectEnchantments.Any(e => e.Card.Id == id + "e") &&
            !enemy.FingerprintGame.IdEntityDic.Values.Any(c => c.Card.Id == id + "e"),
            id + " the opponent has neither a link nor a dangling one-turn effect");
        End(g);
        Core2026Proof.Check(!p.AppliedEnchantments.Any(e => e.Card.Id == id + "e"), id + " expires normally");
    }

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
        var captured = PayloadRules.Store(p.Hero, 1, egg);
        var hidden = Generic.Copy(p, p.Hero, captured, Zone.HAND, preserveCapturedState: true);
        Core2026Proof.Check(PayloadRules.Entries(hidden, 1).Length == 1, "the real hand copy carries a Dragon");
        var legacy = FairBotState.Create(g, p.Opponent.PlayerId, 37, DeckStyle.Control,
            new FairOptions { ShowOwnCarriedCards = true }).FingerprintGame;
        Core2026Proof.Check(PayloadRules.Entries(legacy.IdEntityDic[egg.Id], 1).Length == 0,
            "public captures stay disabled in the legacy view");
        var projected = Root(g, p.Opponent).FingerprintGame;
        var publicEgg = (Minion)projected.IdEntityDic[egg.Id];
        var storedDragon = PayloadRules.Entries(publicEgg, 1);
        Core2026Proof.Check(storedDragon.Length == 1 && storedDragon[0].Card.Id == dragon.Card.Id &&
            PayloadRules.SharedWith(storedDragon[0], p.Opponent.PlayerId), "opponent search retains the public Dragon");
        Core2026Proof.Check(!projected.IdEntityDic.Values.Any(c => c[PayloadRules.Owner] == hidden.Id) &&
            projected.Player1.HandZone.All(c => c is Unknown), "a hidden copy must not disclose its own Dragon");
        var response = Reply(Root(g, p)).FingerprintGame;
        Core2026Proof.Check(PayloadRules.Entries(response.IdEntityDic[egg.Id], 1).Single().Card.Id == dragon.Card.Id &&
            !response.IdEntityDic.Values.Any(c => c[PayloadRules.Owner] == hidden.Id),
            "the reply sees only the Dragon on the board");
        Kill(projected, publicEgg);
        Core2026Proof.Check(projected.Player1.BoardZone.Count(m => m.Card.Id == dragon.Card.Id) == 2,
            "public egg hatches in opponent search");
        Kill(g, egg);
        Core2026Proof.Check(p.BoardZone.Count(m => m.Card.Id == dragon.Card.Id) == 2, "real egg still summons a copy");
    }

    private static FairBotState Root(Game g, Controller p, int seed = 37) =>
        FairBotState.CreateTemplate(g, p.PlayerId, DeckStyle.Control,
            new FairOptions { TrackOwnDeck = true, RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                ShowOwnCarriedCards = true, ShowPublicCaptures = true }).Instantiate(seed);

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

using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyHandConditions()
    {
        VerifyStartingDeck();
        foreach (int seat in new[] { 1, 2 })
        foreach (string id in new[] { "EDR_524", "CAP_401" })
        {
            string Observe(bool hidden)
            {
                var game = FairFixture();
                var trace = FairTrace(game);
                if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
                var player = game.CurrentPlayer;
                var enemy = player.Opponent;
                while (enemy.HandZone.Count > 0) enemy.SetasideZone.Add(enemy.HandZone.Remove(0));
                Add(player, "CS2_029", Zone.HAND);
                var card = Add(player, id, Zone.HAND);
                if (id == "EDR_524") Add(enemy, hidden ? "CS2_029" : "CS2_200", Zone.HAND);
                else Entity.FromCard(enemy, Cards.FromId(hidden ? "CAP_400t2t" : "CS2_200"), zone: enemy.DeckZone);
                Require(PoweredUp.IsMet(card) == hidden, $"{id}: invalid hidden condition fixture.");
                var (state, history) = SrbEncode(game, trace, seat);
                Require(state.Tokens.Single(t => t.Zone == 3 && t.CardId == id).Attrs[35] == 0,
                    $"{id}: a private opponent condition reached the hand input.");
                return JsonSerializer.Serialize(state, AutoJson) + JsonSerializer.Serialize(history, AutoJson);
            }
            Require(Observe(false) == Observe(true), $"{id}: changing a hidden card changed the observation.");
        }

        var own = FairFixture().Player1;
        while (own.HandZone.Count > 0) own.SetasideZone.Add(own.HandZone.Remove(0));
        while (own.DeckZone.Count > 0) own.SetasideZone.Add(own.DeckZone.Remove(0));
        Entity.FromCard(own, Cards.FromId("CS2_029"), zone: own.DeckZone);
        foreach (string id in new[] { "TIME_443", "TIME_448", "TIME_449", "TLC_110", "JAIL_035", "EDR_256" })
        {
            var card = Add(own, id, Zone.HAND);
            Require(PoweredUp.IsMet(card) && !VisiblePoweredUp(card), $"{id}: raw deck contents reached the policy.");
        }
        var parts = GeneratedDefinitionRules.Creation(Cards.FromId("CAP_401"), Cards.FromId("JAIL_734"));
        var combined = Entity.FromCard(own, parts, zone: own.HandZone);
        Entity.FromCard(own.Opponent, Cards.FromId("CAP_400t2t"), zone: own.Opponent.DeckZone);
        Require(PoweredUp.IsMet(combined) && !VisiblePoweredUp(combined), "Inherited private hand condition.");
        own.SetasideZone.Add(own.DeckZone.Remove(0));
        Require(VisiblePoweredUp(combined), "A public empty-deck condition was lost with the private part.");
    }

    private static void VerifyStartingDeck()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            foreach (string id in new[] { "BE_014", "BE_EVENT_106", "TLC_100", "JAIL_806", "CATA_213" })
            foreach (bool enabled in new[] { true, false })
                CheckPlay(seat, id, enabled);
            var baseline = Observe(seat, true, false);
            var changed = Observe(seat, true, true);
            var absent = Observe(seat, false, false);
            Require(baseline == changed && baseline.Root != absent.Root && baseline.Reply == absent.Reply,
                $"Starting deck or hidden order crossed seats ({seat}).");
        }

        static void CheckPlay(int seat, string id, bool enabled)
        {
            var deck = Enumerable.Repeat("CS2_182", 30).ToArray();
            if (id != "CATA_213") deck[0] = id;
            // 判定牌已抽到手里，余牌不能替代起始构筑。
            if (enabled && id is "BE_014" or "BE_EVENT_106") deck[1] = "BE_013";
            if (!enabled && id == "JAIL_806") deck[1] = "CS2_029";
            if (id == "TLC_100")
            {
                new[] { "CS2_231", "CS2_189", "CS2_172", "CS2_121", "CS2_187", "CS2_200", "CS2_201", "EX1_298", "EX1_561" }.CopyTo(deck, 1);
                if (enabled) deck[10] = "EX1_586";
            }
            if (enabled && id == "CATA_213") Array.Fill(deck, "CS2_120", 20, 10);
            var game = FairFixture(CardClass.DRUID, deck);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            var card = id == "CATA_213" ? Add(p, id, Zone.HAND) : p.HandZone.Single(c => c.Card.Id == id);
            game.SetRandomSeed(53);
            trace.BeforeDecision(game);
            var original = p.DeckCards.ToArray();
            var template = GumbelTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace);
            var root = template.Instantiate(53);
            bool Play(PlayerTask t) => t is PlayCardTask && t.Source == card;
            var action = BotAction.From(Legal(game, 0).First(Play));
            string label = $"{id}/{seat}/{enabled}";
            bool Ready(AutoState frame) => frame.Tokens.Single(t => t.Zone == 3 && t.CardId == id).Attrs[35] == 1;
            Require(Ready(SrbEncode(game, trace, seat).State) == enabled, $"{label}: live starting condition.");
            Require(Ready(Frame(root, trace)) == enabled, $"{label}: projected starting condition.");
            FairMove(game, trace, Play);
            string[] Offers(Controller actor) => actor.Choice?.Choices.Select(n => actor.Game.IdEntityDic[n].Card.Id).ToArray() ?? [];
            int count = enabled ? id switch { "TLC_100" => 3, "BE_014" or "BE_EVENT_106" => 4, _ => 0 } : 0;
            Require(Offers(p).Length == count, $"{label}: invalid live choices.");
            CheckEffect(p);
            foreach (var next in new[] { root.ApplyLegal(action), template.Instantiate(54).ApplyConsumable(action, true) })
            {
                var actor = next.FingerprintGame.CurrentPlayer;
                Require(Offers(actor).SequenceEqual(Offers(p)) && AutoSearchTasks(next).OfType<ChooseTask>().Count() == count,
                    $"{label}: lost or gained a starting-deck choice.");
                CheckEffect(actor);
            }
            Require(p.DeckCards.SequenceEqual(original), $"{label}: live list changed.");

            void CheckEffect(Controller actor)
            {
                if (id == "JAIL_806")
                {
                    var spell = actor.HandZone.Last();
                    Require(spell.Card.Type == CardType.SPELL && spell.Card.Cost >= 5 &&
                        spell.Cost == spell.Card.Cost - (enabled ? 5 : 0), $"{label}: wrong generated spell cost.");
                }
                if (id == "CATA_213")
                {
                    var minions = actor.DeckZone.OfType<Minion>().ToArray();
                    int gain = enabled ? 50 : 0;
                    Require(minions.Sum(m => m.AttackDamage - m.Card.ATK) == gain &&
                        minions.Sum(m => m.Health - m.Card.Health) == gain, $"{label}: wrong deck buff.");
                }
            }
        }

        static (string Root, string Reply) Observe(int seat, bool hasCthun, bool swap)
        {
            var own = Enumerable.Repeat("CS2_182", 30).ToArray();
            var enemy = own.ToArray();
            own[0] = "BE_014";
            own[10] = "CS2_200";
            if (hasCthun) own[28] = "BE_013";
            if (swap)
            {
                (own[10], own[28]) = (own[28], own[10]);
                enemy[28] = "EX1_160";
            }
            var game = FairFixture(CardClass.DRUID, seat == 1 ? own : enemy, seat == 2 ? own : enemy);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var p = game.CurrentPlayer;
            CthunRules.SetLiveStartingDeckCthun(p, hasCthun);
            CthunRules.SetLiveStartingDeckCthun(p.Opponent, !swap);
            var original = p.DeckCards.ToArray();
            var template = GumbelTemplate(game, seat, trace);
            var root = template.Instantiate(53);
            var sibling = template.Instantiate(54).FingerprintGame.CurrentPlayer;
            var actor = root.FingerprintGame.CurrentPlayer;
            var submitted = original.OrderBy(c => c.AssetId).ToArray();
            Require(!original.SequenceEqual(submitted) && actor.DeckCards.SequenceEqual(submitted) &&
                actor.Opponent.DeckCards.All(c => c == Unknown.UnknownCard) && !CthunRules.StartedInDeck(actor.Opponent),
                "The submitted multiset must be private to its owner and independent of draw order.");
            var reverse = SrbFair(root.FingerprintGame, 3 - seat, 7, null).FingerprintGame;
            Require(reverse.Player1.DeckCards.Concat(reverse.Player2.DeckCards).All(c => c == Unknown.UnknownCard) &&
                !CthunRules.StartedInDeck(Seat(reverse, seat)), "Reprojecting a branch exposed the former owner's list.");
            var end = root.ForReplyEndTurn();
            int hidden = end.FingerprintGame.CurrentPlayer.HandZone.Count(c => c is Unknown);
            var hand = Enumerable.Repeat("CS2_182", hidden).ToArray();
            hand[0] = "JAIL_806";
            var reply = end.Determinize(hand, 5).ForReply(keepDeckOrder: true);
            var other = reply.FingerprintGame.CurrentPlayer;
            Require(other.DeckCards.Concat(other.Opponent.DeckCards).All(c => c == Unknown.UnknownCard) &&
                !CthunRules.StartedInDeck(other.Opponent) && !VisiblePoweredUp(other.HandZone.First(c => c.Card.Id == "JAIL_806")) &&
                CthunRules.StartedInDeck(actor) == hasCthun && p.DeckCards.SequenceEqual(original) &&
                actor.DeckCards.SequenceEqual(submitted) && sibling.DeckCards.SequenceEqual(submitted),
                "Reply inherited a private condition, assumed no spells, or mutated its parent.");
            return (JsonSerializer.Serialize(Frame(root, trace), AutoJson), JsonSerializer.Serialize(Frame(reply, trace), AutoJson));
        }

        static AutoState Frame(FairBotState state, AutoMatchTrace trace)
        {
            var game = state.FingerprintGame;
            var player = game.CurrentPlayer;
            var log = trace.Log(player.PlayerId);
            var played = log.OpponentPlays;
            return EncodeAutoState(game, player, state.Facts, played, trace.Temporal(game, player, state.Facts, played),
                log.TurnStep, out _);
        }
    }
}

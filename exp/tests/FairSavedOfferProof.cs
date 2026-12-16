using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifySavedOffers()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string source in new[] { "TIME_036", "TIME_039" })
        {
            Require(Branch(seat, source, "EDR_100t5e").SequenceEqual(Branch(seat, source, "EDR_100t7e")),
                "A hidden enchantment changed the preview or the selected copy.");
            Branch(seat, source, "EDR_100t5e", portal: true);
        }

        foreach (int seat in new[] { 1, 2 })
        {
            VerifyCopiedTaughtTargets(seat);
            VerifyWatfinHandCopy(seat);
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == 1) FairMove(game, trace, t => t is EndTurnTask);
            var enemy = game.CurrentPlayer;
            enemy.BaseMana = 10;
            Generic.SummonBlock(game, (Minion)Entity.FromCard(enemy, Cards.FromId("CS2_231")), -1, null);
            var slime = Add(enemy, "CAP_805", Zone.HAND);
            FairMove(game, trace, t => t.Source == slime);
            var spell = enemy.HandZone.Last();
            FairMove(game, trace, t => t is EndTurnTask);
            game.CurrentPlayer.BaseMana = 10;
            var informant = Add(game.CurrentPlayer, "TIME_036", Zone.HAND);
            FairMove(game, trace, t => t.Source == informant);
            foreach (int reveal in new[] { 0, 1 })
            {
                spell[GameTag.REVEALED] = reveal;
                var state = FairChoiceTemplate(game, seat, trace).Instantiate(3);
                var choice = AutoSearchTasks(state).OfType<ChooseTask>().Single(c =>
                    game.IdEntityDic[c.Choices.Single()].Card.Id == "CAP_805t");
                var copy = state.ApplyLegal(BotAction.From(choice)).Facts.Own.Hand.Last();
                Require(reveal == 1 ? copy.Held?.Single() == "CS2_231" : copy.Held == null,
                    "Only a publicly confirmed resurrection target should be copied.");
            }
        }

        static List<string> Branch(int seat, string source, string gift, bool portal = false)
        {
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == 1) FairMove(game, trace, t => t is EndTurnTask);
            var enemy = game.CurrentPlayer;
            while (enemy.HandZone.Count != 0) enemy.SetasideZone.Add(enemy.HandZone.Remove(0));
            var left = Add(enemy, "CS2_231", Zone.HAND);
            if (portal) Generic.SummonBlock(game, (Minion)Entity.FromCard(enemy, Cards.FromId("EX1_315")), -1, null);
            var right = (Minion)Add(enemy, portal ? "CS2_182" : "CS2_189", Zone.HAND);
            if (!portal) right.Cost = 0;
            right.AttackDamage = 7;
            Generic.AddEnchantmentBlock(game, Cards.FromId(gift), enemy.Hero, right);
            game[PayloadRules.Tracking] = 2;
            FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var card = Add(owner, source, Zone.HAND);
            var early = FairChoiceTemplate(game, seat, trace).Instantiate(3);
            var unseen = early.ApplyLegal(BotAction.From(AutoSearchTasks(early).First(t => t.Source?.Id == card.Id)));
            Require(!unseen.CanExpand && AutoSearchTasks(unseen).Length == 0, "Invented an unseen hand choice.");

            left[GameTag.REVEALED] = 1;
            FairMove(game, trace, t => t.Source == card);
            var (root, events) = SrbEncode(game, trace, seat);
            var rows = new List<string> { JsonSerializer.Serialize(root, AutoJson), JsonSerializer.Serialize(events, AutoJson) };
            var state = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
            var choices = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
            Require(choices.Length == 2, "Lost hand preview choices.");
            foreach (var choice in choices)
            {
                int id = choice.Choices.Single();
                var offer = game.IdEntityDic[id];
                var live = game.CloneExact();
                Apply(live, ChooseTask.Pick(live.CurrentPlayer, id));
                var log = trace.Log(seat).Clone();
                var pending = log.Before(state.FingerprintGame, choice);
                var branch = state.ApplyLegal(BotAction.From(choice));
                var after = branch.FingerprintGame;
                log.After(after, pending);
                var actor = after.CurrentPlayer;
                var hand = actor.Opponent.HandZone;
                Require(actor.HandZone.Count == live.CurrentPlayer.HandZone.Count, "Lost a copied hand preview.");
                Require(hand.Count == 2 && hand[0].Card.Id == left.Card.Id && (hand[1] is Unknown) == (source == "TIME_039") &&
                    !DarkGifts.Has(hand[1]), "Moved a revealed card or exposed a private hand slot or gift.");
                if (offer.Card.Id == "TIME_036t")
                    Require(hand[1].Card.Id == right.Card.Id && hand[1].Cost == (portal ? 4 : 2) &&
                        hand[1].Cost == live.CurrentPlayer.Opponent.HandZone.Last().Cost, "Tax missed the rightmost card.");
                else
                {
                    var copy = (Minion)actor.HandZone.Last();
                    var actual = (Minion)live.CurrentPlayer.HandZone.Last();
                    Require(copy.Card.Id == offer.Card.Id && copy.Cost == actual.Cost && copy.AttackDamage == actual.AttackDamage &&
                        !DarkGifts.Has(copy) && PayloadRules.CopiedFromOpponent(copy), "Wrong hand copy or lineage.");
                    if (offer.Card.Id == right.Card.Id)
                        Require(actual.AttackDamage == 7 && actual.Cost == (portal ? 4 : 0) &&
                            DarkGifts.GiftsOf(actual).Single().Card.Id == gift, "Live hand copy changed.");
                }
                var played = log.OpponentPlays;
                var sample = EncodeAutoState(after, actor, branch.Facts, played, trace.Temporal(after, actor, branch.Facts, played),
                    log.TurnStep, out var pointers);
                rows.Add(JsonSerializer.Serialize(sample, AutoJson));
                rows.Add(JsonSerializer.Serialize(log.Recent(), AutoJson));
                rows.Add(JsonSerializer.Serialize(AutoSearchTasks(branch).Select(t => DescribeAutoAction(t, pointers)).ToArray(), AutoJson));
            }
            Require(owner.Choice != null && right.Cost == (portal ? 2 : 0), "A branch mutated the pending game.");
            return rows;
        }
    }

    private static void VerifyCopiedTaughtTargets(int seat)
    {
        foreach (string id in new[] { "MEND_046t", "TIME_704t" })
        {
            Require(Copy(id, "CORE_CS2_009") == Copy(id, "EX1_154"),
                "Different hidden spells with the same targets changed the copy's visible input.");
            Copy(id, "CS2_005");
        }

        string Copy(string id, string spell)
        {
            var game = FairFixture(CardClass.DRUID);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var enemy = owner.Opponent;
            var original = Add(enemy, id, Zone.HAND);
            var stored = PayloadRules.StoreCard(original, 1, Cards.FromId(spell),
                PayloadPolicy.Copy | PayloadPolicy.Silence | PayloadPolicy.ShowOwner);
            original[GameTag.TAG_SCRIPT_DATA_NUM_1] = stored.Id;
            var friendly = (Minion)Add(owner, "CS2_182", Zone.PLAY);
            var target = (Minion)Add(enemy, "CS2_182", Zone.PLAY);
            var deja = Add(owner, "TIME_039", Zone.HAND);
            FairMove(game, trace, t => t.Source == deja);
            FairMove(game, trace, t => t is ChooseTask choice && game.IdEntityDic[choice.Choices.Single()].Card.Id == id);
            var held = owner.HandZone.Single(c => c.Card.Id == id);
            var token = SrbEncode(game, trace, seat).State.Tokens.Single(t => t.Zone == 3 && t.CardId == id);
            Require(PayloadRules.Entries(held, 1).Single().Controller == enemy &&
                FairCard.SharedComponent(game, original, enemy.PlayerId) == stored && token.CompRoles?.Contains(CompStoredSpell) != true,
                "Copying a taught minion changed who can read its spell.");
            var plays = owner.OptionsForAction(PlayerTaskType.PLAY_CARD, held.Id).Select(BotAction.From).ToArray();
            int[] targets = spell == "CS2_005" ? [0] : [target.Id, friendly.Id];
            Require(plays.Select(p => (p.Target, p.Position)).SequenceEqual(targets.SelectMany(t => new[] { (t, 0), (t, 1) })),
                $"{id}/{spell} seat {seat}: expected two placements for every real target.");
            var root = GumbelTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(37);
            var projected = root.FingerprintGame.IdEntityDic[held.Id];
            Require(PayloadRules.Entries(projected, 1).Length == 0 && projected[GameTag.TAG_SCRIPT_DATA_NUM_1] == 0,
                "Projected copy retained a hidden spell or pointer.");
            Require(root.Actions.Where(a => a.Source == held.Id).SequenceEqual(plays) &&
                root.WithArtificialSeed(1).Actions.Where(a => a.Source == held.Id).SequenceEqual(plays) &&
                root.ForkForSearch(null).Actions.Where(a => a.Source == held.Id).SequenceEqual(plays),
                $"{id} seat {seat}: a masked spell changed the visible target or placement list.");
            foreach (var play in plays)
            {
                Require(TryFindLegalReplayTask(root, play) != null, "Beam lost a legal target.");
                var after = root.Apply(play).FingerprintGame;
                Require(after.CurrentPlayer.BoardZone[play.Position].Id == held.Id && after.CurrentPlayer.Hero.Armor == 0 &&
                    ((Minion)after.IdEntityDic[target.Id]).Health == target.Health &&
                    ((Minion)after.IdEntityDic[friendly.Id]).Health == friendly.Health,
                    "Incorrect placement or hidden spell executed.");
            }
            foreach (IPlayable invalid in new IPlayable[] { owner.Hero, spell == "CS2_005" ? target : null })
            {
                var move = BotAction.From(PlayCardTask.Any(owner, held, invalid, 0, -1));
                Require(TryFindLegalReplayTask(root, move) == null, "Beam invented a legal target.");
                try { root.Apply(move); }
                catch (InvalidOperationException) { continue; }
                throw new InvalidOperationException("Accepted an illegal target.");
            }
            var other = root.Actions.First(a => a.Type == PlayerTaskType.PLAY_CARD && a.Source != held.Id);
            Require(root.Apply(other).Actions.All(a => a.Source != held.Id || a.Target == 0),
                "An old list of targets survived a different action.");
            if (spell == "CORE_CS2_009")
            {
                FairMove(game, trace, plays[0].Matches);
                Require(target.HasTaunt, "The real spell must still resolve on its target.");
            }
            return JsonSerializer.Serialize(token, AutoJson);
        }
    }

    private static void VerifyWatfinHandCopy(int seat)
    {
        var (start, prefix, variant) = WatfinPrefix(3 - seat, "CS2_231", "CS2_200");
        var enemy = start.CurrentPlayer;
        while (enemy.HandZone.Count > 1) enemy.SetasideZone.Add(enemy.HandZone.Remove(0));
        Add(enemy, "CORE_EX1_082", Zone.HAND);
        FairMove(start, prefix, t => t is EndTurnTask);
        start.CurrentPlayer.BaseMana = 10;
        Require(Run(false).SequenceEqual(Run(true)), "TIME_039: a private gift or deck order changed search.");

        List<string> Run(bool reverse)
        {
            var game = start.CloneExact(history: true);
            var trace = prefix.ForkReplay();
            var owner = game.CurrentPlayer;
            var deck = owner.Opponent.DeckZone;
            if (reverse)
            {
                var first = deck[0];
                deck.SetEntity(0, deck[1]);
                deck.SetEntity(1, first);
            }
            string gift = reverse ? "EDR_100t7e" : "EDR_100t5e";
            Generic.AddEnchantmentBlock(game, Cards.FromId(gift), owner.Opponent.Hero, game.IdEntityDic[variant]);
            var spell = Add(owner, "TIME_039", Zone.HAND);
            FairMove(game, trace, t => t.Source == spell);
            var state = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
            var tasks = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
            var world = state.FingerprintGame;
            Require(tasks.Length == 2 && world.CurrentPlayer.Opponent.HandZone.All(c => c is Unknown) &&
                tasks.Select(t => world.IdEntityDic[t.Choices.Single()].Card.Name).Distinct().Count() == 2,
                "TIME_039: expected two distinct displays without hand positions.");
            foreach (var task in tasks)
            {
                int id = task.Choices.Single();
                var offer = game.IdEntityDic[id];
                var copy = state.ApplyLegal(BotAction.From(task)).FingerprintGame.CurrentPlayer.HandZone.Last();
                var actual = game.CloneExact();
                Apply(actual, ChooseTask.Pick(actual.CurrentPlayer, id));
                var held = actual.CurrentPlayer.HandZone.Last();
                Require(held.Card.Name == offer.Card.Name && (offer.Card.Id == WatfinAnswer ?
                    DarkGifts.GiftsOf(held).Single().Card.Id == gift : !DarkGifts.Has(held)), "Live hand copy changed.");
                Require(copy.Card.Name == held.Card.Name && copy.Cost == held.Cost && !DarkGifts.Has(copy) &&
                    copy[PayloadRules.Link] == 0 && !PayloadRules.IsStored(copy),
                    "TIME_039: the selected display lost its name or inherited a hidden gift.");
            }
            var rows = new List<string>();
            RecordChoiceSearch(game, trace, Legal(game, 0), rows);
            return rows;
        }
    }
}

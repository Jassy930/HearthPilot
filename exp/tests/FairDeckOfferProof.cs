using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyDeckOffers()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            VerifyCopiedDefinitions(seat);
            Require(Copy(seat, 7).SequenceEqual(Copy(seat, 9)), "A private deck gift changed the opponent's search.");
            PutOnTop(seat, "CAP_403");
            PutOnTop(seat, "TLC_521");
        }

        static List<string> Copy(int seat, int seed)
        {
            var plain = Enumerable.Repeat("CS2_182", 30).ToArray();
            var deck = plain.ToArray();
            deck[10] = "EDR_487";
            deck[11] = "CS2_189";
            var game = FairFixture(own: seat == 2 ? deck : plain, enemy: seat == 1 ? deck : plain, seed: 41);
            var trace = FairTrace(game);
            if (seat == 1) FairMove(game, trace, t => t is EndTurnTask);
            var foe = game.CurrentPlayer;
            foe.BaseMana = 10;
            var xavius = Add(foe, "EDR_856", Zone.HAND);
            game.SetRandomSeed(seed);
            FairMove(game, trace, t => t.Source == xavius);
            int selected = foe.Choice.Choices.Single(id => game.IdEntityDic[id].Card.Id == "CS2_189");
            string gift = seed == 7 ? "EDR_100t5e" : "EDR_100t7e";
            var friendly = SrbFair(game, foe.PlayerId, 3, trace.Ledger(foe.PlayerId));
            var grant = friendly.ApplyLegal(BotAction.From(ChooseTask.Pick(friendly.FingerprintGame.CurrentPlayer, selected)));
            Require(DarkGifts.GiftsOf(grant.FingerprintGame.IdEntityDic[selected]).Single().Card.Id == gift,
                "The chooser lost its own Dark Gift.");
            FairMove(game, trace, t => t is ChooseTask c && c.Choices.Contains(selected));
            var hidden = foe.DeckZone.Single(c => c.Card.Id == "EDR_487");
            Require(DarkGifts.GiftsOf(hidden).Single().Card.Id == gift, "Wallow did not mirror the private gift.");
            FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var fate = Add(owner, "TIME_432", Zone.HAND);
            FairMove(game, trace, t => t.Source == fate);
            FairMove(game, trace, t => t is ChooseTask);
            var offer = owner.Choice.Choices.Select(id => game.IdEntityDic[id]).Single(c => c.Card.Id == "EDR_487");
            var (root, events) = SrbEncode(game, trace, seat);
            var rows = new List<string> { JsonSerializer.Serialize(root, AutoJson), JsonSerializer.Serialize(events, AutoJson) };
            var template = FairChoiceTemplate(game, seat, trace);
            foreach (int world in new[] { 3, 5 })
            {
                var state = template.Instantiate(world);
                var log = trace.Log(seat).Clone();
                var choice = AutoSearchTasks(state).OfType<ChooseTask>().Single(t => t.Choices.Contains(offer.Id));
                var pending = log.Before(state.FingerprintGame, choice);
                var branch = state.ApplyLegal(BotAction.From(choice));
                var after = branch.FingerprintGame;
                log.After(after, pending);
                var actor = after.CurrentPlayer;
                var played = log.OpponentPlays;
                var sample = EncodeAutoState(after, actor, branch.Facts, played, trace.Temporal(after, actor, branch.Facts, played),
                    log.TurnStep, out var pointers);
                var tasks = AutoSearchTasks(branch);
                rows.Add(JsonSerializer.Serialize(sample, AutoJson));
                rows.Add(JsonSerializer.Serialize(log.Recent(), AutoJson));
                rows.Add(JsonSerializer.Serialize(tasks.Select(t => DescribeAutoAction(t, pointers)).ToArray(), AutoJson));
                var copy = actor.HandZone.Last();
                Require(copy.Card.Id == offer.Card.Id && !DarkGifts.Has(copy), "Opponent's private gift reached the copy.");
                var play = tasks.First(t => t.Source?.Id == copy.Id);
                Require(branch.ApplyLegal(BotAction.From(play)).FingerprintGame.CurrentPlayer.BoardZone.Count == 1,
                    "A hidden gift changed the simulated summon.");
            }
            FairMove(game, trace, t => t is ChooseTask c && c.Choices.Contains(offer.Id));
            var actual = owner.HandZone.Last();
            Require(DarkGifts.GiftsOf(actual).Single().Card.Id == gift, "Live copy lost its grant.");
            FairMove(game, trace, t => t.Source == actual);
            Require(owner.BoardZone.Count == (seed == 7 ? 2 : 1), "Live Wallow play changed.");
            return rows;
        }

        static void PutOnTop(int seat, string source)
        {
            var game = FairFixture(seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var enemy = owner.Opponent;
            while (enemy.DeckZone.Count > 0) enemy.SetasideZone.Add(enemy.DeckZone.Remove(0));
            foreach (string card in new[] { "CS2_182", "CS2_182", "CS2_200" })
                Entity.FromCard(enemy, Cards.FromId(card), zone: enemy.DeckZone);
            var minion = (Minion)enemy.DeckZone.TopCard;
            minion.Cost = 2;
            minion.AttackDamage = 9;
            var spell = Add(owner, source, Zone.HAND);
            FairMove(game, trace, t => t.Source == spell);
            var state = SrbFair(game.CloneExact(), seat, 3, trace.Ledger(seat));
            var world = state.FingerprintGame;
            var choices = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
            var bound = new HashSet<int>();
            foreach (var choice in choices)
            {
                var offer = (Minion)world.IdEntityDic[choice.Choices.Single()];
                int id = offer[DiscoverRealRules.BoundEntity];
                var branch = state.ApplyLegal(BotAction.From(choice)).FingerprintGame;
                var top = (Minion)branch.CurrentPlayer.Opponent.DeckZone.TopCard;
                Require(bound.Add(id) && top.Id == id && top.Card.Id == offer.Card.Id &&
                    top.Cost == offer.Cost && top.AttackDamage == offer.AttackDamage, "Wrong bound topdeck.");
            }
            Require(bound.Count == (source == "TLC_521" ? 3 : 2) && enemy.DeckZone.TopCard == minion,
                "Physical copies were merged, or the live deck changed.");
        }
    }

    private static void VerifyCopiedDefinitions(int seat)
    {
        var (start, prefix, variant) = WatfinPrefix(3 - seat);
        foreach (var definition in new[] {
            Cards.FromId("CORE_EX1_082"),
            GeneratedDefinitionRules.Creation(Cards.FromId("CS2_189"), Cards.FromId("EX1_015")),
            Card.CreateAssembledCard(Cards.FromId("CORE_LOOT_413"), Cards.FromId("CORE_DMF_067"), Cards.FromId("CORE_EX1_110"))
        })
        {
            var before = start.CloneExact(history: true);
            var trace = prefix.ForkReplay();
            var enemy = before.CurrentPlayer;
            var made = Entity.FromCard(enemy, definition, zone: enemy.HandZone);
            ShuffleBack(before, trace, variant);
            ShuffleBack(before, trace, made.Id);
            FairMove(before, trace, t => t is EndTurnTask);
            before.CurrentPlayer.BaseMana = 10;
            bool combo = definition.Id == "CORE_EX1_082";
            foreach (string source in combo ? new[] { "EDR_528" } : new[] { "EDR_528", "BOT_435", "CFM_605" })
                Require(Run(source, false).SequenceEqual(Run(source, true)),
                    $"{source}/{seat}: hidden order or enchantments changed a copied definition or search input.");

            List<string> Run(string source, bool reverse)
            {
                var game = before.CloneExact(history: true);
                var branch = trace.ForkReplay();
                var owner = game.CurrentPlayer;
                var deck = owner.Opponent.DeckZone;
                var changed = game.IdEntityDic[variant];
                var original = game.IdEntityDic[made.Id];
                deck.SetEntity(reverse ? 1 : 0, changed);
                deck.SetEntity(reverse ? 0 : 1, original);
                string gift = reverse ? "EDR_100t7e" : "EDR_100t5e";
                Generic.AddEnchantmentBlock(game, Cards.FromId(gift), owner.Opponent.Hero, changed);
                if (source == "CFM_605") Add(owner, "EX1_563", Zone.HAND);
                if (combo)
                {
                    var coin = Add(owner, "GAME_005", Zone.HAND);
                    FairMove(game, branch, t => t.Source == coin);
                    game.SetRandomSeed(reverse ? 204 : 29);
                }
                var spell = Add(owner, source, Zone.HAND);
                FairMove(game, branch, t => t.Source == spell);
                var legal = Legal(game, 0);
                var choices = AutoChoiceTasks(legal).Cast<ChooseTask>().ToArray();
                var shown = SrbEncode(game, branch, seat).State.Tokens.Where(t => t.Zone == 8).ToArray();
                Require(choices.Length == 2 && shown.Length == 2 && shown.Count(t => t.CardId == "CORE_EX1_082") == (combo ? 2 : 1) &&
                    game.IdEntityDic[owner.Choice.Choices[reverse ? 1 : 0]].Card.Name == changed.Card.Name,
                    $"{source}: missing the visible Watfin definition.");
                var state = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, branch).Instantiate(3);
                Require(state.FingerprintGame.CurrentPlayer.Opponent.DeckZone.All(c => c is Unknown),
                    "A fresh copy exposed an original deck slot.");
                for (int i = 0; i < choices.Length; i++)
                {
                    int id = choices[i].Choices.Single();
                    var offer = game.IdEntityDic[id];
                    bool modified = offer.Card.Id == WatfinAnswer;
                    var expected = modified ? changed.Card : definition;
                    string[] parts = definition.Id == "CATA_470t1" ? ["CS2_189", "EX1_015"] : ["CORE_DMF_067", "CORE_EX1_110"];
                    Require(offer.Card.Name == expected.Name && offer.Card.Text == expected.Text && offer.Cost == expected.Cost &&
                        (modified || combo ? shown[i].CompIds == null : shown[i].CompIds?.SequenceEqual(parts) == true),
                        $"{source}: lost the displayed name, recipe or printed cost.");
                    var actual = game.CloneExact();
                    Apply(actual, ChooseTask.Pick(actual.CurrentPlayer, id));
                    var next = state.ApplyLegal(BotAction.From(choices[i]));
                    var simulated = next.FingerprintGame;
                    foreach (var copy in new[] { actual.CurrentPlayer.HandZone.Last(), simulated.CurrentPlayer.HandZone.Last() })
                        Require(copy.Id == id && AutoCardId(copy) == shown[i].CardId && copy.Card.Name == expected.Name &&
                            copy.Card.Text == expected.Text && copy.Cost == expected.Cost && (combo ?
                                DarkGifts.GiftsOf(copy).Single().Card.Id == (modified ? "EDR_100t5e" : "EDR_100te") : !DarkGifts.Has(copy)),
                            $"{source}: copy lost its recipe or inherited a private modifier.");
                    if (expected.Id == "CATA_470t1")
                    {
                        var play = AutoSearchTasks(next).First(t => t.Source?.Id == id && t.ActionTarget == simulated.CurrentPlayer.Opponent.Hero);
                        var after = next.ApplyLegal(BotAction.From(play)).FingerprintGame.CurrentPlayer;
                        Require(after.Opponent.Hero.Health == owner.Opponent.Hero.Health - 1 && after.HandZone.Count == owner.HandZone.Count + 1,
                            "The copied creation must deal one damage and draw a card.");
                    }
                }
                var rows = new List<string>();
                RecordChoiceSearch(game, branch, legal, rows);
                Require(deck.Count == 2 && deck[reverse ? 1 : 0].Id == variant && DarkGifts.GiftsOf(changed).Single().Card.Id == gift,
                    "Copying or projecting a choice mutated its source.");
                return rows;
            }
        }
    }
}

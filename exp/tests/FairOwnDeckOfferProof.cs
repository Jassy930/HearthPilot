using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static string[] RogueOfferDeck(int seat, string source)
    {
        var list = LocalDecks.PlayerCoreStarterDecks.Single(d => d.Id == "player-core-rogue").CardIds;
        list.Remove("TLC_515");
        list.Remove("CORE_EX1_129");
        list.RemoveAll(c => c == "CORE_EX1_134");
        list.InsertRange(0, new[] { source, "CORE_EX1_129" });
        list.Insert(seat == 1 ? 4 : 5, "CORE_EX1_134");
        list.Insert(19, "CORE_EX1_134");
        return list.ToArray();
    }

    private static void VerifyDirectDeckOffers()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string source in new[] { "EDR_856", "CORE_DS1_184" })
            Require(Draw(seat, source, false).SequenceEqual(Draw(seat, source, true)),
                "A direct offer's entity number determined a simulated draw: " + source);

        static List<string> Draw(int seat, string source, bool swap)
        {
            bool gifted = source == "EDR_856";
            var game = FairFixture(CardClass.ROGUE, RogueOfferDeck(seat, source), seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var deck = owner.DeckZone;
            var top = deck.TopCard;
            var other = deck.First(c => c.Card.Id == top.Card.Id);
            Require(top != other && top.Card.Id == "CORE_EX1_134", "Missing duplicate behind a direct offer.");
            if (!gifted)
                foreach (var card in new[] { (Minion)top, (Minion)other }) { card.Cost = 2; card.AttackDamage = 9; }
            int fan = owner.HandZone.Single(c => c.Card.Id == "CORE_EX1_129").Id;
            if (swap)
            {
                deck.SetEntity(Array.IndexOf(deck.ToArray(), other), top);
                deck.SetEntity(deck.Count - 1, other);
            }
            game.SetRandomSeed(gifted ? 1 : 7);
            FairMove(game, trace, t => t.Source?.Card.Id == source);
            int[] ids = owner.Choice.Choices.ToArray();
            int agent = (swap == gifted ? other : top).Id;
            Require(ids.Length == 3 && ids.Contains(agent), "Expected opposite copies in the offer.");
            var (root, events) = SrbEncode(game, trace, seat);
            var rows = new List<string> { JsonSerializer.Serialize(root, AutoJson), JsonSerializer.Serialize(events, AutoJson) };
            var grants = ids.Select(id => gifted ? game.IdEntityDic[game.IdEntityDic[id][GameTag.DARK_GIFT_ENTITY]].Card.Id : "").ToArray();
            rows.AddRange(grants);
            var old = deck.Select(c => c.Id).ToArray();
            var hidden = FairChoiceTemplate(game, 3 - seat, trace).Instantiate(3).FingerprintGame;
            Require(hidden.CurrentPlayer.DeckZone.All(c => c is Unknown), "The opponent saw a direct offer.");
            var template = FairChoiceTemplate(gifted ? Game.LoadSnapshot(game.SaveSnapshot()) : game.CloneExact(), seat, trace);
            foreach (int seed in new[] { 3, 5, 7, 11, 13, 17 })
            {
                var state = template.Instantiate(seed);
                var player = state.FingerprintGame.CurrentPlayer;
                var choices = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
                Require(player.Choice.Choices.SequenceEqual(ids) && choices.Length == ids.Length &&
                    player.DeckZone.Select(c => c.Id).Distinct().Count() == deck.Count, "Direct offer identity changed.");
                for (int i = 0; i < ids.Length; i++)
                {
                    var task = choices.Single(t => t.Choices.Contains(ids[i]));
                    var next = state.ApplyLegal(BotAction.From(task));
                    var picked = next.FingerprintGame.CurrentPlayer.HandZone.Last();
                    Require(picked.Id == ids[i] && (!gifted || DarkGifts.GiftsOf(picked).Single().Card.Id ==
                        DarkGifts.Registry.Single(g => g.SpellId == grants[i]).EnchantmentId), "Direct draw or gift pairing changed.");
                    if (!gifted && picked.Id == agent)
                        Require(picked is Minion { Cost: 2, AttackDamage: 9 }, "Tracking lost the displayed modifiers.");
                    Require(ids.Where(id => id != picked.Id).All(id => !DarkGifts.Has(next.FingerprintGame.IdEntityDic[id])),
                        "A rejected offer received a gift.");
                    var play = AutoSearchTasks(next).First(t => t.Source?.Id == fan);
                    var drawn = next.ApplyLegal(BotAction.From(play)).FingerprintGame.CurrentPlayer.HandZone.Last();
                    rows.Add(drawn.Card.Id);
                }
                rows.AddRange(player.DeckZone.Select(c => c.Card.Id));
            }
            Require(owner.Choice.Choices.SequenceEqual(ids) && deck.Select(c => c.Id).SequenceEqual(old),
                "Sampling a direct offer changed the actual deck.");
            if (gifted)
            {
                Require(game.IdEntityDic[owner.Choice.SourceId].Card.Id == "EDR_102t", "Missing Dark Gift executor.");
                int chosen = ids.Single(id => game.IdEntityDic[game.IdEntityDic[id][GameTag.DARK_GIFT_ENTITY]].Card.Id == "EDR_100t5");
                FairMove(game, trace, t => t is ChooseTask c && c.Choices.Contains(chosen));
                var otherSeat = FairChoiceTemplate(game, 3 - seat, trace).Instantiate(3).FingerprintGame;
                Require(otherSeat.CurrentPlayer.HandZone.All(c => c is Unknown) &&
                    otherSeat.CurrentPlayer.DeckZone.All(c => c is Unknown), "Gift visible to the opposing seat.");
                var rebuilt = FairChoiceTemplate(game, seat, trace).Instantiate(3);
                var held = rebuilt.FingerprintGame.CurrentPlayer.HandZone.Last();
                Require(held.Id == chosen && DarkGifts.GiftsOf(held).Single().Card.Id == "EDR_100t5e",
                    "The actual pick lost its gift in a new search.");
                if (!swap) SelectGiftedCard(game.CloneExact(history: true), trace.ForkReplay(), chosen,
                    ids.First(id => id != chosen));
                var play = AutoSearchTasks(rebuilt).First(t => t.Source?.Id == chosen);
                var result = rebuilt.ApplyLegal(BotAction.From(play)).FingerprintGame.CurrentPlayer;
                FairMove(game, trace, t => BotAction.From(play).Equals(BotAction.From(t)));
                Require(result.BoardZone.Count(c => c.Card.Id == held.Card.Id) == 2 &&
                    owner.BoardZone.Select(c => c.Card.Id).SequenceEqual(result.BoardZone.Select(c => c.Card.Id)),
                    $"Living Nightmare mismatch: live {string.Join(",", owner.BoardZone.Select(c => c.Card.Id))}, " +
                    $"simulated {string.Join(",", result.BoardZone.Select(c => c.Card.Id))}.");
            }
            return rows;
        }

        static void SelectGiftedCard(Game game, AutoMatchTrace trace, int chosen, int rejected)
        {
            var owner = game.CurrentPlayer;
            Generic.Draw(owner, game.IdEntityDic[rejected]);
            var agent = Add(owner, "CATA_200", Zone.HAND);
            FairMove(game, trace, t => t.Source == agent);
            Require(owner.Choice.ChoiceType == ChoiceType.TARGET && new[] { chosen, rejected }.All(id =>
                owner.Choice.Choices.Contains(id) && game.IdEntityDic[id][GameTag.DARK_GIFT_ENTITY] != 0),
                "Expected the previous gift links on both hand targets.");
            var saved = game.SaveSnapshot();
            var root = GumbelTemplate(Game.LoadSnapshot(saved), owner.PlayerId, trace).Instantiate(3);
            var view = root.FingerprintGame;
            Require(root.CanExpand && view.CurrentPlayer.HandZone.All(c => c[GameTag.DARK_GIFT_ENTITY] == 0) &&
                !DarkGifts.Has(view.IdEntityDic[rejected]) &&
                DarkGifts.GiftsOf(view.IdEntityDic[chosen]).Single().Card.Id == "EDR_100t5e",
                "Only the selected gift enchantment should survive.");
            foreach (ChooseTask action in Legal(game, 0))
            {
                int id = action.Choices.Single();
                var after = root.Apply(BotAction.From(action)).FingerprintGame;
                var card = after.IdEntityDic[id];
                Require(after.CurrentPlayer.Choice == null && card.Card.Id == "GAME_005" && card.Cost == 0 &&
                    card.ZonePosition == game.IdEntityDic[id].ZonePosition && !DarkGifts.Has(after.IdEntityDic[rejected]) &&
                    (id == chosen || DarkGifts.GiftsOf(after.IdEntityDic[chosen]).Single().Card.Id == "EDR_100t5e"),
                    "Agent changed the wrong hand slot or lost the unselected gift.");
            }
            Require(saved.SequenceEqual(game.SaveSnapshot()), "The search changed the original pending choice.");
        }
    }

    private static void VerifyOwnDeckProxies()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string source in new[] { "JAIL_734", "TIME_701", "CATA_591", "TLC_451", "TIME_432" })
        {
            var list = Enumerable.Repeat("CS2_182", 30).ToArray();
            list[10] = "CS2_231";
            list[11] = "CS2_200";
            var game = FairFixture(own: list, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var marked = (Minion)owner.DeckZone.Single(c => c.Card.Id == "CS2_200");
            Generic.AddEnchantmentBlock(game, Cards.FromId("EDR_100t5e"), owner.Hero, marked);
            marked.Cost = 4;
            marked.AttackDamage = 9;
            marked.HasTaunt = true;
            var play = Add(owner, source, Zone.HAND);
            FairMove(game, trace, t => t.Source == play);
            if (source == "CATA_591")
            {
                FairMove(game, trace, t => t is EndTurnTask);
                FairMove(game, trace, t => t is EndTurnTask);
            }
            var state = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(5);
            var world = state.FingerprintGame;
            var picks = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
            var offered = picks.Select(t => world.IdEntityDic[t.Choices.Single()]).ToArray();
            var bindings = offered.Select(c => c[DiscoverRealRules.BoundEntity]).ToArray();
            Require(bindings.Distinct().Count() == 3 && picks.Length == 3, "Missing distinct proxy bindings: " + source);
            foreach (var task in picks)
            {
                var offer = world.IdEntityDic[task.Choices.Single()];
                int bound = offer[DiscoverRealRules.BoundEntity];
                var branch = state.ApplyLegal(BotAction.From(task));
                var after = branch.FingerprintGame;
                var actor = after.CurrentPlayer;
                var picked = actor.HandZone.Last();
                bool copy = source == "TIME_432";
                bool destroy = source == "CATA_591";
                Require((copy ? picked.Id != bound : picked.Id == bound) && picked.Card.Id == offer.Card.Id && !DarkGifts.Has(picked) &&
                    actor.DeckZone.Count == owner.DeckZone.Count - (copy ? 0 : destroy ? 3 : 1),
                    "Wrong simulated draw, copy or hidden gift: " + source);
                if (picked.Card.Id == marked.Card.Id)
                {
                    var live = game.CloneExact();
                    Apply(live, ChooseTask.Pick(live.CurrentPlayer, offer.Id));
                    Require(DarkGifts.Has(live.CurrentPlayer.HandZone.Last()), "Lost the original gift: " + source);
                    Require(picked is Minion { AttackDamage: 9, HasTaunt: true } && picked.Cost == (destroy ? 1 : 4),
                        "Displayed stats or discount lost: " + source);
                }
                if (copy) Require(actor.Choice?.Choices.All(id => after.IdEntityDic[id] is Unknown) == true &&
                    AutoSearchTasks(branch).Length == 0, "Fate guessed a future enemy offer.");
                var rejected = bindings.Where(id => id != bound).Order().ToArray();
                if (destroy) Require(rejected.All(id => after.IdEntityDic[id].Zone == actor.GraveyardZone),
                    "Geddon destroyed the wrong cards.");
                if (source == "TIME_701") Require(actor.DeckZone.Take(2).Select(c => c.Id).Order().SequenceEqual(rejected),
                    "Waveshaping did not bottom the two displayed rejections.");
                if (source == "TLC_451") Require(TemporaryRules.IsTemporary(picked) &&
                    branch.ForReplyEndTurn().FingerprintGame.IdEntityDic[picked.Id].Zone.Type != Zone.HAND,
                    "Cursed Catacombs lost the Temporary boundary.");
            }
            Require(DarkGifts.Has(marked) && marked.Zone == owner.DeckZone && owner.Choice.Choices.Count == 3,
                "Search mutated a live offer: " + source);
        }
    }

    private static void VerifyCultistMap()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            Require(Draw(seat, false).SequenceEqual(Draw(seat, true)),
                "A hidden duplicate in a rejected offer changed the next simulated draw.");
            Require(Draw(seat, false, true).SequenceEqual(Draw(seat, true, true)),
                "A hidden enchantment identified a physical copy behind an offer.");
            Retained(seat);
            foreach (int size in new[] { 1, 2, 3, 4 }) Dredge(seat, size, false);
            Dredge(seat, 2, true);
        }

        static void Dredge(int seat, int size, bool retained)
        {
            var list = Enumerable.Repeat("CS2_182", 30).ToArray();
            if (retained) { list[^2] = "CS2_200"; list[^3] = "CS2_231"; }
            var game = FairFixture(CardClass.PALADIN, list, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var deck = owner.DeckZone;
            while (deck.Count > size + (retained ? 1 : 0))
                owner.SetasideZone.Add(deck.Remove(deck.Count - 1));
            for (int i = 0; i < size; i++)
            {
                var card = (Minion)deck[i];
                card.Cost = i;
                card.AttackDamage = 10 + i;
                card.BaseHealth = 12 + i;
                card.HasTaunt = i == 1;
            }
            int held = 0;
            if (retained)
            {
                var map = Add(owner, "TLC_515", Zone.HAND);
                FairMove(game, trace, t => t.Source == map);
                FairMove(game, trace, t => t is ChooseTask c && game.IdEntityDic[c.Choices.Single()].Card.Id == "CS2_231");
                held = owner.HandZone.Last().Id;
            }
            var body = Add(owner, "TSC_030", Zone.HAND);
            FairMove(game, trace, t => t.Source == body);
            var target = (Minion)Entity.FromCard(owner.Opponent, Cards.FromId("CS2_200"));
            Generic.SummonBlock(game, target, -1, null);
            FairMove(game, trace, t => t.Source == body && t.Target == target);
            var ids = owner.Choice.Choices.ToArray();
            Require(ids.Length == Math.Min(size, 3), "Wrong number of bottom cards.");
            var state = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
            var world = state.FingerprintGame;
            var choices = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
            Require(choices.Length == ids.Length, "Dredge choices collapsed.");
            // 在已经实例化的副本上复用已知槽位，不应再占匿名位或重置牌面。
            var known = world.CloneExact();
            foreach (int id in ids) known.IdEntityDic[id].NativeTags.Remove(DiscoverRealRules.BoundEntity);
            FairBotState.BindDeckOffers(known.CurrentPlayer, ids.Select(id => (id, false)).ToList(),
                new(), new(), new(), new Random(5));
            var otherSeat = new HashSet<string>();
            for (int i = 0; i < ids.Length; i++)
            {
                var slot = (Minion)world.CurrentPlayer.DeckZone[i];
                Require(known.IdEntityDic[ids[i]][DiscoverRealRules.BoundEntity] == slot.Id,
                    "Dredge failed to reuse an already visible bottom slot.");
                Require(slot.Id == world.IdEntityDic[ids[i]][DiscoverRealRules.BoundEntity] && slot.Cost == i &&
                    slot.AttackDamage == 10 + i && slot.BaseHealth == 12 + i && slot.HasTaunt == (i == 1),
                    "The displayed bottom slot was lost or reused.");
                var next = state.ApplyLegal(BotAction.From(choices.Single(t => t.Choices.Contains(ids[i]))));
                Require(next.FingerprintGame.CurrentPlayer.DeckZone.TopCard.Id == slot.Id, "Dredge moved a different card.");
                if (retained)
                {
                    var play = AutoSearchTasks(next).First(t => t.Source?.Id == held);
                    var again = next.ApplyLegal(BotAction.From(play));
                    // PutOnTop 先移出再放回，只有另一项的原驻留仍有效。
                    var live = game.CloneExact();
                    Apply(live, ChooseTask.Pick(live.CurrentPlayer, ids[i]));
                    Apply(live, live.CurrentPlayer.Options().First(t => t.Source?.Id == held));
                    var expected = live.IdEntityDic[live.CurrentPlayer.Choice.Choices.Single()].Card.Id;
                    var last = AutoSearchTasks(again).OfType<ChooseTask>().Single().Choices.Single();
                    Require(again.FingerprintGame.IdEntityDic[last].Card.Id == expected && expected != slot.Card.Id,
                        "Dredge changed which original map residence survived.");
                    Reopen(ids[i], expected);
                }
                var attack = AutoSearchTasks(next).First(t => t.Source?.Card.Id == "TSC_030t2" && t.Target?.Id == target.Id);
                var drawn = next.ApplyLegal(BotAction.From(attack)).FingerprintGame.CurrentPlayer.HandZone.Last();
                Require(drawn.Id == slot.Id && drawn.Cost == i, "The claw drew the wrong duplicate.");
                if (!retained && size == 4)
                {
                    var live = game.CloneExact(history: false);
                    Apply(live, ChooseTask.Pick(live.CurrentPlayer, ids[i]));
                    var loaded = Game.LoadSnapshot(live.SaveSnapshot());
                    var fresh = FairChoiceTemplate(loaded, seat, FairTrace(loaded)).Instantiate(5);
                    var top = fresh.FingerprintGame.CurrentPlayer.DeckZone.TopCard;
                    Require(top is Minion m && m.Cost == i && m.AttackDamage == 10 + i && m.BaseHealth == 12 + i &&
                        m.HasTaunt == (i == 1), "Dredge lost a displayed duplicate without a map or event log.");
                }
            }
            if (retained) Require(otherSeat.Count == 1, "A private Dredge pick changed the other seat's input.");

            void Reopen(int selected, string survivor)
            {
                var live = game.CloneExact(history: true);
                var log = trace.ForkReplay();
                var shown = (Minion)game.IdEntityDic[selected];
                FairMove(live, log, t => t is ChooseTask c && c.Choices.Contains(selected));
                var saved = live.SaveSnapshot();
                var restored = Game.LoadSnapshot(saved);
                var (input, events) = SrbEncode(restored, log, 3 - seat);
                otherSeat.Add(JsonSerializer.Serialize(new { input, events }, AutoJson));
                var other = FairChoiceTemplate(restored, 3 - seat, log).Instantiate(3).FingerprintGame;
                Require(other.CurrentPlayer.DeckZone.All(c => c is Unknown) &&
                    live.HistoryFacts.Query.Discoveries().Count() == game.HistoryFacts.Query.Discoveries().Count(),
                    "Dredge revealed the deck or triggered a Discover.");
                // 冷克隆只扰动暗区，展示和历史不变。搜索不能跟随实物、原先绑定或暗序。
                var cold = live.CloneExact(history: false);
                var deck = cold.CurrentPlayer.DeckZone;
                var bottom = deck[0];
                deck.SetEntity(0, deck[1]);
                deck.SetEntity(1, bottom);
                ((Minion)deck[0]).AttackDamage = 20;
                foreach (var root in new[] { live, cold, restored })
                {
                    var template = FairChoiceTemplate(root, seat, log);
                    foreach (int seed in new[] { 3, 5, 7, 11 })
                    {
                        var fresh = template.Instantiate(seed);
                        CheckMap(fresh);
                        Require(ids.All(id => !fresh.FingerprintGame.IdEntityDic.TryGetValue(id, out var previous) ||
                            previous[DiscoverRealRules.BoundEntity] == 0), "A retired Dredge proxy kept its original binding.");
                        var attack = AutoSearchTasks(fresh).First(t => t.Source?.Card.Id == "TSC_030t2" && t.Target?.Id == target.Id);
                        var drawn = fresh.ApplyLegal(BotAction.From(attack)).FingerprintGame.CurrentPlayer.HandZone.Last();
                        Require(drawn is Minion card && card.Card.Id == shown.Card.Id && card.Cost == shown.Cost &&
                            card.AttackDamage == shown.AttackDamage && card.BaseHealth == shown.BaseHealth && card.HasTaunt == shown.HasTaunt,
                            "A new root lost the owner's observed Dredge draw.");
                    }
                }
                Require(saved.SequenceEqual(live.SaveSnapshot()), "Dredge reconstruction mutated the live game.");
                var shuffled = live.CloneExact();
                shuffled.CurrentPlayer.DeckZone.Shuffle();
                CheckShuffled(shuffled);
                FairMove(live, log, t => t.Source?.Card.Id == "TSC_030t2" && t.Target?.Id == target.Id);
                var player = live.CurrentPlayer;
                var top = player.HandZone.Last();
                Require(top.Card.Id == shown.Card.Id, "The live claw missed the selected card.");
                CheckMap(FairChoiceTemplate(live, seat, log).Instantiate(3));
                var remaining = Generic.Draw(player);
                Require(remaining.Card.Id == survivor && Generic.ShuffleIntoDeck(player, player.Hero, player.HandZone.Remove(remaining)),
                    "Failed to draw and shuffle back the last surviving offer.");
                CheckExpired(Game.LoadSnapshot(live.SaveSnapshot()));

                var automatic = game.CloneExact();
                Require(automatic.AnswerAutonomous(new(automatic.CurrentPlayer.Choice.DecisionId,
                    automatic.CurrentPlayer.Id, new[] { selected }), out _), "Automatic Dredge answer failed.");
                CheckExpired(automatic);

                void CheckExpired(Game current)
                {
                    var fresh = FairChoiceTemplate(current, seat, FairTrace(current)).Instantiate(3);
                    var play = AutoSearchTasks(fresh).First(t => t.Source?.Id == held);
                    Require(fresh.ApplyLegal(BotAction.From(play)).FingerprintGame.CurrentPlayer.Choice == null,
                        "An expired or unobserved Dredge restored a private map choice.");
                }

                void CheckShuffled(Game current)
                {
                    var template = FairChoiceTemplate(current, seat, log);
                    var worlds = new[] { 3, 5, 7, 11, 13, 17 }.Select(template.Instantiate).ToArray();
                    Require(worlds.Any(w => w.FingerprintGame.CurrentPlayer.DeckZone.TopCard.Card.Id == survivor),
                        "Dredge pinned a card after shuffling.");
                    foreach (var fresh in worlds) CheckMap(fresh);
                }

                void CheckMap(FairBotState fresh)
                {
                    var play = AutoSearchTasks(fresh).First(t => t.Source?.Id == held);
                    var follow = fresh.ApplyLegal(BotAction.From(play));
                    var picks = AutoSearchTasks(follow).OfType<ChooseTask>().ToArray();
                    Require(picks.Length == 1 && follow.FingerprintGame.IdEntityDic[picks[0].Choices.Single()].Card.Id == survivor,
                        "A fresh Dredge root lost the surviving map offer or restored an expired residence.");
                    var delivered = follow.ApplyLegal(BotAction.From(picks[0])).FingerprintGame.CurrentPlayer;
                    Require(delivered.HandZone.Last().Card.Id == survivor, "The surviving map offer drew another card.");
                }
            }
        }

        static List<string> Draw(int seat, bool swap, bool gift = false)
        {
            var game = FairFixture(CardClass.ROGUE, RogueOfferDeck(seat, "TLC_515"), seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var fan = owner.HandZone.Single(c => c.Card.Id == "CORE_EX1_129");
            var deck = owner.DeckZone;
            var top = deck.TopCard;
            var other = deck.First(c => c.Card.Id == top.Card.Id);
            Require(top.Card.Id == "CORE_EX1_134" && other != top, "Expected two copies of SI:7 Agent.");
            if (gift) Generic.AddEnchantmentBlock(game, Cards.FromId("EDR_100t5e"), owner.Hero, top);
            // 只交换同名实体，卡号序列、已知余牌和本人三个候选完全不变。
            if (swap)
            {
                deck.SetEntity(Array.IndexOf(deck.ToArray(), other), top);
                deck.SetEntity(deck.Count - 1, other);
            }
            game.SetRandomSeed(12);
            FairMove(game, trace, t => t.Source?.Card.Id == "TLC_515");
            var offers = owner.Choice.Choices.Select(i => game.IdEntityDic[i]).ToArray();
            var agent = offers.Single(c => c.Card.Id == top.Card.Id);
            Require((agent[DiscoverRealRules.BoundEntity] == top.Id) == swap, "Expected different hidden bindings.");
            var pick = gift ? agent : offers.Single(c => c.Card.Id == "CORE_CS2_076");
            var (root, events) = SrbEncode(game, trace, seat);
            var rows = new List<string> { JsonSerializer.Serialize(root, AutoJson), JsonSerializer.Serialize(events, AutoJson) };
            var template = FairChoiceTemplate(game, seat, trace);
            foreach (int seed in new[] { 3, 5, 7, 11 })
            {
                var state = template.Instantiate(seed);
                var world = state.FingerprintGame;
                var slots = new HashSet<int>();
                foreach (var offer in offers)
                {
                    var bound = world.IdEntityDic[world.IdEntityDic[offer.Id][DiscoverRealRules.BoundEntity]];
                    Require(slots.Add(bound.Id) && bound.Zone == world.CurrentPlayer.DeckZone && bound.Card.Id == offer.Card.Id
                        && bound.Cost == offer.Cost && !DarkGifts.Has(bound), "Deck offer used a hidden or shared original.");
                }
                var log = trace.Log(seat).Clone();
                Take(AutoSearchTasks(state).OfType<ChooseTask>().Single(t => t.Choices.Contains(pick.Id)));
                var selected = state.FingerprintGame.CurrentPlayer.HandZone.Last();
                Require(selected.Card.Id == pick.Card.Id && !DarkGifts.Has(selected), "Wrong displayed card or hidden gift.");
                Take(AutoSearchTasks(state).First(t => t.Source?.Id == (gift ? selected.Id : fan.Id)));
                if (gift)
                {
                    Require(state.FingerprintGame.CurrentPlayer.BoardZone.Count == 1, "Hidden gift summoned a copy.");
                    var choices = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
                    Require(choices.Length == 2, "Playing the chosen card lost the rejected choices.");
                    Take(choices[0]);
                }
                var end = state.ForReplyEndTurn();
                int unknown = end.FingerprintGame.CurrentPlayer.HandZone.Count(c => c is Unknown);
                var reply = end.Determinize(Enumerable.Repeat("CS2_182", unknown).ToArray(), 7).ForReply(keepDeckOrder: true);
                Require(reply.Facts.Opponent.Hand.All(c => c.Unknown) && reply.Facts.Opponent.DeckUpgraded.Count == 0,
                    "The other seat inherited a private hand or deck effect.");

                void Take(PlayerTask task)
                {
                    var pending = log.Before(state.FingerprintGame, task);
                    state = state.ApplyLegal(BotAction.From(task));
                    var after = state.FingerprintGame;
                    log.After(after, pending);
                    var played = log.OpponentPlays;
                    var sample = EncodeAutoState(after, after.CurrentPlayer, state.Facts, played,
                        trace.Temporal(after, after.CurrentPlayer, state.Facts, played), log.TurnStep, out var pointers);
                    rows.Add(JsonSerializer.Serialize(sample, AutoJson));
                    rows.Add(JsonSerializer.Serialize(log.Recent(), AutoJson));
                    rows.Add(JsonSerializer.Serialize(AutoSearchTasks(state).Select(t => DescribeAutoAction(t, pointers)), AutoJson));
                }
            }
            Require(owner.Choice != null && DarkGifts.Has(top) == gift, "Projection changed a live offer.");
            FairMove(game, trace, t => t is ChooseTask choice && choice.Choices.Contains(pick.Id));
            Require(DarkGifts.Has(owner.HandZone.Last()) == (gift && swap), "Live draw lost the real binding.");
            return rows;
        }

        static void Retained(int seat)
        {
            var deck = Enumerable.Repeat("CS2_182", 30).ToArray();
            deck[10] = "CS2_231";
            deck[11] = "CS2_200";
            var game = FairFixture(CardClass.ROGUE, deck, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var changed = (Minion)owner.DeckZone.Single(c => c.Card.Id == "CS2_200");
            changed.Cost = 2;
            changed.AttackDamage = 9;
            var map = Add(owner, "TLC_515", Zone.HAND);
            FairMove(game, trace, t => t.Source == map);
            var offers = owner.Choice.Choices.Select(i => game.IdEntityDic[i]).ToArray();
            var pick = offers.Single(c => c.Card.Id == "CS2_231");
            var rejected = offers.Where(c => c != pick).Select(c => c.Card.Id).ToArray();
            FairMove(game, trace, t => t is ChooseTask choice && choice.Choices.Contains(pick.Id));
            var held = owner.HandZone.Last();
            var template = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace);
            foreach (int seed in new[] { 3, 5 })
            {
                var state = template.Instantiate(seed);
                var branch = state.ApplyLegal(BotAction.From(AutoSearchTasks(state).First(t => t.Source?.Id == held.Id)));
                CheckChoices(branch);
            }

            var moved = game.CloneExact();
            var player = moved.CurrentPlayer;
            Generic.Draw(player, moved.IdEntityDic[changed.Id]);
            var afterDraw = PlayHeld(moved);
            Require(afterDraw.CurrentPlayer.Choice?.Choices.Single() is int remaining &&
                afterDraw.IdEntityDic[remaining].Card.Id == "CS2_182", "A drawn rejection was offered again.");

            // 后一次展示同一张已知唯一的随从，不能在模拟牌库里凭空多出一张。
            var prompt = game.CloneExact();
            var lord = Add(prompt.CurrentPlayer, "EDR_856", Zone.HAND);
            prompt.SetRandomSeed(1);
            Apply(prompt, prompt.CurrentPlayer.Options().First(t => t.Source == lord));
            var both = FairChoiceTemplate(prompt, seat, trace).Instantiate(3);
            Require(both.FingerprintGame.CurrentPlayer.DeckZone.Count(c => c.Card.Id == changed.Card.Id) == 1,
                "A repeated direct offer duplicated a known map rejection.");
            var grant = AutoSearchTasks(both).OfType<ChooseTask>().Single(t => t.Choices.Contains(changed.Id));
            var chosen = both.ApplyLegal(BotAction.From(grant));
            var play = AutoSearchTasks(chosen).First(t => t.Source?.Id == held.Id);
            var again = chosen.ApplyLegal(BotAction.From(play)).FingerprintGame;
            Require(again.CurrentPlayer.Choice?.Choices.Single() is int last && again.IdEntityDic[last].Card.Id == "CS2_182",
                "Drawing a visible map rejection through a gift failed to consume its residence.");

            var bounced = game.CloneExact();
            var other = bounced.CurrentPlayer;
            other.SetasideZone.Add(other.HandZone.Remove(bounced.IdEntityDic[held.Id]));
            Generic.AddHandPhase(other, other.SetasideZone.Remove(bounced.IdEntityDic[held.Id]));
            Require(PlayHeld(bounced).CurrentPlayer.Choice == null, "A second hand residence reused an expired map.");

            FairMove(game, trace, t => t.Source == held);
            Require(owner.Choice.Choices.Select(id => game.IdEntityDic[id].Card.Id).SequenceEqual(rejected),
                "A simulated response mutated the real map.");
            CheckChoices(FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(5));

            Game PlayHeld(Game current)
            {
                var view = FairChoiceTemplate(current, seat, trace).Instantiate(3);
                return view.ApplyLegal(BotAction.From(AutoSearchTasks(view).First(t => t.Source?.Id == held.Id))).FingerprintGame;
            }

            void CheckChoices(FairBotState branch)
            {
                var world = branch.FingerprintGame;
                var options = AutoSearchTasks(branch).OfType<ChooseTask>().ToArray();
                Require(options.Select(t => world.IdEntityDic[t.Choices.Single()].Card.Id).SequenceEqual(rejected),
                    "The first choice lost its two known follow-up offers.");
                foreach (var task in options)
                {
                    var offer = world.IdEntityDic[task.Choices.Single()];
                    var next = branch.ApplyLegal(BotAction.From(task));
                    var player = next.FingerprintGame.CurrentPlayer;
                    var drawn = (Minion)player.HandZone.Last();
                    Require(drawn.Id == offer[DiscoverRealRules.BoundEntity] && drawn.Card.Id == offer.Card.Id &&
                        player.DeckZone.Count == owner.DeckZone.Count - 1 &&
                        (drawn.Card.Id != changed.Card.Id || drawn.Cost == 2 && drawn.AttackDamage == 9),
                        "The follow-up must draw the displayed card with its observed modifiers.");
                }
            }
        }
    }
}

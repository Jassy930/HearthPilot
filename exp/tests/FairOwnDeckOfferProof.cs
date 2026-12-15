using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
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
                }
                var attack = AutoSearchTasks(next).First(t => t.Source?.Card.Id == "TSC_030t2" && t.Target?.Id == target.Id);
                var drawn = next.ApplyLegal(BotAction.From(attack)).FingerprintGame.CurrentPlayer.HandZone.Last();
                Require(drawn.Id == slot.Id && drawn.Cost == i, "The claw drew the wrong duplicate.");
            }
        }

        static List<string> Draw(int seat, bool swap, bool gift = false)
        {
            var list = LocalDecks.PlayerCoreStarterDecks.Single(d => d.Id == "player-core-rogue").CardIds;
            list.Remove("TLC_515");
            list.Remove("CORE_EX1_129");
            list.RemoveAll(c => c == "CORE_EX1_134");
            list.InsertRange(0, new[] { "TLC_515", "CORE_EX1_129" });
            list.Insert(seat == 1 ? 4 : 5, "CORE_EX1_134");
            list.Insert(19, "CORE_EX1_134");
            var game = FairFixture(CardClass.ROGUE, list.ToArray(), seed: 41);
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

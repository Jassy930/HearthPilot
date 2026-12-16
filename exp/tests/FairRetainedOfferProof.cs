using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyRetainedMaps()
    {
        VerifyWatfinMaps();
        VerifyAutomaticMaps();
        VerifyAnonymousMap();
        foreach (int seat in new[] { 1, 2 })
        foreach (string map in new[] { "TLC_824", "TLC_464" })
        {
            bool odd = map == "TLC_824";
            var game = FairFixture(odd ? CardClass.HUNTER : CardClass.SHAMAN, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var source = Add(owner, map, Zone.HAND);
            FairMove(game, trace, t => t.Source == source);
            var offers = owner.Choice.Choices.Select(id => game.IdEntityDic[id]).ToArray();
            var chosen = offers.OrderBy(c => c.Cost).First();
            var rejected = offers.Where(c => c != chosen).Select(c => c.Card.Id).ToArray();
            FairMove(game, trace, t => t is ChooseTask task && task.Choices.Contains(chosen.Id));
            var duplicate = Add(owner, chosen.Card.Id, Zone.HAND);
            var marker = owner.AppliedEnchantments.Single(e => e.Card.Id == map + "e");
            var other = FairChoiceTemplate(game, 3 - seat, trace).Instantiate(3).FingerprintGame;
            var hidden = other.IdEntityDic[marker.Id];
            Require(!PayloadRules.Entries(hidden).Any() && hidden[DiscoverRealRules.WatchedEntity] == 0 &&
                hidden[DiscoverRealRules.RetainedFirst] == 0 && hidden[DiscoverRealRules.RetainedSecond] == 0 &&
                !other.CurrentPlayer.SetasideZone.Any(c => rejected.Contains(c.Card.Id)),
                $"{map}: the opposite seat received private choices.");
            var state = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
            Require(state.Facts.Own.Hand.Single(state.Facts.IsBoundHand).EntityId == chosen.Id,
                $"{map}: did not distinguish the selected copy from its duplicate.");
            foreach (var card in new[] { duplicate, chosen })
            {
                var live = game.CloneExact();
                Apply(live, live.CurrentPlayer.Options().First(t => t.Source?.Id == card.Id));
                var branch = state.ApplyLegal(BotAction.From(AutoSearchTasks(state).First(t => t.Source?.Id == card.Id)));
                var result = branch.FingerprintGame;
                Require(Offers(live).SequenceEqual(card == chosen ? rejected : Array.Empty<string>()) &&
                    Offers(result).SequenceEqual(Offers(live)) &&
                    (result.CurrentPlayer.AppliedEnchantments?.Any(e => e.Id == marker.Id) == true) == (card == duplicate),
                    $"{map}: must retain only the rejected offers and watch the exact card.");
                if (card == duplicate) continue;
                var choices = AutoSearchTasks(branch).OfType<ChooseTask>().ToArray();
                Require(choices.Length == 2, $"{map}: missing follow-up actions.");
                foreach (var task in choices)
                {
                    string pick = result.IdEntityDic[task.Choices.Single()].Card.Id;
                    var actual = live.CloneExact();
                    var player = actual.CurrentPlayer;
                    Apply(actual, ChooseTask.Pick(player, player.Choice.Choices.Single(i => actual.IdEntityDic[i].Card.Id == pick)));
                    var bonus = branch.ApplyLegal(BotAction.From(task)).FingerprintGame.CurrentPlayer;
                    Require(bonus.HandZone.Last().Card.Id == pick && bonus.Choice == null &&
                        bonus.HandZone.Select(c => c.Card.Id).SequenceEqual(player.HandZone.Select(c => c.Card.Id)),
                        $"{map}: did not deliver the selected bonus.");
                }
            }
            Require(chosen.Zone == owner.HandZone && (odd ? PayloadRules.Entries(marker).Length == 3 :
                new[] { marker[DiscoverRealRules.RetainedFirst], marker[DiscoverRealRules.RetainedSecond] }
                    .Select(id => game.IdEntityDic[id].Card.Id).SequenceEqual(rejected)),
                $"{map}: a branch consumed a live offer.");
        }

        static IEnumerable<string> Offers(Game game) =>
            game.CurrentPlayer.Choice?.Choices.Select(id => game.IdEntityDic[id].Card.Id) ?? Array.Empty<string>();
    }

    private static void VerifyAutomaticMaps()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string map in new[] { "TLC_464", "TLC_515" })
        {
            var live = FairFixture(CardClass.SHAMAN);
            var trace = FairTrace(live);
            if (seat == 2) FairMove(live, trace, t => t is EndTurnTask);
            var before = live.SaveSnapshot();
            var branch = FairChoiceTemplate(live, seat, trace).Instantiate(9).FingerprintGame;
            foreach (var game in new[] { live.CloneExact(), branch })
            {
                var owner = game.CurrentPlayer.Opponent;
                // 给两种世界同样的新候选，不能从被投影掉的原牌库复原身份。
                if (map == "TLC_515")
                {
                    while (owner.DeckZone.Count > 0) owner.SetasideZone.Add(owner.DeckZone.Remove(0));
                    foreach (string id in new[] { "CS2_231", "CS2_200", "CS2_182" })
                        Entity.FromCard(owner, Cards.FromId(id), zone: owner.DeckZone);
                }
                int count = owner.HandZone.Count;
                var spell = (Spell)Entity.FromCard(owner, Cards.FromId(map), zone: owner.SetasideZone);
                Generic.CastSpell(owner, game, spell, null, 0);
                game.DeathProcessingAndAuraUpdate();
                var chosen = owner.HandZone.Last();
                var watch = owner.AppliedEnchantments.Single(e => e.Card.Id == map + "e");
                Require(owner.Choice == null && owner.HandZone.Count == count + 1,
                    $"{map}: an off-turn automatic cast must deliver a card without pausing.");
                if (game == branch)
                {
                    Require(!watch.NativeTags.Keys.Any(DiscoverRealRules.IsInternalTag),
                        $"{map}: an opposing map retained a private binding in the simulated world.");
                    try
                    {
                        game.HistoryFacts.Query.Residences(chosen.Id, Zone.HAND).ToArray();
                        throw new InvalidOperationException("The opposing hand residence became readable.");
                    }
                    catch (NotSupportedException error) when (FairHistory.IsPrivate(error)) { }
                }
                else Require(watch[DiscoverRealRules.WatchedEntity] == chosen.Id && watch[DiscoverRealRules.RetainedFirst] != 0,
                    $"{map}: lost the authoritative map binding.");
            }
            Require(before.SequenceEqual(live.SaveSnapshot()), $"{map}: automatic cast escaped its branch.");
        }
    }

    private static void VerifyAnonymousMap()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            var live = FairFixture(CardClass.SHAMAN);
            if (seat == 2) FairMove(live, FairTrace(live), t => t is EndTurnTask);
            var owner = live.CurrentPlayer;
            owner.BaseMana = 10;
            while (owner.DeckZone.Count > 0) owner.SetasideZone.Add(owner.DeckZone.Remove(0));
            foreach (string id in new[] { "CS2_231", "CS2_200", "CS2_182" })
                Entity.FromCard(owner, Cards.FromId(id), zone: owner.DeckZone);
            var before = live.SaveSnapshot();
            foreach (string spell in new[] { "TLC_515", "CORE_DS1_184" })
                Require(!StoneRejectedUnknown(live, spell), $"{spell}: unexpected anonymous card in the live deck.");
            foreach (var source in new[] { live.CloneExact(), Game.LoadSnapshot(before) })
            {
                var known = new Dictionary<string, int> { ["CS2_231"] = 1, ["CS2_200"] = 1 };
                var template = GumbelTemplate(source, seat, FairTrace(source), known);
                int stopped = 0, continued = 0;
                int boundRejections = 0, directRejections = 0;
                // 固定自动选择的随机数，令匿名槽依次落在领牌和两种留选位置。
                for (int position = 0; position < 3; position++)
                {
                    var state = template.Instantiate(9);
                    var game = state.FingerprintGame;
                    var p = game.CurrentPlayer;
                    var deck = p.DeckZone;
                    var unknown = deck.Single(c => c is Unknown);
                    int at = Array.IndexOf(deck.ToArray(), unknown);
                    deck.SetEntity(at, deck[position]);
                    deck.SetEntity(position, unknown);
                    if (StoneRejectedUnknown(game, "TLC_515")) boundRejections++;
                    if (StoneRejectedUnknown(game, "CORE_DS1_184")) directRejections++;
                    CastMap(p);
                    var watch = p.AppliedEnchantments.Single(e => e.Card.Id == "TLC_515e");
                    var chosen = p.HandZone.Last();
                    Require(deck.Count == 2 && p.Choice == null &&
                        !p.SetasideZone.Any(c => c[DiscoverRealRules.BoundEntity] == unknown.Id),
                        "Automatic map retained an anonymous binding.");
                    try
                    {
                        game.HistoryFacts.Query.Residences(unknown.Id, chosen is Unknown ? Zone.HAND : Zone.DECK).ToArray();
                        throw new InvalidOperationException("The anonymous residence became readable.");
                    }
                    catch (NotSupportedException error) when (FairHistory.IsPrivate(error)) { }
                    if (chosen is Unknown)
                    {
                        Require(!state.CanExpand && AutoSearchTasks(state).Length == 0 &&
                            !watch.NativeTags.Keys.Any(DiscoverRealRules.IsInternalTag),
                            "Anonymous draw exposed a private map continuation.");
                        stopped++;
                        continue;
                    }
                    var other = deck.Single(c => c is not Unknown);
                    Require(watch[DiscoverRealRules.WatchedEntity] == chosen.Id && state.CanExpand,
                        "A known map pick lost its play.");
                    var play = AutoSearchTasks(state).First(t => t.Source?.Id == chosen.Id);
                    var next = state.ApplyLegal(BotAction.From(play));
                    var answer = AutoSearchTasks(next).OfType<ChooseTask>().Single();
                    var result = next.ApplyLegal(BotAction.From(answer));
                    Require(result.CanExpand && result.FingerprintGame.CurrentPlayer.HandZone.Last().Id == other.Id &&
                        result.FingerprintGame.CurrentPlayer.DeckZone.Single() is Unknown,
                        "The known rejected offer was dropped or replaced.");
                    continued++;
                }
                Require(stopped == 1 && continued == 2, "Automatic map did not cover all three slot positions.");
                Require(boundRejections == 2 && directRejections == 2,
                    "Stone must encounter anonymous rejections through both proxies and direct deck offers.");
                var hidden = GumbelTemplate(source, seat, FairTrace(source), new Dictionary<string, int>()).Instantiate(9);
                var player = hidden.FingerprintGame.CurrentPlayer;
                CastMap(player);
                Require(!hidden.CanExpand && player.HandZone.Last() is Unknown && player.DeckZone.Count == 2 &&
                    player.AppliedEnchantments?.Any(e => e.Card.Id == "TLC_515e") != true &&
                    !player.SetasideZone.Any(c => c[DiscoverRealRules.BoundEntity] != 0),
                    "A single anonymous offer left a binding or an extra map effect.");
            }
            Require(before.SequenceEqual(live.SaveSnapshot()), "Automatic map changed the live game.");
        }

        static bool StoneRejectedUnknown(Game source, string spell)
        {
            var game = source.CloneExact();
            var p = game.CurrentPlayer;
            var originals = p.DeckZone.Select(c => c.Id).ToArray();
            var stone = (Weapon)Entity.FromCard(p, Cards.FromId("TLC_460t"), zone: p.SetasideZone);
            Require(AutoPlayRules.Play(stone, p.Hero) &&
                AutoPlayRules.Play(Entity.FromCard(p, Cards.FromId(spell), zone: p.SetasideZone), p.Hero),
                $"{spell}: automatic Discover failed.");
            Require(stone.Durability == 7 && p.Choice == null && !game.Resolution.HasSuspendedEffect &&
                PayloadRules.Entries(p, 118191).Length == 0 && !p.SetasideZone.Any(c => c is Unknown && PayloadRules.IsStored(c)),
                $"{spell}/{p.PlayerId}: Stone must spend one charge and drain without storing anonymous cards.");
            int picked = p.HandZone.Last().Id;
            Require(p.DeckZone.Count == 2 && p.DeckZone.Select(c => c.Id).SequenceEqual(originals.Where(id => id != picked)),
                $"{spell}/{p.PlayerId}: Stone moved an unchosen original.");
            var known = p.DeckZone.Where(c => c is not Unknown).ToArray();
            Require(p.BoardZone.Count == known.Length &&
                known.All(c => p.BoardZone.Any(copy => copy.Card.Id == c.Card.Id && copy.Id != c.Id)),
                $"{spell}/{p.PlayerId}: Stone must copy exactly the known rejections.");
            return p.DeckZone.Any(c => c is Unknown);
        }

        static void CastMap(Controller p)
        {
            var spell = Entity.FromCard(p, Cards.FromId("TLC_515"), zone: p.SetasideZone);
            Require(AutoPlayRules.Play(spell, p.Hero), "Expected the automatic map spell to resolve.");
            p.Game.DeathProcessingAndAuraUpdate();
        }
    }

    private static void VerifyWatfinMaps()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (bool sameCost in new[] { false, true })
        {
            var (start, prefix, variant) = WatfinPrefix(seat, sameCost ? ["CS2_231"] : ["CS2_231", "CORE_EX1_082"]);
            ShuffleBack(start, prefix, variant);
            if (sameCost) ShuffleBack(start, prefix, Add(start.CurrentPlayer, "CORE_EX1_082", Zone.HAND).Id);
            Require(Run(false).SequenceEqual(Run(true)), $"TLC_515/{seat}: the first map choice retained hidden deck order.");

            List<string> Run(bool reverse)
            {
                var game = start.CloneExact(history: true);
                var trace = prefix.ForkReplay();
                var owner = game.CurrentPlayer;
                var deck = owner.DeckZone;
                var plain = deck.Single(c => c.Card.Id == "CORE_EX1_082");
                var wisp = deck.Single(c => c.Card.Id == "CS2_231");
                deck.SetEntity(reverse ? 1 : 0, game.IdEntityDic[variant]);
                deck.SetEntity(reverse ? 0 : 1, plain);
                deck.SetEntity(2, wisp);
                Require((plain.Cost == game.IdEntityDic[variant].Cost) == sameCost, "Map discount fixture changed.");
                var map = Add(owner, "TLC_515", Zone.HAND);
                FairMove(game, trace, t => t.Source == map);
                var rows = new List<string> { CheckPrivatePicks(game, trace, seat) };
                var first = FairChoiceTemplate(game, seat, trace).Instantiate(3);
                foreach (int chosen in new[] { wisp.Id, variant })
                {
                    var live = game.CloneExact(history: true);
                    var log = trace.ForkReplay();
                    int pick = owner.Choice.Choices.Single(i => game.IdEntityDic[i][DiscoverRealRules.BoundEntity] == chosen);
                    FairMove(live, log, t => t is ChooseTask c && c.Choices.Contains(pick));
                    var held = live.CurrentPlayer.HandZone.Last();
                    var saved = FairChoiceTemplate(Game.LoadSnapshot(live.SaveSnapshot()), seat, log).Instantiate(3);
                    var branch = first.ApplyLegal(BotAction.From(ChooseTask.Pick(owner, pick)));
                    if (chosen == wisp.Id) RecordChoiceSearch(live, log.ForkReplay(), Legal(live, 0), rows, prefer: "CS2_231");
                    FairMove(live, log, t => t.Source?.Id == held.Id);
                    var expected = AutoChoiceTasks(Legal(live, 0)).Cast<ChooseTask>()
                        .Select(t => Show(live.IdEntityDic[t.Choices.Single()])).ToArray();
                    Require(expected.Distinct().Count() == 2, "The live map needs two distinguishable follow-up cards.");
                    rows.AddRange(expected);
                    foreach (var root in new[] { branch, saved })
                    {
                        var play = AutoSearchTasks(root).First(t => t.Source?.Id == root.FingerprintGame.CurrentPlayer.HandZone.Last().Id);
                        Check(root.ApplyLegal(BotAction.From(play)));
                    }
                    Check(FairChoiceTemplate(Game.LoadSnapshot(live.SaveSnapshot()), seat, log).Instantiate(3));

                    void Check(FairBotState pending)
                    {
                        var tasks = AutoSearchTasks(pending).OfType<ChooseTask>().ToArray();
                        var drawn = tasks.Select(t => Show(pending.ApplyLegal(BotAction.From(t)).FingerprintGame.CurrentPlayer.HandZone.Last())).ToArray();
                        Require(drawn.SequenceEqual(expected), $"Map {seat}/{reverse}/{sameCost}/{chosen}: expected {string.Join(",", expected)}, drew {string.Join(",", drawn)}.");
                    }
                }
                return rows;
            }
        }
        static string Show(IPlayable card) => card.Card.Name + "/" + card.Cost;

        static string CheckPrivatePicks(Game game, AutoMatchTrace trace, int seat)
        {
            int foe = 3 - seat;
            var snapshot = game.SaveSnapshot();
            var prefix = trace.Log(seat).All();
            var opponentPrefix = trace.Log(foe).All();
            var before = trace.Log(foe).PublicContext();
            var publicRows = new HashSet<string>();
            var privateCards = new HashSet<string>();
            foreach (int id in game.CurrentPlayer.Choice.Choices)
            {
                var copy = Game.LoadSnapshot(snapshot);
                var branch = trace.ForkReplay();
                FairMove(copy, branch, t => t is ChooseTask c && c.Choices.Contains(id));
                var chosen = branch.Steps.Single();
                var own = branch.Log(seat);
                var other = branch.Log(foe);
                var after = other.PublicContext();
                var masked = own.CloneForSampledReply(other).Since(chosen.EventCursor).Single();
                Require(chosen.Seat == seat && chosen.EventCursor == prefix.Length &&
                    own.All().Take(prefix.Length).SequenceEqual(prefix) && other.All().Take(prefix.Length).SequenceEqual(opponentPrefix) &&
                    own.Since(prefix.Length).Single().TargetCardId == AutoCardId(game.IdEntityDic[id]) &&
                    other.Since(prefix.Length).Single() is { IsOwn: false, SourceCardId: "", TargetCardId: "", TargetSide: 0 } &&
                    masked is { SourceCardId: "", TargetCardId: "", TargetSide: 0 } &&
                    before.Counts.SequenceEqual(after.Counts) && before.Window.SequenceEqual(after.Window),
                    "A private map pick changed the prefix, sampled reply or public context.");
                var restored = Game.LoadSnapshot(copy.SaveSnapshot());
                var (state, events) = SrbEncode(restored, branch, foe);
                var view = FairChoiceTemplate(restored, foe, branch).Instantiate(3).FingerprintGame;
                Require(copy.HistoryFacts.Query.Discoveries().Last().SelectedEntityIds.Single() == id &&
                    view.HistoryFacts.Query.Discoveries().Last() is { DefinitionsKnown: false, EntityIdsKnown: false },
                    "The other seat recovered a private map decision from the snapshot.");
                publicRows.Add(JsonSerializer.Serialize(new { state, events }, AutoJson));
                privateCards.Add(Show(copy.CurrentPlayer.HandZone.Last()));
            }
            Require(publicRows.Count == 1 && privateCards.Count == 3 && trace.Log(seat).All().SequenceEqual(prefix) &&
                trace.Log(foe).All().SequenceEqual(opponentPrefix) && snapshot.SequenceEqual(game.SaveSnapshot()),
                "A restored map choice escaped its branch or seat.");
            return publicRows.Single();
        }
    }

    private static void VerifyUnderbellySlots()
    {
        const string source = DeckbuildingRules.Underbelly;
        string[] slots = { "BE_264", "BE_264", "BE_564" };
        var deck = Enumerable.Repeat("CS2_182", 29).Prepend(source).Select(Cards.FromId).ToArray();
        var sides = new Dictionary<string, string[]> { [source] = slots };
        string other = Cards.All.First(c => !slots.Contains(c.Id) && DeckbuildingRules.Eligible(source, c, FormatType.FT_WILD)).Id;
        var baseline = new string[3];
        foreach (int seat in new[] { 1, 2 })
        foreach (bool change in new[] { false, true })
        {
            var hidden = change ? new Dictionary<string, string[]> { [source] = [slots[0], slots[1], other] } : sides;
            var game = new Game(new GameConfig {
                Player1HeroClass = CardClass.HUNTER, Player2HeroClass = CardClass.HUNTER,
                Player1Deck = deck.ToList(), Player2Deck = deck.ToList(),
                Player1Sideboards = seat == 1 ? sides : hidden, Player2Sideboards = seat == 2 ? sides : hidden,
                FormatType = FormatType.FT_WILD, RandomSeed = 41, StartPlayer = 1, Shuffle = false,
                DrawWithRandom = false, SkipMulligan = true, History = true, Logging = false
            });
            game.StartGame();
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var king = owner.HandZone.Single(c => c.Card.Id == source);
            var early = FairChoiceTemplate(game, seat, trace).Instantiate(3);
            var view = early.FingerprintGame;
            var frame = JsonSerializer.Serialize(SrbEncode(game, trace, seat).State, AutoJson);
            baseline[seat] ??= frame;
            Require(baseline[seat] == frame && Remaining(view.CurrentPlayer).SequenceEqual(slots) &&
                !Remaining(view.CurrentPlayer.Opponent).Any() && Setup(view) is { Player1Deck: null, Player2Deck: null,
                    Player1Sideboards: null, Player2Sideboards: null }, "The initial view retained a private setup list.");
            var future = early.ApplyLegal(BotAction.From(AutoSearchTasks(early).First(t => t.Source?.Id == king.Id)));
            FairMove(game, trace, t => t.Source == king);
            var pending = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
            foreach (var state in new[] { future, pending })
            {
                var player = state.FingerprintGame.CurrentPlayer;
                var tasks = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
                Require(Remaining(player).SequenceEqual(slots) && !Remaining(player.Opponent).Any()
                    && tasks.Select(t => player.Game.IdEntityDic[t.Choices.Single()].Card.Id).SequenceEqual(slots.Distinct()),
                    "Only the owner's remaining sideboard should produce distinct choices.");
                foreach (var task in tasks)
                {
                    string pick = player.Game.IdEntityDic[task.Choices.Single()].Card.Id;
                    var live = game.CloneExact();
                    var actual = live.CurrentPlayer;
                    Apply(live, ChooseTask.Pick(actual, actual.Choice.Choices.Single(i => live.IdEntityDic[i].Card.Id == pick)));
                    var result = state.ApplyLegal(BotAction.From(task));
                    var branch = result.FingerprintGame.CurrentPlayer;
                    var reward = branch.HandZone.Last();
                    Require(branch.HandZone.Count == actual.HandZone.Count && reward.Card.Id == pick &&
                        reward.Cost == actual.HandZone.Last().Cost && reward.Cost == Math.Max(0, reward.Card.Cost - 3) &&
                        Remaining(branch).SequenceEqual(Remaining(actual)) && Remaining(branch).Count() == 2,
                        "A sideboard choice must consume exactly one slot and deliver its discounted card.");
                    var end = result.ForReplyEndTurn();
                    int unknown = end.FingerprintGame.CurrentPlayer.HandZone.Count(c => c is Unknown);
                    var reply = end.Determinize(Enumerable.Repeat("CS2_182", unknown).ToArray(), 5).ForReply();
                    Require(!Remaining(reply.FingerprintGame.CurrentPlayer.Opponent).Any(),
                        "The replier inherited the other seat's sideboard.");
                }
            }
            Require(Setup(game) is { Player1Sideboards: not null, Player2Sideboards: not null } &&
                Remaining(owner).SequenceEqual(slots) && Remaining(owner.Opponent).SequenceEqual(hidden[source])
                && owner.Choice.Choices.Count == 2, "Simulation consumed a live sideboard slot.");
        }

        static GameConfig Setup(Game game) => (GameConfig)typeof(Game).GetField("_gameConfig",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic).GetValue(game);

        static IEnumerable<string> Remaining(Controller player) =>
            DeckbuildingRules.Remaining(player, source).Select(c => c.Card.Id);
    }
}

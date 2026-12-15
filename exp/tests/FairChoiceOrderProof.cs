using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyShortOfferOrder()
    {
        var failures = new List<string>();
        foreach (int seat in new[] { 1, 2 })
        foreach (string scenario in new[] { "EDR_856", "TIME_432", "TIME_432-own", "EDR_528", "EDR_528-combo",
            "TLC_515", "TIME_701", "CATA_591", "CAP_403", "TLC_521", "TLC_451", "JAIL_734", "JAIL_303", "JAIL_851",
            "ICC_415", "UNG_029", "BOT_435", "CFM_605", "TRL_339", "TSC_030",
            "EDR_528-stone", "EDR_856-stone", "TIME_432-stone", "CAP_403-stone", "TLC_515-stone" })
        {
            var a = Run(seat, scenario, false);
            var b = Run(seat, scenario, true);
            Require(a.Raw.SequenceEqual(b.Raw.Reverse()) && !a.Raw.SequenceEqual(b.Raw),
                $"{scenario}: fixture did not reverse the physical offers.");
            Require(a.Pairs.SequenceEqual(b.Pairs), $"{scenario}: expected equal visible gift pairs.");
            if (a.Rows.ContainsKey("misaligned") || b.Rows.ContainsKey("misaligned"))
                failures.Add($"{scenario}/{seat}/pointer");
            if (scenario == "TSC_030")
                Require(a.Rows["root"] != b.Rows["root"], "Dredge lost the actual bottom-card positions.");
            else
                foreach (var row in a.Rows)
                    if (row.Key != "misaligned" && b.Rows.GetValueOrDefault(row.Key) != row.Value)
                        failures.Add($"{scenario}/{seat}/{row.Key}");
            if (scenario is "EDR_856" or "EDR_528-combo")
                Require(!a.Pairs.SequenceEqual(Run(seat, scenario, true, changeGifts: true).Pairs),
                    "A real change of the displayed gifts went undetected.");
        }
        Require(failures.Count == 0, "Hidden offer order changed " + string.Join(", ", failures));
        VerifyOfferTies();
        VerifyWatfinHandTies();
        VerifyWatfinCopyCost();
        VerifyWatfinDeckTies();
        VerifyWatfinReshuffle();
        VerifyQueuedDiscover();

        static (string[] Raw, string[] Pairs, Dictionary<string, string> Rows) Run(int seat, string scenario,
            bool reverse, bool changeGifts = false)
        {
            bool stone = scenario.EndsWith("-stone", StringComparison.Ordinal);
            string source = scenario.Split('-')[0];
            if (stone) scenario = source;
            bool gift = scenario is "EDR_856" or "EDR_528-combo" || stone && source == "EDR_528";
            bool enemy = scenario is "TIME_432" or "CAP_403" or "TLC_521" or "EDR_528" or "EDR_528-combo" or "BOT_435" or "CFM_605";
            bool hand = source is "JAIL_303" or "JAIL_851";
            bool duplicate = hand || source == "TLC_521";
            string[] pool = source switch {
                "UNG_029" => ["CS2_024", "CS2_029"],
                _ when stone || source is "TLC_515" or "TIME_701" or "CATA_591" => ["CS2_182", "CS2_231", "CS2_200"],
                _ => ["CS2_182", duplicate ? "CS2_182" : "CS2_200"]
            };
            var game = FairFixture(CardClass.ROGUE, Enumerable.Repeat("CS2_182", 4).Concat(pool).ToArray(),
                Enumerable.Repeat("CS2_182", seat == 2 ? 5 : 4).Concat(pool).ToArray(), seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var target = (enemy ? owner.Opponent : owner).DeckZone;
            if (hand)
            {
                var foe = owner.Opponent;
                while (foe.HandZone.Count > 0) foe.SetasideZone.Add(foe.HandZone.Remove(0));
                var first = Add(foe, pool[0], Zone.HAND);
                var last = Add(foe, pool[1], Zone.HAND);
                first.Cost = 1;
                if (reverse) foe.HandZone.Swap(first, last);
            }
            else
            {
                Require(target.Count == pool.Length, $"{scenario}: wrong short pool {target.Count}.");
                var cards = target.OrderBy(c => c.Card.Id, StringComparer.Ordinal).ToArray();
                if (duplicate) cards[0].Cost = 1;
                if (reverse) Array.Reverse(cards);
                for (int i = 0; i < cards.Length; i++) target.SetEntity(i, cards[i]);
            }
            if (source == "CFM_605") Add(owner, "EX1_563", Zone.HAND);
            if (scenario == "EDR_528-combo")
            {
                var coin = Add(owner, "GAME_005", Zone.HAND);
                FairMove(game, trace, t => t.Source == coin);
            }
            if (stone)
            {
                var weapon = Add(owner, "TLC_460t", Zone.HAND);
                FairMove(game, trace, t => t.Source == weapon);
            }
            var spell = Add(owner, source, Zone.HAND);
            // 两张用 29/54，三张用 569/117。先打武器也会触发连击，交换库序后保留对应的赠礼。
            bool flipGift = gift && reverse && !changeGifts;
            game.SetRandomSeed(stone && gift ? (flipGift ? 117 : 569) : (flipGift ? 54 : 29));
            FairMove(game, trace, t => t.Source == spell);
            if (scenario == "TIME_432")
                FairMove(game, trace, t => t is ChooseTask c && game.IdEntityDic[c.Choices.Single()].Card.Id == "CS2_182");
            if (source == "CATA_591")
                for (int i = 0; i < 2; i++) FairMove(game, trace, t => t is EndTurnTask);
            if (source == "TSC_030")
            {
                var body = (Minion)Entity.FromCard(owner.Opponent, Cards.FromId("CS2_200"));
                Generic.SummonBlock(game, body, -1, null);
                FairMove(game, trace, t => t.Source == spell && t.Target == body);
            }

            Require(owner.Choice?.Choices.Count == pool.Length, $"{scenario}: wrong number of offers.");
            var original = owner.Choice.Choices.ToArray();
            var raw = original.Select(id => Display(game.IdEntityDic[id])).ToArray();
            string[] pairs = gift ? original.Select(id => Display(game.IdEntityDic[id]) + "/" +
                game.IdEntityDic[game.IdEntityDic[id][GameTag.DARK_GIFT_ENTITY]].Card.Id).Order().ToArray() : [];
            string top = target.IsEmpty ? null : Display(target.TopCard);
            if (scenario is "EDR_856" or "TIME_432") Require(raw[^1] == top, "Expected the last offer to expose the top card.");
            var rows = new Dictionary<string, string>();
            var legal = Legal(game, trace.Steps.Count);
            var facts = trace.Facts(game, owner);
            var tasks = AutoFilterActions(legal, facts, true);
            var played = trace.Log(seat).OpponentPlays;
            var state = EncodeAutoState(game, owner, facts, played, trace.Temporal(game, owner, facts, played),
                trace.Log(seat).TurnStep, out var pointers);
            var actions = tasks.Select(t => DescribeAutoAction(t, pointers)).ToArray();
            rows["root"] = JsonSerializer.Serialize(state, AutoJson);
            rows["actions"] = JsonSerializer.Serialize(actions, AutoJson);
            var rng = game.Random.CaptureState();
            var template = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace);
            foreach (int seed in new[] { 3, 5 })
            {
                var view = template.Instantiate(seed);
                var player = view.FingerprintGame.CurrentPlayer;
                var picks = AutoSearchTasks(view).OfType<ChooseTask>().ToArray();
                Require(picks.Length == pool.Length, $"{scenario}: missing projected choices.");
                rows[$"world{seed}"] = string.Join(",", (hand ? player.Opponent.HandZone.AsEnumerable() :
                    (enemy ? player.Opponent : player).DeckZone.AsEnumerable()).Select(Display));
                rows[$"picks{seed}"] = string.Join(",", picks.Select(p => Display(game.IdEntityDic[p.Choices.Single()])));
                for (int i = 0; i < tasks.Length; i++)
                {
                    int id = ((ChooseTask)tasks[i]).Choices.Single();
                    var offer = game.IdEntityDic[id];
                    var token = state.Tokens[actions[i].TargetTokenIdx - 1];
                    Require(token.Zone == 8 && token.CardId == offer.Card.Id && actions[i].TargetCardId == token.CardId &&
                        token.Attrs[0] == AutoScaled(offer.Cost),
                        $"{scenario}: action did not point to its own offer.");
                    if (token.Slot != i || picks[i].Choices.Single() != id) rows["misaligned"] = "true";
                    var copy = game.CloneExact();
                    Apply(copy, ChooseTask.Pick(copy.CurrentPlayer, id));
                    var branch = view.ApplyLegal(BotAction.From(tasks[i]));
                    var actor = branch.FingerprintGame.CurrentPlayer;
                    if (stone)
                    {
                        var rejected = original.Where(n => n != id).Select(n => game.IdEntityDic[n].Card.Id);
                        var live = copy.CurrentPlayer;
                        var visible = picks.Where((_, j) => j != i).Select(p => game.IdEntityDic[p.Choices.Single()].Card.Id);
                        Require(live.BoardZone.TakeLast(2).Select(m => m.Card.Id).SequenceEqual(rejected) &&
                            live.Hero.Weapon.Durability == owner.Hero.Weapon.Durability - 1 &&
                            actor.Hero.Weapon.Durability == live.Hero.Weapon.Durability,
                            $"{scenario}: Stone must play both rejections in actual order and spend one charge.");
                        Require(actor.BoardZone.TakeLast(2).Select(m => m.Card.Id).SequenceEqual(visible),
                            $"{scenario}: simulated Stone did not follow the displayed order.");
                        rows[$"stone{seed}/{i}"] = string.Join(",", actor.BoardZone.Select(m => m.Card.Id));
                    }
                    if (hand)
                    {
                        foreach (var controller in new[] { actor, copy.CurrentPlayer })
                        {
                            if (source == "JAIL_303")
                            {
                                var marker = controller.BoardZone.Single(c => c.Card.Id == source)
                                    .AppliedEnchantments.Single(e => e.Card.Id == "JAIL_303e");
                                var bound = controller.Game.IdEntityDic[marker[DiscoverRealRules.BoundEntity]];
                                Require(bound.Zone == controller.Opponent.HandZone && Display(bound) == Display(offer),
                                    "Augur did not target the selected hand offer.");
                            }
                            else Require(controller.AppliedEnchantments.Single(e => e.Card.Id == "JAIL_851e")
                                [DiscoverRealRules.WatchedDefinition] == offer.Card.AssetId, "Inspector watched a different card.");
                        }
                        continue;
                    }
                    var actual = Selected(copy.CurrentPlayer);
                    var sampled = Selected(actor);
                    Require(actual.Card.Id == offer.Card.Id && Display(actual) == Display(sampled),
                        $"{scenario}: the chosen card or its visible cost changed.");
                    if (scenario == "TIME_432")
                        Require(Display(copy.CurrentPlayer.Opponent.DeckZone.TopCard) == top, "Fate changed the real enemy draw.");
                    if (gift)
                    {
                        string spellId = game.IdEntityDic[offer[GameTag.DARK_GIFT_ENTITY]].Card.Id;
                        string enchant = DarkGifts.Registry.Single(g => g.SpellId == spellId).EnchantmentId;
                        Require(DarkGifts.GiftsOf(actual).Single().Card.Id == enchant &&
                            DarkGifts.GiftsOf(sampled).Single().Card.Id == enchant, "Gift detached from its option.");
                    }
                    if (source == "TLC_515" && offer.Card.Id == "CS2_231")
                    {
                        var rebuilt = FairChoiceTemplate(copy, seat, trace).Instantiate(seed);
                        var replay = rebuilt.ApplyLegal(BotAction.From(AutoSearchTasks(rebuilt).First(t => t.Source?.Id == actual.Id)));
                        rows[$"retained{seed}"] = string.Join(",", rebuilt.FingerprintGame.CurrentPlayer.DeckZone.Select(Display)) +
                            "/" + string.Join(",", AutoSearchTasks(replay).OfType<ChooseTask>()
                                .Select(t => Display(replay.FingerprintGame.IdEntityDic[t.Choices.Single()])));
                    }
                    if (source is "TIME_701" or "CATA_591")
                        rows[$"rejected{seed}/{offer.Card.Id}"] = string.Join(",", actor.DeckZone.Concat(actor.GraveyardZone).Select(Display));
                }
            }
            if (scenario is "EDR_856" or "TIME_432")
            {
                var search = AutoSearch(new() { ["search_mode"] = "gumbel", ["rollout_k"] = "8",
                    ["gumbel_m"] = "2", ["q_agg"] = "world2max", ["rollout_temp"] = "0" });
                var policy = new AutoStoneSeatPolicy(new BeamVerifyEvaluator(), 37, seat, null, 0, 0, search, trace, 0, 1);
                var pick = policy.Choose(game, legal, recordPolicy: true);
                trace.BeforeTask(game, legal, pick, true);
                var step = trace.Steps[^1];
                Require(step.SearchVisits?.Sum() == 8 && tasks[step.ChosenIdx] == pick && step.Actions.SequenceEqual(actions),
                    "Gumbel visits or the chosen index refer to a different task.");
                rows["gumbel"] = JsonSerializer.Serialize(step, AutoJson);
            }
            Require(original.SequenceEqual(owner.Choice.Choices) && game.Random.CaptureState().Equals(rng) &&
                (target.IsEmpty ? null : Display(target.TopCard)) == top, $"{scenario}: a projection changed the original choice, RNG or deck.");
            return (raw, pairs, rows);

            IPlayable Selected(Controller player) => source switch {
                "TSC_030" => player.DeckZone.TopCard,
                "TLC_521" or "CAP_403" => player.Opponent.DeckZone.TopCard,
                _ => player.HandZone.Last()
            };
        }

        static string Display(IPlayable card) => card.Card.Id + "/" + card.Cost;
    }

    private static void VerifyWatfinCopyCost()
    {
        const string card = "CORE_CFM_670";
        var pools = ExperimentMeta.Load("black-empire").Manifest;
        foreach (int seat in new[] { 1, 2 })
        foreach (string source in new[] { "TIME_432", "TIME_036", "TIME_039", "EDR_528" })
        {
            // 减费原版与 Watfin 变体同为 8 费。查看手牌前让对方自然抽走顶牌。
            bool fromHand = source is "TIME_036" or "TIME_039";
            var viewer = source == "TIME_432" ? CardClass.PRIEST : CardClass.ROGUE;
            var player = new List<string> { source, "CATA_721", "CORE_EX1_010", "CORE_EX1_010", "CORE_CS2_189",
                "CORE_CS2_189", "CORE_EX1_509", "CORE_EX1_509", "CORE_EX1_011", "CORE_GVG_114" };
            var hunter = new List<string> { "JAIL_EVENT_100", "BE_566", "CATA_721", card, "CORE_CS2_189", "CORE_CS2_189",
                "CORE_EX1_010", "CORE_EX1_010" };
            if (seat == 1) hunter.Add("CORE_EX1_011");
            hunter.Add("CORE_EX1_509");
            var game = new Game(new GameConfig {
                Player1HeroClass = seat == 1 ? viewer : (CardClass)14,
                Player2HeroClass = seat == 2 ? viewer : (CardClass)14,
                Player1Deck = (seat == 1 ? player : hunter).Select(Cards.FromId).ToList(),
                Player2Deck = (seat == 2 ? player : hunter).Select(Cards.FromId).ToList(),
                ReplayPools = pools, FormatType = FormatType.FT_STANDARD, RandomSeed = 41, StartPlayer = 1,
                Shuffle = false, DrawWithRandom = false, SkipMulligan = true, History = true, Logging = false
            });
            game.StartGame();
            // 搜索只接收当前座位的观察记录，不给轨迹额外提供任一方的导入牌表。
            var trace = new AutoMatchTrace(37, null, null, new BrainOptions(), false, false);
            trace.BeforeDecision(game);
            void Play(string id) => FairMove(game, trace, t => t is PlayCardTask && t.Source.Card.Id == id);
            void Pick(int id) => FairMove(game, trace, t => t is ChooseTask c && c.Choices.Contains(id));
            void End() => FairMove(game, trace, t => t is EndTurnTask);
            if (seat == 1) { Play("CORE_EX1_010"); End(); }
            End();
            if (seat == 2) Play("GAME_005");
            Play("CORE_EX1_010"); End();
            game.SetRandomSeed(1);
            Play("JAIL_EVENT_100");
            int variant = game.CurrentPlayer.Choice.Choices.Single(id => game.IdEntityDic[id].Card.Id == WatfinAnswer);
            Pick(variant);
            var own = FairChoiceTemplate(game, 3 - seat, trace).Instantiate(3).FingerprintGame.IdEntityDic[variant];
            var token = SrbEncode(game, trace, 3 - seat).State.Tokens.Last(t => t.Zone == 3);
            Require(own.Card.Id == card && own.Card.Cost == 8 && own.Cost == 8 && token.CardId == card &&
                token.Attrs[0] == AutoScaled(8), "The player's own known Watfin discount was masked.");
            for (int i = 0; i < 6; i++) End();
            int original = game.CurrentPlayer.HandZone.Single(c => c.Card.Id == card).Id;
            Play("BE_566"); Pick(original);
            Play("CATA_721");
            var start = game;
            var prefix = trace;
            Require(Run(3).SequenceEqual(Run(5)), $"{source}/{seat}: hidden reset cost changed search inputs.");

            List<string> Run(int shuffle)
            {
                game = start.CloneExact(history: true);
                trace = prefix.ForkReplay();
                game.SetRandomSeed(shuffle);
                Pick(variant);
                var deck = game.CurrentPlayer.DeckZone;
                Require(deck.Count == 2 && deck[0].Id == (shuffle == 3 ? original : variant) &&
                    deck.All(c => c.Cost == 8 && AutoCardId(c) == card), "Expected opposite orders of two 8-cost copies.");
                End();
                if (fromHand)
                {
                    End(); End();
                    game.SetRandomSeed(21);
                }
                Play(source);
                if (source == "TIME_432") Pick(game.CurrentPlayer.Choice.Choices.Single());
                var (state, history) = SrbEncode(game, trace, seat);
                var tokens = state.Tokens.Where(t => t.Zone == 8).ToArray();
                if (source == "EDR_528")
                    Require(tokens.Length == 2 && tokens.All(t => t.CardId == card) &&
                        tokens[0].Attrs[0] == AutoScaled(8) && tokens[1].Attrs[0] == AutoScaled(9),
                        "Discovering definitions should show both printed costs.");
                else if (fromHand)
                    Require(tokens.Length == (source == "TIME_036" ? 2 : 3) &&
                        tokens.Single(t => t.CardId == card).Attrs[0] == AutoScaled(8), "Missing 8-cost hand preview.");
                else Require(tokens.Length == 2 && tokens.All(t => t.CardId == card && t.CompIds == null && t.Attrs[0] == AutoScaled(8)) &&
                    tokens[0].Attrs.SequenceEqual(tokens[1].Attrs), "The enemy copies must look identical.");
                var rows = new List<string> { JsonSerializer.Serialize(state, AutoJson), JsonSerializer.Serialize(history, AutoJson) };
                var legal = Legal(game, trace.Steps.Count);
                RecordChoiceSearch(game, trace.ForkReplay(), legal, rows, prefer: "CATA_721", preferTarget: card);
                var root = FairChoiceTemplate(Game.LoadSnapshotWithPools(game.SaveSnapshot(), pools), seat, trace).Instantiate(1);
                Require(root.FingerprintGame.CurrentPlayer.Choice.Choices.All(i =>
                    root.FingerprintGame.IdEntityDic[i].Cost == game.IdEntityDic[i].Cost),
                    "Projecting the opponent's offers changed the displayed price.");
                if (source == "EDR_528")
                {
                    foreach (int i in game.CurrentPlayer.Choice.Choices)
                    {
                        var picked = root.ApplyLegal(BotAction.From(ChooseTask.Pick(game.CurrentPlayer, i)));
                        Require(picked.FingerprintGame.CurrentPlayer.HandZone.Last().Card.Cost == game.IdEntityDic[i].Cost,
                            "A publicly shown printed cost was masked.");
                    }
                    return rows;
                }
                int id = AutoChoiceTasks(legal).Cast<ChooseTask>().Select(t => t.Choices.Single())
                    .First(i => AutoCardId(game.IdEntityDic[i]) == card);
                if (fromHand)
                {
                    var enemy = root.FingerprintGame.CurrentPlayer.Opponent;
                    Require(game.IdEntityDic[id][DiscoverRealRules.BoundEntity] == 0 &&
                        enemy.DeckZone.Count == 1 && enemy.DeckZone.All(c => c is Unknown) &&
                        enemy.DeckCards.All(c => c == Unknown.UnknownCard), "A hand preview retained an opponent deck identity.");
                }
                var copied = root.ApplyLegal(BotAction.From(ChooseTask.Pick(game.CurrentPlayer, id)));
                var held = copied.FingerprintGame.CurrentPlayer.HandZone.Last();
                var play = AutoSearchTasks(copied).First(t => t.Source?.Card.Id == "CATA_721");
                var pending = copied.ApplyLegal(BotAction.From(play));
                var pick = AutoSearchTasks(pending).Cast<ChooseTask>().Single(t => t.Choices.Contains(held.Id));
                var drawn = pending.ApplyLegal(BotAction.From(pick)).FingerprintGame.CurrentPlayer.HandZone.Last();
                Require(held.Cost == 8 && drawn.Card.Id == card && drawn.Cost == 9,
                    $"{source}/{seat}: the simulated copy inherited a hidden base cost.");

                Pick(id);
                var real = game.CurrentPlayer.HandZone.Last();
                Require(real.Cost == 8, "The real copy lost its current cost.");
                Play("CATA_721");
                game.SetRandomSeed(1);
                Pick(real.Id);
                var result = game.CurrentPlayer.HandZone.Last();
                int expected = (fromHand ? shuffle == 5 : shuffle == 3) ? 9 : 8;
                Require(AutoCardId(result) == card && result.Cost == expected, "Projection changed the real reset cost.");
                return rows;
            }
        }
    }

    private static void VerifyWatfinHandTies()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string source in new[] { "JAIL_303", "JAIL_851" })
        foreach (var (card, seed, attr) in new[] { ("TLC_101", 30, 2), ("FIR_958", 24, 3) })
        {
            Require(Run(false).SequenceEqual(Run(true)), $"{source}/{seat}/{card}: hand order changed the search inputs.");

            List<string> Run(bool reverse)
            {
                // 只交换牧师起手与第三回合抽到的牌，原版分别在 Watfin 变体前后入手。
                var priest = new List<string> { "JAIL_EVENT_100", "CORE_EX1_010", card, "CORE_EX1_010", "CORE_CS2_189" };
                if (seat == 1) priest.Add("CORE_CS2_189");
                priest.Add("CORE_EX1_509");
                if (reverse) (priest[2], priest[^1]) = (priest[^1], priest[2]);
                priest.Add("TIME_429");
                var warlock = new List<string> { source, "CORE_GVG_114", "CORE_EX1_010", "CORE_EX1_010", "CORE_CS2_189",
                    "CORE_CS2_189", "CORE_EX1_509", "CORE_EX1_509", "CORE_EX1_011", "CORE_EX1_011" };
                var game = new Game(new GameConfig {
                    Player1HeroClass = seat == 1 ? CardClass.WARLOCK : CardClass.PRIEST,
                    Player2HeroClass = seat == 2 ? CardClass.WARLOCK : CardClass.PRIEST,
                    Player1Deck = (seat == 1 ? warlock : priest).Select(Cards.FromId).ToList(),
                    Player2Deck = (seat == 2 ? warlock : priest).Select(Cards.FromId).ToList(),
                    FormatType = FormatType.FT_STANDARD, RandomSeed = 41, StartPlayer = 1, Shuffle = false,
                    DrawWithRandom = false, SkipMulligan = true, History = true, Logging = false
                });
                game.StartGame();
                var trace = FairTrace(game);
                void Play(string id) => FairMove(game, trace, t => t is PlayCardTask && t.Source.Card.Id == id &&
                    (id != "CORE_CS2_189" || t.Target == game.CurrentPlayer.Opponent.Hero));
                void End() => FairMove(game, trace, t => t is EndTurnTask);
                if (seat == 1) { End(); Play("GAME_005"); Play("CORE_CS2_189"); }
                Play("CORE_EX1_010"); End(); End();
                game.SetRandomSeed(seed);
                Play("JAIL_EVENT_100");
                FairMove(game, trace, t => t is ChooseTask c && game.IdEntityDic[c.Choices.Single()].Card.Id == WatfinAnswer);
                End(); End();
                Play("CORE_EX1_010"); Play("CORE_CS2_189"); Play("CORE_EX1_509");
                End(); End();
                Play("TIME_429"); End();
                Play(source);

                var raw = game.CurrentPlayer.Choice.Choices;
                var (state, history) = SrbEncode(game, trace, seat);
                var shown = state.Tokens.Where(t => t.Zone == 8).ToArray();
                Require(raw.Count == 2 && game.IdEntityDic[raw[reverse ? 0 : 1]].Card.Id == WatfinAnswer &&
                    shown.Length == 2 && shown.All(t => t.CardId == card) && shown[0].Attrs[attr] < shown[1].Attrs[attr] &&
                    shown[0].Attrs.Where((_, i) => i != attr).SequenceEqual(shown[1].Attrs.Where((_, i) => i != attr)),
                    $"{source}/{seat}/{card}: tied bodies must be ordered by displayed base stats.");
                var legal = Legal(game, trace.Steps.Count);
                var picks = AutoChoiceTasks(legal).Cast<ChooseTask>().Select(t => t.Choices.Single()).ToArray();
                var copy = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
                Require(picks.SequenceEqual(reverse ? raw.AsEnumerable().Reverse() : raw) &&
                    AutoSearchTasks(copy).Cast<ChooseTask>().Select(t => t.Choices.Single()).SequenceEqual(picks) &&
                    picks.All(id => copy.FingerprintGame.IdEntityDic[id].Card.ATK == game.IdEntityDic[id].Card.ATK &&
                        copy.FingerprintGame.IdEntityDic[id].Card.Health == game.IdEntityDic[id].Card.Health),
                    "A projected action moved away from its displayed variant.");
                var rows = new List<string> { JsonSerializer.Serialize(state, AutoJson), JsonSerializer.Serialize(history, AutoJson) };
                RecordChoiceSearch(game, trace, legal, rows);
                return rows;
            }
        }
    }

    private static void VerifyWatfinDeckTies()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string source in new[] { "EDR_856", "TLC_515", "CORE_DS1_184" })
        foreach (string card in new[] { "CATA_897", "CORE_EX1_082" })
        {
            var a = Run(seat, source, card, false);
            var b = Run(seat, source, card, true);
            Require(a.SequenceEqual(b), $"{source}/{seat}/{card}: the shuffle changed a Watfin pick.");
        }

        static List<string> Run(int seat, string source, string card, bool reverse)
        {
            string[] list = ["JAIL_EVENT_100", "CATA_721", source, .. Enumerable.Repeat("CS2_182", seat), "CS2_029", card];
            var game = FairFixture(CardClass.MAGE, list, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            void Play(string id) => FairMove(game, trace, t => t is PlayCardTask && t.Source.Card.Id == id);
            void Choose(int id) => FairMove(game, trace, t => t is ChooseTask pick && pick.Choices.Contains(id));

            // 分别只改变种族和名字。洗回后抽走火球，变体和原版同时留在牌库。
            game.SetRandomSeed(card == "CATA_897" ? 3 : 5);
            Play("JAIL_EVENT_100");
            int variant = owner.Choice.Choices.Single(id => game.IdEntityDic[id].Card.Id == WatfinAnswer);
            Choose(variant);
            Play("CATA_721");
            game.SetRandomSeed(reverse ? 3 : 5);
            Choose(variant);
            Require(owner.DeckZone.Count == 2 && (owner.DeckZone.TopCard.Id == variant) == reverse &&
                owner.DeckZone.All(c => DiscoverRealRules.VisibleBase(c.Card).Id == card), "Watfin shuffle fixture changed.");
            bool gifted = source == "EDR_856";
            game.SetRandomSeed(gifted && reverse ? 204 : 29);
            Play(source);
            var root = SrbEncode(game, trace, seat).State;
            var shown = root.Tokens.Where(t => t.Zone == 8).ToArray();
            Require(shown.Length == 2 && shown.All(t => t.CardId == card && t.CompIds == null) &&
                shown[0].Attrs.SequenceEqual(shown[1].Attrs), "Expected the same encoded name, cost and components.");
            if (gifted)
                foreach (int id in owner.Choice.Choices)
                    Require(game.IdEntityDic[game.IdEntityDic[id][GameTag.DARK_GIFT_ENTITY]].Card.Id ==
                        (id == variant ? "EDR_100t5" : "EDR_100t"), "Gift pair changed with the shuffle.");

            var live = AutoChoiceTasks(Legal(game, trace.Steps.Count)).Cast<ChooseTask>().ToArray();
            var copy = source == "CORE_DS1_184" ? game.CloneExact() : Game.LoadSnapshot(game.SaveSnapshot());
            var state = FairChoiceTemplate(copy, seat, trace).Instantiate(3);
            var tasks = AutoSearchTasks(state).Cast<ChooseTask>().ToArray();
            var rows = new List<string> { JsonSerializer.Serialize(root, AutoJson) };
            Require(tasks.Length == 2 && live.Length == 2, "Missing a tied offer.");
            for (int i = 0; i < tasks.Length; i++)
            {
                int id = live[i].Choices.Single();
                Require(tasks[i].Choices.Single() == id, "A projected pick moved away from its action.");
                var branch = state.ApplyLegal(BotAction.From(tasks[i])).FingerprintGame;
                var held = branch.CurrentPlayer.HandZone.Last();
                var actual = game.CloneExact();
                Apply(actual, ChooseTask.Pick(actual.CurrentPlayer, id));
                Require(Describe(held) == Describe(actual.CurrentPlayer.HandZone.Last()), "A chosen variant or gift changed.");
                rows.Add(Describe(held));
            }
            return rows;

            static string Describe(IPlayable c) => c.Card.Name + "/" + string.Join(",", c.Card.Races) + "/" +
                string.Join(",", DarkGifts.GiftsOf(c).Select(e => e.Card.Id));
        }
    }

    private static void VerifyQueuedDiscover()
    {
        const int queue = 118191;
        foreach (int seat in new[] { 1, 2 })
        foreach (int damage in new[] { 0, 7 })
        foreach (bool hidden in new[] { false, true })
        foreach (bool reverse in new[] { false, true })
        {
            var game = FairFixture(CardClass.ROGUE, [.. Enumerable.Repeat("CS2_182", 5), "CS2_200", "CS2_231"],
                [.. Enumerable.Repeat("CS2_182", seat == 2 ? 6 : 5), "CS2_200", "CS2_231"], seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var stone = Add(owner, "TLC_460t", Zone.HAND);
            FairMove(game, trace, t => t.Source == stone);
            owner.Hero.Weapon.Damage = damage;
            var minion = (Minion)owner.DeckZone.Single(c => c.Card.Id == "CS2_200");
            minion.AttackDamage = 9;
            minion.Cost = 2;
            if (reverse)
            {
                var first = owner.DeckZone[0];
                owner.DeckZone.SetEntity(0, minion);
                owner.DeckZone.SetEntity(1, first);
            }
            if (hidden)
            {
                Generic.AddEnchantmentBlock(game, Cards.FromId("EDR_100t5e"), owner.Hero, minion);
                minion[GameTag.TAG_SCRIPT_DATA_NUM_1] = 57;
            }
            var spell = Add(owner, "TIME_432", Zone.HAND);
            FairMove(game, trace, t => t.Source == spell);
            FairMove(game, trace, t => t is ChooseTask c && game.IdEntityDic[c.Choices.Single()].Card.Id == "CS2_182");
            var real = PayloadRules.Entries(owner, queue);
            Require(real.Length == 2 && real[reverse ? 0 : 1].Card.Id == "CS2_200" &&
                DarkGifts.Has(real[reverse ? 0 : 1]) == hidden, "The real Stone must keep its ordered copies.");
            var restored = Game.LoadSnapshot(game.SaveSnapshot());
            var template = FairChoiceTemplate(restored, seat, trace);
            var rival = FairChoiceTemplate(restored, 3 - seat, trace).Instantiate(3).FingerprintGame;
            Require(PayloadRules.Entries(Seat(rival, seat), queue).Length == 0, "Stone exposed a private Discover to its opponent.");
            foreach (int seed in new[] { 3, 5 })
            {
                var state = template.Instantiate(seed);
                var projected = state.FingerprintGame;
                var pending = PayloadRules.Entries(projected.CurrentPlayer, queue);
                Require(pending.Length == 2 && pending[0].Card.Id == "CS2_231" && pending[1].Card.Id == "CS2_200" &&
                    ((Minion)pending[1]).AttackDamage == 9 && pending[1].Cost == 2 &&
                    pending.All(c => !DarkGifts.Has(c) && c[DiscoverRealRules.BoundEntity] == 0 && c[GameTag.TAG_SCRIPT_DATA_NUM_1] == 0),
                    $"Stone {seat}/{damage}: missing a displayed rejection or retaining its private state.");
                var task = AutoSearchTasks(state).OfType<ChooseTask>().Single(t =>
                    projected.IdEntityDic[t.Choices.Single()].Card.Id == "CS2_231");
                var result = state.ApplyLegal(BotAction.From(task)).FingerprintGame.CurrentPlayer;
                Require(result.BoardZone.Select(c => c.Card.Id).SequenceEqual(new[] { "CS2_231", "CS2_200", "CS2_182", "CS2_200" }
                        .Take(damage == 7 ? 2 : 4)) && result.BoardZone[1].AttackDamage == 9 &&
                    !DarkGifts.Has(result.BoardZone[1]) && PayloadRules.Entries(result, queue).Length == 0 &&
                    (result.Hero.Weapon?.Durability ?? 0) == (damage == 7 ? 0 : 6), "Stone did not drain both choices exactly once.");
            }
            var second = owner.Choice.Choices.Single(id => game.IdEntityDic[id].Card.Id == "CS2_231");
            Apply(game, ChooseTask.Pick(owner, second));
            Require(owner.BoardZone.Count == (damage == 7 ? 2 : 4) && DarkGifts.Has(owner.BoardZone[reverse ? 0 : 1]) == hidden &&
                owner.BoardZone.Take(2).Select(c => c.Card.Id).SequenceEqual(real.Select(c => c.Card.Id)),
                "Simulation changed the real queue.");
        }
        foreach (int seat in new[] { 1, 2 })
        foreach (string source in new[] { "TIME_857", "TIME_730", "EDR_517" })
        {
            var game = FairFixture(source == "TIME_730" ? CardClass.DRUID : CardClass.MAGE, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var stone = Add(owner, "TLC_460t", Zone.HAND);
            FairMove(game, trace, t => t.Source == stone);
            var card = Add(owner, source, Zone.HAND);
            FairMove(game, trace, t => t.Source == card);
            var first = owner.Choice.Choices.ToArray();
            var extra = Entity.FromCard(owner, Cards.FromId("CS2_231"), zone: owner.SetasideZone);
            extra[GameTag.DISPLAYED_CREATOR] = card.Id;
            FairMove(game, trace, t => t is ChooseTask c && c.Choices.Contains(first[1]));
            var rejected = new[] { first[0], first[2] }.Select(i => game.IdEntityDic[i].Card.Id).ToArray();
            var loaded = Game.LoadSnapshot(game.SaveSnapshot());
            var state = FairChoiceTemplate(loaded, seat, trace).Instantiate(3);
            var projected = state.FingerprintGame.CurrentPlayer;
            var rival = FairChoiceTemplate(loaded, 3 - seat, trace).Instantiate(3).FingerprintGame;
            Require(PayloadRules.Entries(owner, queue).Select(c => c.Card.Id).SequenceEqual(rejected) &&
                PayloadRules.Entries(projected, queue).Select(c => c.Card.Id).SequenceEqual(rejected) &&
                PayloadRules.Entries(Seat(rival, seat), queue).Length == 0, $"{source}: incorrect queue visibility or order.");
            var pick = AutoSearchTasks(state).OfType<ChooseTask>().First();
            var after = state.ApplyLegal(BotAction.From(pick)).FingerprintGame;
            Require(PayloadRules.Entries(Seat(after, seat), queue).Length == 0 && PayloadRules.Entries(owner, queue).Length == 2,
                $"{source}: a branch did not drain exactly its own queue.");
        }
    }

    private static void VerifyWatfinReshuffle()
    {
        // Top100 的 43017131 镜像。正常起手、全留、后手出币，直到能把同费的原版和变体一起洗回。
        const string code = "AAECAea5AwaongbDgweD2gfX6Qen9wfziQgM4fgF0J4G3v8G/oMHqocHtpcHm7AHlb8Ht+EHqvoHvoEI+4kIAAA=";
        var meta = ExperimentMeta.Load("black-empire");
        var deck = ImportedDeck.Parse("43017131", code, meta);
        foreach (var (seat, seed, card, reverse, swap) in new[] {
            (1, 436027, "TIME_047", 131, 49), (2, 609664, "CORE_SCH_713", 10, 25), (1, 1211975, "BE_204", 131, 49)
        })
        {
            var live = Run(0);
            var flipped = Run(reverse);
            Require(live.Top != flipped.Top && live.Gifts == flipped.Gifts && live.Rows.SequenceEqual(flipped.Rows),
                $"Watfin {seed}: hidden position changed a pick, a gift or the search input.");
            var exchanged = Run(swap);
            Require(exchanged.Top == flipped.Top && exchanged.Gifts != live.Gifts && !exchanged.Rows.SequenceEqual(live.Rows),
                $"Watfin {seed}: swapping visible gifts must change their effects.");

            (int Top, string Gifts, List<string> Rows) Run(int shuffle)
            {
                var game = ImportedDeck.CreateGame(deck, deck, seed, meta);
                var trace = new AutoMatchTrace(37, deck, deck, new BrainOptions(), true, false);
                trace.BeforeDecision(game);
                void Play(string id) => FairMove(game, trace, t => t is PlayCardTask && t.Source.Card.Id == id);
                void Pick(int id) => FairMove(game, trace, t => t is ChooseTask task && task.Choices.Contains(id));
                void End() => FairMove(game, trace, t => t is EndTurnTask);
                for (int i = 0; i < 2; i++)
                    FairMove(game, trace, t => t is ChooseTask c && c.Choices.Count == c.Controller.Choice.Choices.Count);
                while (game.Turn < (seat == 1 ? 13 : 12))
                {
                    if (game.Turn == 2) Play("GAME_005");
                    End();
                }
                var owner = game.CurrentPlayer;
                int original = owner.HandZone.First(c => c.Card.Id == card).Id;
                Play("JAIL_EVENT_100");
                int variant = owner.Choice.Choices.Single(id => game.IdEntityDic[id].Card.Id == WatfinAnswer);
                Pick(variant);
                Play("JAIL_719");
                End();
                End();
                Play("BE_566");
                Pick(original);
                Play("BE_566");
                // 只在第二次回洗前调整对照组的随机种子。实局位置和两项赠礼都由真实结算产生。
                if (shuffle != 0) game.SetRandomSeed(shuffle);
                Pick(variant);
                Play("EDR_856");
                string Gift(int id) => game.IdEntityDic[game.IdEntityDic[id][GameTag.DARK_GIFT_ENTITY]].Card.Id;
                int top = owner.DeckZone.TopCard.Id;
                var legal = Legal(game, trace.Steps.Count);
                var tasks = AutoChoiceTasks(legal).Cast<ChooseTask>().ToArray();
                var tokens = SrbEncode(game, trace, seat).State.Tokens.Where(t => t.Zone == 8).ToArray();
                Require(owner.DeckZone.Count == 2 && owner.Choice.Choices.Last() == top && tokens.Length == 2 &&
                    tokens.All(t => t.CardId == card && t.CompIds == null) && tokens[0].Attrs.SequenceEqual(tokens[1].Attrs),
                    $"Watfin {seed}: expected two identical encoded offers.");

                var rows = new List<string>();
                var loaded = Game.LoadSnapshotWithPools(game.SaveSnapshot(), meta.Manifest);
                var state = FairChoiceTemplate(loaded, seat, trace).Instantiate(3);
                var picks = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
                Require(tasks.Length == 2 && picks.Length == 2, "A tied option disappeared.");
                for (int i = 0; i < 2; i++)
                {
                    int id = tasks[i].Choices.Single();
                    var copy = game.CloneExact();
                    Apply(copy, ChooseTask.Pick(copy.CurrentPlayer, id));
                    var actual = copy.CurrentPlayer.HandZone.Last();
                    var branch = state.ApplyLegal(BotAction.From(picks[i])).FingerprintGame;
                    Require(picks[i].Choices.Single() == id && actual.Id == id &&
                        DarkGifts.GiftsOf(actual).Single().Card.Id == DarkGifts.Registry.Single(g => g.SpellId == Gift(id)).EnchantmentId &&
                        Result(actual) == Result(branch.CurrentPlayer.HandZone.Last()), "An action lost its variant or gift.");
                    rows.Add(Result(actual));
                }
                RecordChoiceSearch(game, trace, legal, rows, deck);
                Require(owner.DeckZone.TopCard.Id == top, "Gumbel changed the real deck.");
                return (top, Gift(original) + "/" + Gift(variant), rows);

                static string Result(IPlayable c) => c.Card.Name + "/" + string.Join(",", c.Card.Races) +
                    "/" + c.Cost + "/" + DarkGifts.GiftsOf(c).Single().Card.Id;
            }
        }
    }

    private static (Game, AutoMatchTrace, int) WatfinPrefix(int seat, params string[] remaining)
    {
        string[] shortDeck = [.. Enumerable.Repeat("CS2_182", 3 + seat), .. remaining];
        var plain = Enumerable.Repeat("CS2_182", 30).ToArray();
        var game = FairFixture(own: seat == 1 ? shortDeck : plain, enemy: seat == 1 ? plain : shortDeck, seed: 41);
        var trace = FairTrace(game);
        if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
        var owner = game.CurrentPlayer;
        owner.BaseMana = 10;
        var watfin = Add(owner, "JAIL_EVENT_100", Zone.HAND);
        game.SetRandomSeed(5);
        FairMove(game, trace, t => t.Source == watfin);
        int variant = owner.Choice.Choices.Single(id => game.IdEntityDic[id].Card.Id == WatfinAnswer);
        FairMove(game, trace, t => t is ChooseTask c && c.Choices.Contains(variant));
        Require(owner.DeckZone.Count == remaining.Length && AutoCardId(game.IdEntityDic[variant]) == "CORE_EX1_082" &&
            game.IdEntityDic[variant].Card.Name != Cards.FromId("CORE_EX1_082").Name, "Expected a renamed Mad Bomber.");
        return (game, trace, variant);
    }

    private static void ShuffleBack(Game game, AutoMatchTrace trace, int id)
    {
        var shuffle = Add(game.CurrentPlayer, "BE_566", Zone.HAND);
        FairMove(game, trace, t => t.Source == shuffle);
        FairMove(game, trace, t => t is ChooseTask c && c.Choices.Contains(id));
    }

    private static void RecordChoiceSearch(Game game, AutoMatchTrace trace, List<PlayerTask> legal, List<string> rows,
        ImportedDeck deck = null, string prefer = null, string preferTarget = null)
    {
        var evaluator = new BeamVerifyEvaluator {
            Prior = (st, h, a) => {
                Record(st, h);
                rows.Add(JsonSerializer.Serialize(a, AutoJson));
                if (preferTarget != null && a.TargetCardId == preferTarget) return 20;
                return prefer != null && a.SourceCardId == prefer ? 10 : 0;
            },
            Value = (st, h) => { Record(st, h); return 0; }
        };
        var options = AutoSearch(new() { ["search_mode"] = "gumbel", ["rollout_k"] = "8", ["lethal_k"] = "8",
            ["gumbel_m"] = "2", ["q_agg"] = "world2max", ["rollout_temp"] = "0" });
        var policy = new AutoStoneSeatPolicy(evaluator, 37, game.CurrentPlayer.PlayerId, deck, 0, 0, options, trace, 0, 1);
        var tasks = AutoFilterActions(legal, trace.Facts(game, game.CurrentPlayer), game.CurrentPlayer.Choice != null);
        GumbelSearchSnapshot search = null;
        policy.ObserveGumbel = snapshot => search = snapshot;
        var pick = policy.Choose(game, legal, recordPolicy: true);
        trace.BeforeTask(game, legal, pick, true);
        var step = trace.Steps[^1];
        Require(step.SearchVisits?.Sum() == 8 && tasks[step.ChosenIdx] == pick && evaluator.ValueBatches.Count > 0 &&
            search?.AllRollouts.Select(x => x.Lane.WorldIndex).Distinct().Count() == 2,
            "Gumbel lost a visit, skipped evaluation or returned a different task.");
        rows.Add(JsonSerializer.Serialize(step, AutoJson));
        // 测试求值器不加载模型，直接从每条搜索分支读取公开事件窗口。
        foreach (var (lane, _) in search.AllRollouts)
        {
            var (counts, recent) = lane.Log.PublicContext();
            rows.Add(JsonSerializer.Serialize(new { counts, recent }, AutoJson));
        }

        void Record(AutoState st, AutoEvent[] h)
        {
            rows.Add(JsonSerializer.Serialize(st, AutoJson));
            rows.Add(JsonSerializer.Serialize(h, AutoJson));
        }
    }

    private static void VerifyOfferTies()
    {
        var opening = FairFixture(mulligan: true);
        var masks = Legal(opening, 0);
        Require(masks.OfType<ChooseTask>().Any(t => t.Choices.Count == 0) &&
            masks.OfType<ChooseTask>().Any(t => t.Choices.Count > 1) && AutoChoiceTasks(masks).SequenceEqual(masks),
            "Mulligan subsets must stay in engine order.");
        // 通用赠礼接口允许同名的两个实物。已有留选或其他执行者不能借用这一次的配对。
        var game = FairFixture();
        var owner = game.CurrentPlayer;
        var cards = owner.DeckZone.Take(2).ToArray();
        game.SetRandomSeed(29);
        new EffectContext(game, owner.Id, owner.Hero.Id).DiscoverEntitiesWithDarkGift(cards);
        var ids = owner.Choice.Choices;
        Require(ids.Select(id => game.IdEntityDic[game.IdEntityDic[id][GameTag.DARK_GIFT_ENTITY]].Card.Id)
                .SequenceEqual(new[] { "EDR_100t5", "EDR_100t" }) &&
            FairChoiceOrder.For(owner).SequenceEqual(ids.AsEnumerable().Reverse()) &&
            FairChoiceOrder.Order(game, ids).SequenceEqual(ids) &&
            FairChoiceOrder.Order(game, ids, owner.Hero.Id).SequenceEqual(ids),
            "Only the current executor's gifts may break an otherwise identical tie.");

        foreach (int seat in new[] { 1, 2 })
        foreach (string source in new[] { "TLC_521", "JAIL_303", "JAIL_851" })
        foreach (string change in new[] { "private", "rush", "potion" })
        {
            var a = Run(seat, source, change, false);
            var b = Run(seat, source, change, true);
            Require(a.SequenceEqual(b), $"{source}/{seat}/{change}: tied offers inherited a private order.");
        }

        static List<string> Run(int seat, string source, string change, bool reverse)
        {
            var game = FairFixture(CardClass.ROGUE, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            var enemy = owner.Opponent;
            SabberStoneCore.Model.Zones.LimitedZone<IPlayable> zone = source == "TLC_521" ? enemy.DeckZone : enemy.HandZone;
            while (zone.Count > 0) enemy.SetasideZone.Add(zone.Remove(0));
            IPlayable Make(string ingredient) => Entity.FromCard(enemy, change == "potion"
                ? GeneratedDefinitionRules.Potion(Cards.FromId("CFM_621t3"), Cards.FromId(ingredient)) : Cards.FromId("CS2_182"), zone: zone);
            var first = Make("CFM_621t4");
            var last = Make("CFM_621t5");
            if (change == "private") Generic.AddEnchantmentBlock(game, Cards.FromId("EDR_100t5e"), enemy.Hero, first);
            if (change == "rush") first[GameTag.RUSH] = 1;
            if (reverse && source == "TLC_521")
            {
                enemy.DeckZone.SetEntity(0, last);
                enemy.DeckZone.SetEntity(1, first);
            }
            else if (reverse) enemy.HandZone.Swap(first, last);
            owner.BaseMana = 10;
            var card = Add(owner, source, Zone.HAND);
            FairMove(game, trace, t => t.Source == card);
            var original = owner.Choice.Choices;
            Require(original.Count == 2 && game.IdEntityDic[original[0]][DiscoverRealRules.BoundEntity] == (reverse ? last : first).Id,
                $"{source}: hidden objects were not exchanged.");
            var legal = Legal(game, trace.Steps.Count);
            var tasks = AutoChoiceTasks(legal).Cast<ChooseTask>().ToArray();
            var (root, events) = SrbEncode(game, trace, seat);
            var shown = root.Tokens.Where(t => t.Zone == 8).ToArray();
            Require(shown.Length == 2 && shown[0].CardId == shown[1].CardId && shown[0].Attrs[0] == shown[1].Attrs[0],
                "Expected two equal-name, equal-cost offers.");
            if (change == "private")
                Require(shown.All(t => t.CompIds == null) && shown[0].Attrs.SequenceEqual(shown[1].Attrs) &&
                    tasks.Select(t => t.Choices.Single()).SequenceEqual(original), "A private gift broke a visible tie.");
            if (change == "rush") Require(shown.Sum(t => t.Attrs[12]) == 1, "Missing visible Rush.");
            if (change == "potion") Require(shown.All(t => t.CompIds?.Length == 2) &&
                shown[0].CompIds[1] != shown[1].CompIds[1], "Missing visible ingredients.");
            var rows = new List<string> { JsonSerializer.Serialize(root, AutoJson), JsonSerializer.Serialize(events, AutoJson) };
            var template = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace);
            foreach (int seed in new[] { 3, 5 })
            {
                var state = template.Instantiate(seed);
                var world = state.FingerprintGame;
                var picks = AutoSearchTasks(state).OfType<ChooseTask>().ToArray();
                Require(picks.Length == 2, "Tied choices collapsed.");
                for (int i = 0; i < 2; i++)
                {
                    int id = tasks[i].Choices.Single();
                    int real = game.IdEntityDic[id][DiscoverRealRules.BoundEntity];
                    int sample = world.IdEntityDic[id][DiscoverRealRules.BoundEntity];
                    Require(picks[i].Choices.Single() == id && !DarkGifts.Has(world.IdEntityDic[sample]),
                        "Task changed or a private effect survived.");
                    var copy = game.CloneExact();
                    Apply(copy, ChooseTask.Pick(copy.CurrentPlayer, id));
                    var branch = state.ApplyLegal(BotAction.From(tasks[i])).FingerprintGame;
                    Require(DarkGifts.Has(copy.IdEntityDic[real]) == (change == "private" && first.Id == real),
                        "An actual hidden gift moved to a different card.");
                    if (source != "JAIL_851")
                        Require(Bound(copy) == real && Bound(branch) == sample, "A tied action targeted the wrong card.");
                    rows.Add($"{sample}/{world.IdEntityDic[sample][GameTag.RUSH]}/{world.IdEntityDic[sample].Card[GameTag.MODULAR_ENTITY_PART_2]}");
                }
            }
            return rows;

            int Bound(Game g) => source == "TLC_521" ? g.CurrentPlayer.Opponent.DeckZone.TopCard.Id :
                g.CurrentPlayer.BoardZone.Single(m => m.Card.Id == source).AppliedEnchantments
                    .Single(e => e.Card.Id == "JAIL_303e")[DiscoverRealRules.BoundEntity];
        }
    }
}

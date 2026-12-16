using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using SabberStoneCore.Tasks.SimpleTasks;

internal static partial class TurnValueExperiment
{
    public static int AutoStoneFairVerify()
    {
        FairMulligan();
        FairRepeatedChoices();
        FairRitualCounters();
        FairStartOfGame();
        FairTurnStartGear();
        FairHiddenShuffle();
        FairHandBinding();
        FairNestedDiscard();
        VerifyHandConditions();
        FairMapBinding();
        VerifyBoundActions();
        FairCapturedSpell();
        FairRiteReplay();
        VerifyHandOffers();
        VerifyDeckOffers();
        VerifyCultistMap();
        VerifyDirectDeckOffers();
        VerifyShortOfferOrder();
        VerifyOwnDeckProxies();
        VerifySavedOffers();
        VerifyUnderbellySlots();
        VerifyRetainedMaps();
        FairStoredComponents();
        FairWatfinOffers();
        FairAyaCoins();
        FairOpponentPlays();
        FairImportedHistory();
        FairKnownResources();
        FairSuspendedRewindBurn();
        FairAzshara();
        FairBoardReturns();
        FairEndTurnIds();
        FairRewind();
        VerifyRewindBurn(() => FairFixture(CardClass.DEMONHUNTER, seed: 1));
        VerifyAutonomousBurn();
        VerifyAnonymousBurn();
        FairDeckChanges();
        VerifyRetainedDeck();
        FairGeneratedDeckEntries();
        FairCopySpells();
        FairNabSource();
        FairReplacements();
        FairSearchHistory();
        GumbelBranchVerify();
        Console.WriteLine("PASS AutoStone fair view: mulligan, hidden deck, opponent plays and branch history");
        return 0;
    }

    private static void FairRepeatedChoices()
    {
        var deck = Enumerable.Range(0, 30).Select(i => i % 2 == 0 ? "CS2_182" : "CS2_029").ToArray();
        foreach (int seat in new[] { 1, 2 })
        {
            var game = FairFixture(own: deck);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var key = Add(game.CurrentPlayer, "JAIL_319", Zone.HAND);
            trace.BeforeDecision(game);
            FairMove(game, trace, t => t.Source == key);
            bool Refresh(PlayerTask t) => t is ChooseTask c && game.IdEntityDic[c.Choices.Single()].Card.Id == "JAIL_319t";
            trace = trace.ForkReplay();
            for (int n = 0; n <= 2; n++)
            {
                var before = game.Random.CaptureState();
                var log = trace.Log(seat).All();
                var other = trace.ForkReplay();
                var answer = new AutoEvent(game.Turn, 19, AutoChoose + 1, true, "", "", 0, new float[6]);
                other.Log(seat).SeedHistory(log.Append(answer with { Turn = game.Turn - 1 })
                    .Concat(Enumerable.Repeat(answer with { IsOwn = false }, 257)), game.Turn);
                var clean = trace.ForkReplay();
                clean.Log(seat).SeedHistory([], game.Turn);
                var template = GumbelTemplate(game, seat, trace);
                var move = BotAction.From(Legal(game, trace.Steps.Count).Single(Refresh));
                foreach (int seed in new[] { 1091239010, -37 })
                {
                    var original = GumbelTemplate(game, seat, clean).Instantiate(seed).FingerprintGame;
                    if (n != 0) original.SetRandomSeed(((long)n << 32) | unchecked((uint)seed));
                    var expected = original.Random.CaptureState();
                    var root = template.Instantiate(seed);
                    var view = root.FingerprintGame;
                    Require(view.Random.CaptureState().Equals(expected) &&
                        view.CurrentPlayer.DeckZone.Select(c => (c.Id, c.Card.Id))
                            .SequenceEqual(original.CurrentPlayer.DeckZone.Select(c => (c.Id, c.Card.Id))),
                        $"Choice {n} in seat {seat} changed the deck or used the wrong effect stream.");
                    var first = root.Apply(move).FingerprintGame.Random.CaptureState();
                    Require(root.Apply(move).FingerprintGame.Random.CaptureState().Equals(first) &&
                        view.Random.CaptureState().Equals(expected) && template.Instantiate(seed).FingerprintGame.Random.CaptureState().Equals(expected) &&
                        GumbelTemplate(game, seat, other).Instantiate(seed).FingerprintGame.Random.CaptureState().Equals(expected),
                        "A sibling, history window or private answer changed a repeated search.");
                }
                Require(game.Random.CaptureState().Equals(before), "Choice search consumed live randomness.");
                FairMove(game, trace, n < 2 ? Refresh : t => t is ChooseTask && !Refresh(t));
            }
            var ordinary = GumbelTemplate(game, seat, trace).Instantiate(37).FingerprintGame;
            var rng = game.Random.Clone();
            rng.SetSeed(37);
            Require(ordinary.Random.CaptureState().Equals(rng.CaptureState()), "Choice seed leaked into ordinary play.");
        }
    }

    private static void FairRitualCounters()
    {
        foreach (int observer in new[] { 1, 2 })
        foreach (int caster in new[] { 1, 2 })
        {
            string baseline = null;
            int firstProxy = 0;
            foreach (string hidden in new[] { "CS2_182", "EX1_154" })
            {
                var deck = Enumerable.Repeat("CS2_182", 30).ToArray();
                deck[14] = hidden;
                var other = Enumerable.Repeat("CS2_182", 30).ToArray();
                var game = FairFixture(CardClass.DRUID, observer == 1 ? other : deck, observer == 1 ? deck : other);
                var trace = FairTrace(game);
                if (caster == 2) FairMove(game, trace, t => t is EndTurnTask);
                var p = Seat(game, caster);
                p.BaseMana = 10;
                var source = Add(p, "OG_281", Zone.HAND);
                trace.BeforeDecision(game);
                FairMove(game, trace, t => t is PlayCardTask && t.Source == source);
                if (caster != observer) FairMove(game, trace, t => t is EndTurnTask);
                Require(Seat(game, 3 - observer).DeckZone.Any(c => c.Card.Id == hidden),
                    "Ritual fixture must keep the changed card hidden.");
                var copy = SrbFair(game, observer, 37, trace.Ledger(observer)).FingerprintGame;
                Require(p.SeenCthun && copy.IdEntityDic.TryGetValue(p.ProxyCthun, out var proxy) &&
                    proxy.Card.Id == "OG_279", "Missing ritual proxy in search.");
                Require(p.ProxyCthun != firstProxy, "Ritual fixture must vary the proxy id.");
                firstProxy = p.ProxyCthun;
                var (state, history) = SrbEncode(game, trace, observer);
                Require(state.Tokens.All(t => t.CardId != "TAG_434"), "Ritual proxy id in public counters.");
                string data = JsonSerializer.Serialize(state, AutoJson) + JsonSerializer.Serialize(history, AutoJson);
                baseline ??= data;
                Require(data == baseline, "Hidden card changed public ritual inputs.");
            }
        }
    }

    private static Game FairFixture(CardClass hero = CardClass.MAGE, string[] own = null, string[] enemy = null,
        bool mulligan = false, int seed = 37)
    {
        own ??= Enumerable.Repeat("CS2_182", 30).ToArray();
        var game = new Game(new GameConfig
        {
            Player1HeroClass = hero, Player2HeroClass = hero,
            Player1Deck = own.Select(Cards.FromId).ToList(), Player2Deck = (enemy ?? own).Select(Cards.FromId).ToList(),
            FormatType = FormatType.FT_WILD, RandomSeed = seed, StartPlayer = 1, Shuffle = false,
            DrawWithRandom = false, SkipMulligan = !mulligan, History = true, Logging = false
        });
        game.StartGame();
        return game;
    }

    private static AutoMatchTrace FairTrace(Game game, bool opening = false, bool privileged = false)
    {
        static ImportedDeck Deck(Controller p) => new($"seat{p.PlayerId}", "", FormatType.FT_WILD,
            p.Hero.Card, p.DeckCards.ToArray(), new Dictionary<string, string[]>());
        var trace = new AutoMatchTrace(37, Deck(game.Player1), Deck(game.Player2), new BrainOptions(), opening, privileged);
        trace.BeforeDecision(game);
        return trace;
    }

    private static void FairMove(Game game, AutoMatchTrace trace, Func<PlayerTask, bool> select)
    {
        var legal = Legal(game, trace.Steps.Count);
        var task = legal.First(select);
        trace.BeforeTask(game, legal, task, true);
        Apply(game, task);
        trace.AfterTask(game);
        trace.BeforeDecision(game);
    }

    private static void VerifyAutonomousBurn()
    {
        foreach (int burns19 in new[] { 1, 2 })
        foreach (int burns20 in new[] { 0, 1 })
        {
            var deck = Enumerable.Repeat("CS2_182", 30).ToArray();
            deck[0] = "BE_009";
            // 硬币和尤格腾出两格，次回合首抽和第一张法术补满手牌。
            for (int i = 1; i <= burns19 + 1; i++) deck[^i] = "CATA_785";
            var game = FairFixture(enemy: deck);
            var trace = FairTrace(game);
            void End() => FairMove(game, trace, t => t is EndTurnTask);
            void Play(string id) => FairMove(game, trace, t => t is PlayCardTask && t.Source.Card.Id == id);
            while (game.Turn < 17) End();
            if (burns20 == 0) Play("CS2_182");
            End();
            Play("GAME_005");

            // 尤格在第 19 回合自主抽取法术，下一次外部决策已是第 20 回合。
            int cursor = trace.Log(1).Count;
            Play("BE_009");
            Require(game.Turn == 20 && game.CurrentPlayer == game.Player1, "Expected Yogg to finish turn 19.");
            foreach (int seat in new[] { 1, 2 })
            {
                var log = trace.Log(seat);
                var added = log.Since(cursor);
                Require(added.Length == 1 + burns19 + burns20 &&
                    added[0] is { Turn: 18, SourceCardId: "BE_009" }, "Unexpected autonomous turn history.");
                for (int i = 1; i <= burns19; i++)
                    Require(added[i] is { Turn: 19, EventType: AutoCardBurnedEventType, SourceCardId: "CATA_785" } &&
                        added[i].TurnStep == i && added[i].IsOwn == (seat == 2), "Lost an autonomous turn burn.");
                if (burns20 == 1)
                    Require(added[^1] is { Turn: 20, TurnStep: 1, EventType: AutoCardBurnedEventType, SourceCardId: "CS2_182" }
                        && added[^1].IsOwn == (seat == 1), "Opening draw did not start a new turn.");
                Require(log.TurnStep == burns20 && SrbEncode(game, trace, seat).State.Dense128[107] == burns20 / 10f,
                    $"Seat {seat}: expected {burns20} burns on turn 20, got step {log.TurnStep}.");
            }
            End();
            var step = trace.Steps[^1];
            Require(step.Turn == 20 && step.EventCursor == cursor + 1 + burns19 + burns20 &&
                step.State.Dense128[107] == burns20 / 10f, "Turn 20 sample inherited a previous turn's burn.");
        }
    }

    private static void FairMulligan()
    {
        string[] deck = ["JAIL_384", "DINO_410t", "CS2_101t", "CS2_182", "CS2_182", "CS2_182", "CS2_182"];
        var game = FairFixture(own: deck, mulligan: true);
        var trace = FairTrace(game, opening: true);
        for (int seat = 2; seat >= 1; seat--)
        {
            Require(game.Step == Step.BEGIN_MULLIGAN && trace.Log(1).Count == 0 && trace.Log(2).Count == 0 &&
                trace.Openings.Length == 0, "Start-of-game events or cards appeared before both players responded.");
            FairMove(game, trace, t => t.Controller.PlayerId == seat && t is ChooseTask c && c.Choices.Count == 0);
        }
        Require(trace.Steps.Count == 0 && trace.Openings.Length == 2, "Mulligans became policy targets.");
        foreach (var sample in trace.Openings)
        {
            var hand = sample.State.Tokens.Where(t => t.Zone == 3).Select(t => t.CardId).Where(id => id != "GAME_005");
            var rest = sample.State.OwnDeck.SelectMany(c => Enumerable.Repeat(c.Id, c.Count));
            Require(AutoCounts(hand.Concat(rest)).SequenceEqual(AutoCounts(deck.Append("DINO_410t"))),
                "Opening lost an original or a publicly declared legendary copy.");
            var events = trace.Log(sample.Seat).All();
            Require(events.Length == 2 && events.Count(e => e.IsOwn) == 1 &&
                events.All(e => e.EventType == AutoStartOfGameEventType && e.SourceCardId == "JAIL_384"),
                "Mulligan or replacement card entered the public log.");
        }
    }

    private static void FairStartOfGame()
    {
        static (Game Game, AutoMatchTrace Trace) Open(string first, string second)
        {
            static string[] Deck(string id) =>
                [id, "CS2_182", "CS2_029", "CS2_182", "CS2_182", "CS2_182", "CS2_182", "CS2_182"];
            var game = FairFixture(own: Deck(first), enemy: Deck(second), mulligan: true);
            var trace = FairTrace(game);
            for (int seat = 2; seat >= 1; seat--)
                FairMove(game, trace, t => t.Controller.PlayerId == seat && t is ChooseTask c && c.Choices.Count == 0);
            return (game, trace);
        }

        var (game, trace) = Open("JAIL_384", "EDR_000");
        var triggers = game.PowerHistory.Full.OfType<SabberStoneCore.Kettle.PowerHistoryBlockStart>()
            .Where(b => b.BlockType == BlockType.TRIGGER && game.IdEntityDic.ContainsKey(b.Source))
            .Select(b => game.IdEntityDic[b.Source].Card.Id).Where(id => id is "JAIL_384" or "EDR_000").ToArray();
        Require(triggers.SequenceEqual(["EDR_000", "JAIL_384"]), "Unexpected engine trigger order.");
        foreach (int seat in new[] { 1, 2 })
        {
            var raw = trace.Log(seat).All();
            Require(raw.Select(e => e.SourceCardId).SequenceEqual(triggers) && raw[0].IsOwn == (seat == 2) &&
                raw[1].IsOwn == (seat == 1) && raw[0].TurnStep == 0 && raw[1].TurnStep == 1,
                "Start-of-game history differs from actual trigger order.");
        }

        static string State(string id)
        {
            var (game, trace) = Open("CS2_182", id);
            var view = SrbFair(game, 1, 37, trace.Ledger(1));
            Require(!view.FingerprintGame.IdEntityDic.Values.Any(e => e.Controller.PlayerId == 2 &&
                e.NativeTags.ContainsKey(SabberStoneCore.Actions.StartOfGameRules.Pending)),
                "Opponent's internal start-of-game tag survived projection.");
            var (state, raw) = SrbEncode(game, trace, 1);
            Require(id == "CS2_182" ? raw.Length == 0 :
                raw.Single() is { EventType: AutoStartOfGameEventType, IsOwn: false } e && e.SourceCardId == id,
                "Raw trigger record changed.");
            return JsonSerializer.Serialize(state, AutoJson);
        }

        string control = State("CS2_182");
        Require(control == State("JAIL_800") && control == State("JAIL_384"),
            "An ineffective opponent trigger changed the state outside the raw log.");
    }

    private static void FairTurnStartGear()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (int gears in new[] { 1, 2 })
        {
            var game = FairFixture(CardClass.WARRIOR);
            var trace = FairTrace(game);
            if (seat == 1) FairMove(game, trace, t => t is EndTurnTask);
            var p = Seat(game, seat);
            Add(p, "BE_600", Zone.PLAY);
            for (int i = 0; i < gears; i++)
                Entity.FromCard(p, Cards.FromId("JAIL_386t"), zone: p.DeckZone);
            int deck = p.DeckZone.Count, hand = p.HandZone.Count;
            FairMove(game, trace, t => t is EndTurnTask);
            Require(game.CurrentPlayer == p && game.Step == Step.MAIN_ACTION && p.Hero.Armor == 2 * gears &&
                p.DeckZone.Count == deck - 1 - 2 * gears && p.HandZone.Count == hand + 1 + gears,
                $"Gear and Animator draws must settle before seat {seat} acts ({gears} Gears).");
            var copy = Seat(SrbFair(game, seat, 37, trace.Ledger(seat)).FingerprintGame, seat);
            Require(copy.HandZone.Count == p.HandZone.Count && copy.DeckZone.Count == p.DeckZone.Count,
                "Turn-start draws changed when projecting the acting player's search world.");
        }
    }

    private static void FairHiddenShuffle()
    {
        static (string Input, string[] Hidden) Sample(int seed)
        {
            var game = FairFixture(CardClass.DRUID, seed: seed);
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            var source = Add(p, "CATA_136", Zone.HAND);
            var trace = FairTrace(game);
            FairMove(game, trace, t => t.Source == source);
            var hidden = p.DeckZone.Where(c => c.Card.Id != "CS2_182").Select(c => c.Card.Id).ToArray();
            var state = SrbEncode(game, trace, 1).State;
            Require(hidden.Length == 5 && state.OwnDeck.SequenceEqual([new CountAtom("CS2_182", 26)]),
                "Randomly shuffled cards must increase deck size without revealing their identities.");
            return (JsonSerializer.Serialize(state, AutoJson), hidden);
        }
        var a = Sample(37);
        var b = Sample(53);
        Require(!a.Hidden.Order().SequenceEqual(b.Hidden.Order()) && a.Input == b.Input,
            "A hidden shuffle changed the policy input.");
    }

    private static void FairHandBinding()
    {
        const string binding = "BE_EVENT_103e";
        var game = FairFixture(CardClass.WARLOCK);
        var owner = game.CurrentPlayer;
        owner.BaseMana = 10;
        var fiend = Add(owner, "BE_EVENT_103", Zone.HAND);
        var trace = FairTrace(game, privileged: true);
        var before = owner.HandZone.Count - 1;
        FairMove(game, trace, t => t.Source == fiend);
        var effect = owner.AppliedEnchantments.Single(e => e.Card.Id == binding);
        int a = effect[GameTag.TAG_SCRIPT_DATA_NUM_1], b = effect[GameTag.TAG_SCRIPT_DATA_NUM_2];
        Require(owner.HandZone.Count == before + 2 && a == owner.HandZone[before].Id &&
            b == owner.HandZone[before + 1].Id, "Treasure Fiend must still bind the actual draws.");

        static void Check(Game game, AutoMatchTrace trace, int first, int second)
        {
            var opponent = SrbEncode(game, trace, 2).State;
            Require(opponent.Tokens.All(t => t.CardId != binding), "Opponent received private hand binding.");
            var own = SrbEncode(game, trace, 1).State.Tokens.Single(t => t.CardId == binding);
            Require(own.Zone == 6 && own.Attrs[8] == AutoSignedLog(first) && own.Attrs[9] == AutoSignedLog(second),
                "Owner must only receive current hand slots for the bound pair.");
        }
        Check(game, trace, before + 1, before + 2);
        var copy = game.CloneExact();
        var player = copy.Player1;
        SabberStoneCore.Actions.Generic.DiscardBlock(player, player.HandZone[0]);
        Check(copy, FairTrace(copy), before, before + 1);
        SabberStoneCore.Actions.Generic.DiscardBlock(player, player.HandZone.Single(c => c.Id == b));
        Check(copy, FairTrace(copy), 0, before);
        Check(game, trace, before + 1, before + 2);
        FairMove(game, trace, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
        FairMove(game, trace, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
        var recorded = trace.Steps.Last();
        Require(recorded.OppHandIds.Length == before + 2 && recorded.State.Tokens.All(t => t.CardId != binding),
            "Opponent hand labels must stay separate from policy inputs.");
    }

    private static void FairNestedDiscard()
    {
        foreach (bool composite in new[] { false, true })
        {
            var game = FairFixture(CardClass.HUNTER, ["CS2_182", "CS2_182", "CS2_182", "CS2_182", "CATA_136", "CS2_182"]);
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            var imp = Add(p, "JAIL_398", Zone.HAND);
            var body = Add(p, "TLC_603", Zone.HAND);
            var maluk = Cards.FromId("TIME_042");
            var source = Entity.FromCard(p, composite
                ? Card.CreateZombeastCard(maluk, Cards.FromId("CS2_172"), modifyTags: true, eventReward: true)
                : maluk, zone: p.HandZone);
            var trace = FairTrace(game);
            FairMove(game, trace, t => t is PlayCardTask && t.Source == body);
            Require(p.HandZone.Last().Card.Id == "CATA_136", "Platysaur must draw the last card of the discard batch.");

            // JAIL_398 的伤害击杀 TLC_603，亡语先弃掉抽到的牌，随后才记录 JAIL_398 本身。
            var before = p.HandZone.Select(c => c.Id).ToArray();
            var expected = before.Where(id => id != source.Id && id != imp.Id).Append(imp.Id).ToArray();
            bool Play(PlayerTask t) => t is PlayCardTask && t.Source == source;
            var move = BotAction.From(Legal(game, trace.Steps.Count).First(Play));
            var root = SrbFair(game, 1, 37, trace.Ledger(1));
            var branch = root.ApplyLegal(move);
            var consumed = SrbFair(game, 1, 37, trace.Ledger(1)).ApplyConsumable(move, true);
            FairMove(game, trace, Play);
            foreach (var result in new[] { game, branch.FingerprintGame, consumed.FingerprintGame })
            {
                var owner = result.Player1;
                Require(owner.DiscardedEntities.SequenceEqual(expected) &&
                    expected.All(id => result.IdEntityDic[id].Zone == owner.GraveyardZone) &&
                    result.IdEntityDic[body.Id].Zone == owner.GraveyardZone &&
                    owner.Hero.Damage == 3 && owner.Opponent.Hero.Damage == 3,
                    $"{source.Card.Id}: nested discard or Impfernal damage resolved incorrectly.");
                Require(owner.HandZone.Count == 1 && owner.HandZone[0].Card.Id == "TIME_042t" &&
                    owner.HandZone[0][GameTag.DISPLAYED_CREATOR] == source.Id,
                    $"{source.Card.Id}: expected exactly one Banana from the played entity.");
            }
            var parent = root.FingerprintGame.Player1;
            Require(parent.DiscardedEntities.Count == 0 && parent.Hero.Damage == 0 &&
                parent.HandZone.Select(c => c.Id).SequenceEqual(before) && parent.BoardZone.Single().Id == body.Id,
                "A nested discard mutated the search root.");

            if (composite) continue;
            var copy = root.FingerprintGame.CloneExact();
            var hand = copy.Player1.HandZone;
            var drawn = hand.Last();
            var tail = hand[0];
            var stack = new TaskStack { Playables = new[] { copy.IdEntityDic[imp.Id], drawn, tail } };
            new DiscardTask(EntityType.STACK).Process(copy, copy.Player1, copy.IdEntityDic[source.Id], null, stack);
            Require(copy.Player1.DiscardedEntities.SequenceEqual(new[] { drawn.Id, imp.Id, tail.Id }) &&
                hand.Count == before.Length - 3 && copy.IdEntityDic[source.Id].Zone == hand,
                "A selected discard batch must skip the departed card and continue with its remaining targets.");
        }
    }

    private static void FairMapBinding()
    {
        foreach (var (id, hero) in new[] { ("TLC_435", CardClass.DEATHKNIGHT), ("TLC_442", CardClass.PALADIN),
                                           ("TLC_900", CardClass.DEMONHUNTER) })
        {
            var game = FairFixture(hero);
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            var map = Add(p, id, Zone.HAND);
            var trace = FairTrace(game);
            FairMove(game, trace, t => t.Source == map);
            Require(p.Choice?.Choices.Count >= 2, $"{id}: expected a discovery.");
            int chosen = p.Choice.Choices[1];
            FairMove(game, trace, t => t is ChooseTask choice && choice.Choices.Contains(chosen));
            var effect = p.AppliedEnchantments.Single(e => e.Card.Id == id + "e");
            var facts = trace.Facts(game, p);
            Require(facts.Own.Hand.Single(facts.IsBoundHand).EntityId == chosen,
                $"{id}: only the selected copy may receive the second discovery.");
            var own = SrbEncode(game, trace, 1).State.Tokens.Single(t => t.CardId == id + "e");
            Require(p.HandZone.Last().Id == chosen && effect[GameTag.TAG_SCRIPT_DATA_NUM_1] == chosen &&
                effect[GameTag.TAG_SCRIPT_DATA_NUM_2] > 0 && own.Zone == 6 &&
                own.Attrs[8] == AutoSignedLog(p.HandZone.Count) && own.Attrs[9] == 0,
                $"{id}: expected only the selected hand position.");
            Require(SrbEncode(game, trace, 2).State.Tokens.All(t => t.CardId != id + "e"),
                $"{id}: private choice exposed to opponent.");
        }
    }

    private static void FairRiteReplay()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            var game = FairFixture(CardClass.ROGUE, seed: 41);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var rite = Add(owner, "CATA_785", Zone.HAND);
            var paid = Add(owner, "CATA_785", Zone.HAND);
            var replay = Add(owner, "JAIL_500", Zone.HAND);
            FairMove(game, trace, t => t.Source == rite);
            var root = FairChoiceTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace).Instantiate(3);
            foreach (var spell in new[] { paid, replay })
            {
                bool Match(PlayerTask t) => t is PlayCardTask && t.Source.Id == spell.Id &&
                    (spell == replay || t.Target?.Id == owner.Opponent.Hero.Id);
                var live = game.CloneExact();
                Apply(live, live.CurrentPlayer.Options().First(Match));
                var branch = root.ApplyLegal(BotAction.From(AutoSearchTasks(root).First(Match))).FingerprintGame;
                foreach (var result in new[] { live, branch })
                {
                    var player = Seat(result, seat);
                    Require(HeraldRules.Count(player) == 2 && player.Opponent.Hero.Damage == (spell == paid ? 3 : 0) &&
                        result.Turn == game.Turn + (spell == replay ? 1 : 0),
                        "Rite must Herald once on replay and only deal Combo damage when played from hand.");
                }
            }
        }
    }

    private static void FairCapturedSpell()
    {
        var game = FairFixture(CardClass.DRUID);
        var owner = game.CurrentPlayer;
        owner.BaseMana = 10;
        var spell = Add(owner, "CS2_029", Zone.HAND);
        var ursol = Add(owner, "EDR_259", Zone.HAND);
        var trace = FairTrace(game);
        FairMove(game, trace, t => t.Source == ursol);
        var aura = owner.SecretZone.Auras.Single(c => c.Card.Id == "EDR_259e1");
        var stored = PayloadRules.Entries(aura, 1).Single();
        int duration = aura[GameTag.TAG_SCRIPT_DATA_NUM_2];
        Require(stored.Card.Id == spell.Card.Id && duration > 0, "Ursol must still capture the hand spell.");
        foreach (var seat in new[] { 1, 2 })
        {
            var token = SrbEncode(game, trace, seat).State.Tokens.Single(t => t.CardId == aura.Card.Id);
            Require(token.Attrs[8] == 0 && token.Attrs[9] == AutoSignedLog(duration),
                "Ursol must only expose the public duration in script fields.");
            Require((token.CompIds?.Contains(spell.Card.Id) == true) == (seat == 1),
                "Only Ursol's owner can see the captured spell.");
        }
        Require(aura[GameTag.TAG_SCRIPT_DATA_NUM_1] == stored.Id, "Ursol lost the authoritative spell reference.");
        foreach (var tag in new[] { GameTag.CREATOR, GameTag.DISPLAYED_CREATOR })
        {
            aura[tag] = stored.Id;
            var token = SrbEncode(game, trace, 2).State.Tokens.Single(t => t.CardId == aura.Card.Id);
            Require(token.CompIds?.Contains(stored.Card.Id) != true, "Hidden stored spell leaked through creator.");
            aura[tag] = ursol.Id;
            token = SrbEncode(game, trace, 2).State.Tokens.Single(t => t.CardId == aura.Card.Id);
            Require(token.CompIds?.Contains(ursol.Card.Id) == true, "Public creator lost.");
        }
    }

    private static void FairStoredComponents()
    {
        var game = FairFixture();
        var owner = game.CurrentPlayer;
        var hosts = new[] { "MEND_046t", "TIME_704t", "BE_055t", "EDR_454t" };
        foreach (var id in hosts)
        {
            bool egg = id == "EDR_454t";
            var host = Add(owner, id, egg ? Zone.PLAY : Zone.HAND);
            var payload = PayloadRules.StoreCard(host, id == "BE_055t" ? PayloadRules.WeaponSpell : 1,
                Cards.FromId(egg ? "EX1_043" : "CS2_005"), PayloadPolicy.Copy |
                (egg ? PayloadPolicy.ShowAll : PayloadPolicy.ShowOwner));
            host[GameTag.TAG_SCRIPT_DATA_NUM_1] = payload.Id;
        }
        var trace = FairTrace(game);
        foreach (var seat in new[] { 1, 2 })
        {
            var tokens = SrbEncode(game, trace, seat).State.Tokens;
            var egg = tokens.Single(t => t.CardId == "EDR_454t");
            Require(egg.Attrs[41] == 0 && egg.CompIds.Contains("EX1_043"),
                "Both players should see the stored Dragon without its entity number.");
            if (seat == 2)
                Require(!tokens.Any(t => t.CompIds?.Contains("CS2_005") == true), "Private stored spell exposed.");
            else foreach (var id in hosts.Take(3))
            {
                var token = tokens.Single(t => t.CardId == id);
                Require(token.Attrs[3] == 0 && token.Attrs[4] == 0 && token.CompIds.Contains("CS2_005"),
                    $"{id}: expected the spell identity without its entity number.");
            }
        }
    }

    private static void FairWatfinOffers()
    {
        var seen = new HashSet<string>();
        for (int seed = 1; seed <= 120 && seen.Count < 5; seed++)
        {
            var game = FairFixture();
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var source = (Minion)Add(owner, "JAIL_EVENT_100", Zone.HAND);
            var trace = FairTrace(game);
            game.SetRandomSeed(seed);
            FairMove(game, trace, t => t.Source == source);
            var chosen = owner.Choice.Choices.Select(i => game.IdEntityDic[i]).Single(e => e.Card.Id == "JAIL_EVENT_100t");
            var card = chosen.Card;
            var original = Cards.FromAssetId(card[GameTag.MODULAR_ENTITY_PART_1]);
            if (!seen.Add(card.Cost != original.Cost ? "cost" : card.ATK != original.ATK ? "attack" :
                card.Health != original.Health ? "health" : card.Name != original.Name ? "name" : "race")) continue;
            var copy = game.CloneExact();
            DiscoverRealRules.RedactSuspiciousOffers(copy);
            var expected = SrbEncode(copy, FairTrace(copy), 1).State.Tokens.Where(t => t.Zone == 8);
            var offers = SrbEncode(game, trace, 1).State.Tokens.Where(t => t.Zone == 8).ToArray();
            Require(offers.Length == 3 && JsonSerializer.Serialize(offers, AutoJson) == JsonSerializer.Serialize(expected, AutoJson),
                "Watfin offers must match the visible definitions without the answer marker.");
            FairMove(game, trace, t => t is ChooseTask choice && choice.Choices.Contains(chosen.Id));
            var step = trace.Steps.Last();
            var action = step.Actions[step.ChosenIdx];
            Require(action.TargetCardId == original.Id && step.State.Tokens[action.TargetTokenIdx - 1].CardId == original.Id &&
                trace.Log(1).Recent().Last().TargetCardId == original.Id && trace.Log(2).Recent().Last().TargetCardId == "",
                "Watfin must not disclose the answer through actions or public events.");
            Require(chosen.Card.Id == "JAIL_EVENT_100t" && source.AttackDamage == 4 && owner.HandZone.Contains(chosen),
                "Projecting Watfin must preserve the authoritative reward and card.");
            var hand = SrbEncode(game, trace, 1).State.Tokens.Last(t => t.Zone == 3);
            Require(hand.CardId == original.Id && hand.Attrs[31] == 0 && !AutoHasParts(hand.CompRoles),
                "Watfin's chosen card should retain its public identity in hand.");
            var shuffled = game.CloneExact(history: true);
            var player = shuffled.CurrentPlayer;
            var ledger = OwnDeckLedger.Observe(shuffled, player, null);
            int before = ledger.Known(shuffled, player).GetValueOrDefault(original.Id);
            var returned = shuffled.IdEntityDic[chosen.Id];
            Generic.ShuffleIntoDeck(player, player.Hero, player.HandZone.Remove(returned));
            ledger = OwnDeckLedger.Observe(shuffled, player, ledger);
            var deck = ledger.Known(shuffled, player);
            Require(!deck.ContainsKey(WatfinAnswer) && deck.GetValueOrDefault(original.Id) == before + 1,
                "A shuffled Watfin card must be tracked by its visible definition.");
            Generic.Draw(player, returned);
            var after = OwnDeckLedger.Observe(shuffled, player, ledger).Known(shuffled, player);
            Require(!after.ContainsKey(WatfinAnswer) && after.GetValueOrDefault(original.Id) == before,
                "Drawing the card must remove the visible definition.");
            owner.HandZone.Remove(chosen);
            Generic.SummonBlock(game, (Minion)chosen, -1, null);
            foreach (var seat in new[] { 1, 2 })
            {
                var token = SrbEncode(game, trace, seat).State.Tokens.Single(t =>
                    t.Zone == (seat == 1 ? 4 : 5) && t.CardId == original.Id);
                Require(!AutoHasParts(token.CompRoles), "Watfin answer leaked through a board component.");
            }
            var holder = Add(owner, "CAP_805t", Zone.HAND);
            Enchantment.GetInstance(owner, source, holder, Cards.FromId("CAP_805e")).CapturedCard = card;
            var held = SrbEncode(game, trace, 1).State.Tokens.Single(t => t.CardId == "CAP_805t");
            Require(held.CompIds[0] == original.Id && held.CompRoles[0] == CompHeldMinion &&
                !held.CompIds.Contains(WatfinAnswer), "Captured minion must retain only its visible identity.");
        }
        Require(seen.Count == 5, "Missing Watfin mutations.");
    }

    private static void FairAyaCoins()
    {
        string[] deck = ["JAIL_504", .. Enumerable.Repeat("CS2_182", 29)];
        var ordinary = Enumerable.Repeat("CS2_182", 30).ToArray();
        foreach (bool firstAya in new[] { false, true })
        foreach (bool secondAya in new[] { false, true })
        {
            var opening = FairFixture(CardClass.ROGUE, firstAya ? deck : ordinary, secondAya ? deck : ordinary,
                mulligan: true);
            int first = firstAya && !secondAya ? 2 : 1;
            var openingTrace = FairTrace(opening, opening: true);
            Require(openingTrace.FirstSeat == first && Seat(opening, first)[GameTag.FIRST_PLAYER] == 1 &&
                Seat(opening, 3 - first)[GameTag.FIRST_PLAYER] == 0, "Missing or duplicated starting seat.");
            Require(Seat(opening, first).HandZone.Count == 3 && Seat(opening, 3 - first).HandZone.Count == 5 &&
                Seat(opening, 3 - first).HandZone.Count(c => c.Card.Id == "GAME_005") == 1,
                "Aya must preserve the opening hand and second player's Coin.");
            for (int i = 0; i < 2; i++)
                FairMove(opening, openingTrace, t => t is ChooseTask c && c.Choices.Count == 0);
            foreach (int seat in new[] { first, 3 - first })
            {
                int expected = seat == first ? 1 : 0;
                Require(openingTrace.Openings.Single(s => s.Seat == seat).State.Dense128[33] == expected &&
                    SrbEncode(opening, openingTrace, seat).State.Dense128[33] == expected,
                    "AutoStone must encode initiative consistently after the mulligan.");
                FairMove(opening, openingTrace, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
                Require(openingTrace.Steps[^1].Seat == seat && openingTrace.Steps[^1].State.Dense128[33] == expected &&
                    openingTrace.EotSamples[^1].Seat == seat && openingTrace.EotSamples[^1].State.Dense128[33] == expected,
                    "AutoStone must preserve initiative across the turn boundary.");
            }
            opening.FirstPlayer = Seat(opening, 3 - first);
            Require(opening.FirstPlayer.PlayerId == 3 - first && Seat(opening, first)[GameTag.FIRST_PLAYER] == 0,
                "Installing a live first player must replace the placeholder opening.");
        }
        string baseline = null;
        foreach (string coin in new[] { "JAIL_504t", "JAIL_504t2", "JAIL_504t3" })
        {
            var game = FairFixture(CardClass.ROGUE);
            var owner = game.CurrentPlayer;
            owner.BaseMana = 10;
            var aya = Add(owner, "JAIL_504", Zone.HAND);
            var trace = FairTrace(game, privileged: true);
            FairMove(game, trace, t => t.Source == aya);
            int id = owner.Choice.Choices.Single(n => game.IdEntityDic[n].Card.Id == coin);
            FairMove(game, trace, t => t is ChooseTask task && task.Choices.Contains(id));
            int dbf = Cards.FromId(coin).AssetId;
            var own = SrbEncode(game, trace, 1).State;
            Require(own.Dense128[96] == MetaSearchNet.EncodeCoinReplacement(dbf) &&
                own.Tokens.Any(t => t.Zone == 6 && t.CardId == coin) && owner.HandZone.Count(c => c.Card.Id == coin) == 3,
                "Aya owner lost their coin policy.");
            var enemy = SrbEncode(game, trace, 2).State;
            Require(enemy.Dense128[98] == 0 && !enemy.Tokens.Any(t => t.Zone == 7 && t.CardId == coin),
                "Private Aya choice in the other seat's dense or effect tokens.");
            string view = JsonSerializer.Serialize(enemy, AutoJson);
            baseline ??= view;
            Require(view == baseline, "Opponent could distinguish private Aya choices.");
            var root = SrbFair(game, 2, 37, trace.Ledger(2));
            Require(root.FingerprintGame.Player1[PayloadRules.CoinReplacement] == 0 &&
                !root.Facts.Opponent.PublicTags.ContainsKey(PayloadRules.CoinReplacement) &&
                owner[PayloadRules.CoinReplacement] == dbf, "Aya leaked to a search clone or changed the real game.");
            FairMove(game, trace, t => t.Source?.Card.Id == coin);
            Require(trace.Log(2).Recent().Last().SourceCardId == coin, "Playing the coin must reveal its identity.");
        }
    }

    private static void FairOpponentPlays()
    {
        static string Observe(string id, bool secret)
        {
            var game = FairFixture(own: Enumerable.Repeat(id, 12).ToArray(),
                enemy: Enumerable.Repeat("CS2_182", 12).ToArray());
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            var trace = FairTrace(game, privileged: true);
            FairMove(game, trace, t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD && t.Source.Card.Id == id);
            FairMove(game, trace, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
            var (state, history) = SrbEncode(game, trace, 2);
            Require(history.Length == 2 && !history[0].IsOwn && history[0].SourceCardId == (secret ? "UNKNOWN_SECRET" : id),
                "Opponent action visibility is wrong.");
            Require(secret ? state.OppPlayed.Length == 0 : state.OppPlayed.SequenceEqual([new CountAtom(id, 1)]),
                "Opponent posterior must include only visible plays.");
            FairMove(game, trace, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
            var step = trace.Steps.Last();
            Require(step.OppHandIds.Contains(id) && step.OppDeckCounts.Single().Id == id &&
                step.EventCursor == history.Length && trace.Log(2).All()[step.EventCursor].IsOwn &&
                JsonSerializer.Serialize(step.State, AutoJson) == JsonSerializer.Serialize(state, AutoJson),
                "The recorded step must match its pre-action view and keep labels separate.");
            return JsonSerializer.Serialize(state, AutoJson) + JsonSerializer.Serialize(history, AutoJson);
        }
        Require(Observe("EX1_287", true) == Observe("EX1_289", true),
            "Two unrevealed Mage secrets produced different public states or histories.");
        Observe("CS2_182", false);

        var game = FairFixture();
        var p = game.CurrentPlayer;
        p.BaseMana = 10;
        var trace = FairTrace(game);
        var first = p.HandZone.First();
        FairMove(game, trace, t => t.Source == first);
        var before = SrbEncode(game, trace, 2).State;
        p.HandZone.Add(p.BoardZone.Remove((Minion)first));
        trace.BeforeDecision(game);
        var after = SrbEncode(game, trace, 2).State;
        Require(before.OppPlayed.SequenceEqual([new CountAtom("CS2_182", 1)]) &&
            before.OppPlayed.SequenceEqual(after.OppPlayed) && before.Dense128[95] == after.Dense128[95],
            "A private return changed public play evidence.");
        var fork = trace.ForkReplay();
        FairMove(game, trace, t => t.Source == first);
        Require(SrbEncode(game, trace, 2).State.OppPlayed.SequenceEqual([new CountAtom("CS2_182", 2)]) &&
            SrbEncode(game, fork, 2).State.OppPlayed.SequenceEqual(before.OppPlayed),
            "A replayed card must count only in the branch where it was played.");
    }

    private static void FairImportedHistory()
    {
        var game = FairFixture(CardClass.WARLOCK);
        var p = game.CurrentPlayer;
        p.BaseMana = 10;
        var reward = Add(p, "TLC_446t", Zone.HAND);
        var target = Add(p, "CS2_029", Zone.HAND);
        var trace = FairTrace(game);
        FairMove(game, trace, t => t.Source == reward);
        FairMove(game, trace, t => t is ActivateLocationTask && t.ActionTarget == target);
        var own = trace.Log(1);
        var other = trace.Log(2);
        var action = own.All().Last();
        var observed = other.All().Last();
        Require(action is { TargetSide: 5, TargetCardId: "CS2_029" } &&
            observed is { TargetSide: 5, TargetCardId: "" }, "Rift target visibility in direct logs.");
        var reply = AutoMatchTrace.ForTruncatedRollout(game, 37, 1, own, null, trace.Brain);
        Require(own.FromOtherSeat().Last().TargetCardId == "" && reply.Log(2).All().Last().TargetCardId == "" &&
            own.CloneForSampledReply(other).All().Last().TargetCardId == "",
            "A simulated opponent learned the private Rift target.");

        var imported = new AutoEventLog(2);
        var minion = observed with { TargetCardId = "CS2_182", TargetSide = 3 };
        var future = observed with { Turn = game.Turn + 1 };
        imported.SeedHistory(new[] { action, action with { IsOwn = false }, minion }
            .Concat(Enumerable.Repeat(future, 257)), game.Turn);
        var prefix = imported.All();
        Require(prefix.Length == 3 && imported.TurnStep == 3 && prefix[0].TargetCardId == "CS2_029" &&
            prefix[1].TargetCardId == "" && prefix[1].SourceCardId == "TLC_446t1" &&
            prefix[2].TargetCardId == "CS2_182", "Future history displaced the prefix or target masking crossed seats.");

        var visible = action with { EventType = 1, IsOwn = true };
        var log = new AutoEventLog(1);
        log.SeedHistory(Enumerable.Repeat(visible, 256).Concat([
            action with { EventType = 5 }, action with { EventType = 8 }, action with { EventType = 10 }, future
        ]), game.Turn);
        var reversed = AutoMatchTrace.ForTruncatedRollout(game, 37, 1, log, null, trace.Brain).Log(2);
        Require(log.OpponentPlays.Length == 0 && reversed.OpponentPlays.Length == 256,
            "The 256-event history window truncated full-game play counts.");
        var branch = new AutoEventLog(1).Clone();
        branch.AddStartOfGame(2, "REV_018", 0);
        branch.SeedHistory(new[] { "UNKNOWN", "INVALID", "EX1_287", "COIN_01", "GAME_005" }
            .Select(id => visible with { IsOwn = false, SourceCardId = id }), game.Turn);
        Require(branch.OpponentPlays.SequenceEqual(["GAME_005", "GAME_005"]),
            "Imported actions leaked unknown cards or discarded repeated plays.");
        branch.SeedHistory([visible], game.Turn);
        Require(branch.OpponentPlays.Length == 0, "Replacing history retained stale play counts.");
        foreach (var history in new[] { log, reversed, reversed.CloneForSampledReply(log) })
        {
            int code = history == log ? 17 : 1;
            var (counts, window) = history.PublicContext();
            Require(history.Count == 259 && history.Recent().Length == 256 && counts[code] == 256 &&
                window.Length == 256 && window.All(e => (e & 31) == code),
                "A private or future event displaced a public event when changing seats.");
        }
    }

    private static void FairKnownResources()
    {
        static void Verify(Game game, AutoMatchTrace trace, int seat, string[] expected, string position)
        {
            var p = Seat(game, seat);
            var known = AutoCounts(expected);
            var ledger = trace.Ledger(seat);
            Require(EncodeOwnDeck(ledger.Known(game, p)).SequenceEqual(known), $"OwnDeck {position} {seat}.");
            foreach (int seed in new[] { 37, 53 })
            {
                var view = SrbFair(game, seat, seed, ledger);
                Require(EncodeOwnDeck(view.Facts.OwnDeckKnowledge).SequenceEqual(known), $"Fair OwnDeck {position} {seat} {seed}.");
            }
        }

        string[] initial = ["CS2_182", "CS2_182", "CS2_182", "CS2_182", "CS2_029", "CS2_004", "CS2_231", "CS2_231"];
        var game = FairFixture(own: [.. initial, "TIME_875t", "TIME_020"], enemy: initial, mulligan: true);
        var trace = FairTrace(game, opening: true);
        for (int seat = 2; seat >= 1; seat--)
            FairMove(game, trace, t => t.Controller.PlayerId == seat && t is ChooseTask c && c.Choices.Count == 0);
        foreach (int seat in new[] { 1, 2 })
        {
            var rest = initial.ToList();
            if (seat == 2) rest.Add("TIME_875t");
            foreach (var card in Seat(game, seat).HandZone) rest.Remove(card.Card.Id);
            Verify(game, trace, seat, rest.ToArray(), "public opening move");
            Require(trace.Openings.Single(s => s.Seat == seat).State.OwnDeck.SequenceEqual(AutoCounts(rest)),
                "Start-of-game transfers must precede opening features.");
        }

        foreach (string[] opening in new string[][] {
            ["JAIL_384", "TIME_875t", "TIME_020", .. initial],
            ["CATA_EVENT_110", .. initial],
            [.. initial, "CATA_EVENT_110", "JAIL_384"]
        })
        {
            game = FairFixture(own: opening, enemy: ["JAIL_384", .. initial]);
            trace = FairTrace(game);
            foreach (int seat in new[] { 1, 2 })
                Verify(game, trace, seat, Seat(game, seat).DeckZone.Select(p => p.Card.Id).ToArray(), "opening copies");
        }

        game = FairFixture(CardClass.DRUID, initial);
        var player = game.Player1;
        player.BaseMana = 10;
        var source = Add(player, "TIME_701", Zone.HAND);
        trace = FairTrace(game);
        FairMove(game, trace, task => task.Source == source);
        int pick = player.Choice.Choices[0];
        var expected = initial.Skip(4).ToList();
        expected.Remove(game.IdEntityDic[pick].Card.Id);
        FairMove(game, trace, t => t is ChooseTask choice && choice.Choices.Contains(pick));
        Verify(game, trace, 1, expected.ToArray(), "rejected cards stay in deck");

        game = FairFixture(own: initial);
        player = game.Player1;
        trace = FairTrace(game);
        player.DeckZone.Remove(player.DeckZone[0]);
        trace.BeforeDecision(game);
        Verify(game, trace, 1, ["CS2_231"], "one unseen removal");
        Require(trace.Ledger(1).Sample(game, player, 37).Values.Sum() == 3,
            "A sampled search world must still allocate all remaining slots.");
    }

    private static void FairAzshara()
    {
        foreach (int option in new[] { 1, 2 })
        foreach (bool both in new[] { false, true })
        {
            string keep = option == 1 ? "TIME_211t2" : "TIME_211t1";
            string destroy = option == 1 ? "TIME_211t1" : "TIME_211t2";
            var deck = Enumerable.Repeat("CS2_182", 8).Append(keep).ToList();
            if (both) deck.Add(destroy);
            var game = FairFixture(CardClass.DRUID, deck.ToArray());
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            var source = Add(p, "TIME_211", Zone.HAND);
            var trace = FairTrace(game);
            bool Play(PlayerTask task) => task.Source == source && task.ChooseOne == option;
            var move = BotAction.From(Legal(game, 0).First(Play));
            var root = SrbFair(game, 1, 37, trace.Ledger(1));
            var branch = root.ApplyLegal(move);
            var consumed = SrbFair(game, 1, 53, trace.Ledger(1)).ApplyConsumable(move, true);
            FairMove(game, trace, Play);
            var expected = AutoCounts(Enumerable.Repeat("CS2_182", 4).Append(keep + "t"));
            Require(AutoCounts(p.DeckZone.Select(c => c.Card.Id)).SequenceEqual(expected), "Azshara fixture.");
            Require(SrbEncode(game, trace, 1).State.OwnDeck.SequenceEqual(expected), "Azshara live deck.");
            foreach (var view in new[] { branch, consumed })
                Require(EncodeOwnDeck(view.Facts.OwnDeckKnowledge).SequenceEqual(expected), "Azshara search deck.");
            Require(root.Facts.OwnDeckKnowledge.ContainsKey(keep), "Azshara mutated the search root.");
        }
    }

    private static void FairRewind()
    {
        foreach (var card in new[] { "TIME_001", "TIME_038" })
        foreach (bool both in new[] { false, true })
        {
            var game = FairFixture(CardClass.ROGUE, seed: 1);
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            if (both) QuestRules.AddPlayerEffect(p, p.Hero, "END_036e");
            var source = Add(p, card, Zone.HAND);
            var trace = FairTrace(game);
            FairMove(game, trace, task => task.Source == source);
            var offer = game.Rewind;
            Require(offer != null && offer.KeepBoth == both, "Missing rewind choice.");
            var state = FairBotState.CreateTemplate(game, 1, DeckStyle.Control, new FairOptions {
                TrackOwnDeck = true, Observations = trace.Ledger(1), RemoveOpponentSecrets = true,
                MaterializeOwnDeckTriggers = true, ShowOwnCarriedCards = true, ShowPublicCaptures = true
            }).Instantiate(113);
            var retry = BotAction.From(ChooseTask.Pick(p, offer.RewindEntityId));
            var keep = BotAction.From(ChooseTask.Pick(p, offer.KeepEntityId));
            Require(state.Actions.Length == 2 && state.Actions.Contains(retry) && state.Actions.Contains(keep),
                "Fair search lost a legal rewind action.");
            var rng = game.Random.CaptureState();
            var restored = state.Apply(retry).FingerprintGame;
            var sibling = state.ApplyConsumable(keep).FingerprintGame;
            var repeated = state.ForkForSearch(null).ApplyLegal(retry).FingerprintGame;
            Require(restored.ReplayedFromHistoryCount.HasValue == !both &&
                repeated.ReplayedFromHistoryCount == restored.ReplayedFromHistoryCount &&
                sibling.ReplayedFromHistoryCount == null && game.ReplayedFromHistoryCount == null,
                "The event cursor must move back only on the branch that restores the baseline.");
            Require(restored.Rewind == null && restored.RewindDisabled && restored.Player1.Choice == null &&
                restored.Player1.RemainingMana == p.RemainingMana && sibling.Player1.RemainingMana == p.RemainingMana,
                "A fair rewind must resolve once without replaying a private transaction or paying twice.");
            Require(restored.Random.CaptureState().Equals(repeated.Random.CaptureState()) &&
                game.Random.CaptureState().Equals(rng) && game.Rewind == offer && p.Choice != null,
                "A rewind branch changed the parent or a sibling RNG.");
            Require(restored.Player2.HandZone.All(c => c is Unknown) && restored.Player2.DeckZone.All(c => c is Unknown),
                "Rewind reused live hidden cards.");
            Require(!state.WithArtificialSeed(2).Apply(retry).FingerprintGame.Random.CaptureState().Equals(restored.Random.CaptureState()),
                "Rewind ignored the artificial random seed.");
            if (card == "TIME_001")
                Require(restored.Player2.Hero.Damage == (both ? 12 : 6) && sibling.Player2.Hero.Damage == 6,
                    "Rewind and KeepBoth must account for different spell effects.");
            else
                Require(restored.Player1.BoardZone.Count == (both ? 5 : 3) && sibling.Player1.BoardZone.Count == 3 &&
                    restored.IdEntityDic[source.Id].Card.Id == (both ? card : "TIME_038t1"),
                    "Rewind must advance Clocksworth only on an actual retry.");
        }
        foreach (int seat in new[] { 1, 2 })
        {
            DiscountedClocksworth(seat);
            DiscountedSands(seat, tax: false);
            DiscountedSands(seat, tax: true);
        }
    }

    private static void DiscountedClocksworth(int seat)
    {
        var deck = Enumerable.Repeat("CS2_029", 29).Append("JAIL_800").ToArray();
        var game = FairFixture(CardClass.SHAMAN, deck, seed: 1);
        var trace = FairTrace(game);
        for (int i = 0; i < 5 + seat; i++) FairMove(game, trace, t => t is EndTurnTask);
        var p = game.CurrentPlayer;
        var vanessa = Add(p, "JAIL_407", Zone.PLAY);
        var coin = Add(p, "GAME_005", Zone.HAND);
        game.SetRandomSeed(44);
        FairMove(game, trace, t => t.Source == coin);
        var source = p.HandZone.Last();
        Require(p.PlayerId == seat && source.Card.Id == "TIME_038" && source[GameTag.DISPLAYED_CREATOR] == vanessa.Id &&
            CostRules.PersistentCost((Playable)source) == 6 && source.Cost == 4, "Expected Vanessa and Mug discounts.");
        p.TemporaryMana = 0;
        p.BaseMana = 3;
        Require(!p.Options().Any(t => t.Source == source), "Three mana must not buy Clocksworth.");
        p.BaseMana = 4;
        game.SetRandomSeed(1);
        FairMove(game, trace, t => t.Source == source);
        var offer = game.Rewind;
        var root = GumbelTemplate(game, seat, trace).Instantiate(37);
        Check(root.Apply(BotAction.From(ChooseTask.Pick(p, offer.RewindEntityId))).FingerprintGame, 1);
        Check(root.Apply(BotAction.From(ChooseTask.Pick(p, offer.KeepEntityId))).FingerprintGame, 0);
        foreach (var copy in new[] { game.CloneExact(history: true), Game.LoadSnapshot(game.SaveSnapshot()) })
        {
            for (int used = 1; used <= 3; used++)
            {
                Require(copy.Process(ChooseTask.Pick(copy.CurrentPlayer, copy.Rewind.RewindEntityId)), "Retry rejected.");
                Check(copy, used);
            }
            Require(copy.Rewind == null, "Clocksworth must exhaust its three retries.");
        }
        Require(game.Rewind == offer && p.Choice != null, "Retry changed the original offer.");
        Check(game, 0);

        void Check(Game branch, int used)
        {
            var played = branch.IdEntityDic[source.Id];
            Require(played.Card.Id == (used == 0 ? "TIME_038" : "TIME_038t" + used) &&
                played[GameTag.TAG_LAST_KNOWN_COST_IN_HAND] == 4 && branch.CurrentPlayer.RemainingMana == 0 &&
                branch.CurrentPlayer.NumMinionsPlayedThisTurn == 1, $"Seat {seat} retry {used} must pay four mana once.");
        }
    }

    private static void DiscountedSands(int seat, bool tax)
    {
        var deck = Enumerable.Repeat("CS2_182", 28).Append("JAIL_509").Append("TIME_EVENT_999").ToArray();
        var game = FairFixture(CardClass.WARLOCK, deck, seed: 1);
        var trace = FairTrace(game);
        void End() => FairMove(game, trace, t => t is EndTurnTask);
        if (seat == 2) End();
        var p = game.CurrentPlayer;
        while (!p.HandZone.IsFull) Add(p, "CS2_231", Zone.HAND);
        var sands = p.DeckZone.Single(c => c.Card.Id == "TIME_EVENT_999");
        Generic.Draw(p, sands);
        Require(sands.Zone == p.SetasideZone, "Godfrey must retain the overdraw.");
        for (int i = 0; i < 2; i++) FairMove(game, trace, t => t is PlayCardTask && t.Source.Card.Id == "CS2_231");
        Require(sands.Zone == p.HandZone && sands.Cost == 0, "Godfrey must deliver discounted Sands.");
        End();
        if (tax)
        {
            game.CurrentPlayer.BaseMana = 2;
            var cultist = Add(game.CurrentPlayer, "CORE_SCH_713", Zone.HAND);
            FairMove(game, trace, t => t.Source == cultist);
        }
        End();
        p.BaseMana = 1;
        int cost = tax ? 1 : 0;
        Require(sands.Cost == cost, "Unexpected Sands cost before play.");
        FairMove(game, trace, t => t.Source == sands);
        FairMove(game, trace, t => t is ChooseTask);
        var retry = ChooseTask.Pick(p, game.Rewind.RewindEntityId);
        var root = GumbelTemplate(game, seat, trace).Instantiate(37);
        Check(root.Apply(BotAction.From(retry)).FingerprintGame);
        var copy = Game.LoadSnapshot(game.SaveSnapshot());
        Require(copy.Process(ChooseTask.Pick(copy.CurrentPlayer, copy.Rewind.RewindEntityId)), "Sands retry rejected.");
        Check(copy);

        void Check(Game branch)
        {
            var played = branch.IdEntityDic[sands.Id];
            Require(played.Card.Id == "TIME_EVENT_999t" && played[GameTag.TAG_LAST_KNOWN_COST_IN_HAND] == cost &&
                branch.CurrentPlayer.RemainingMana == 1 - cost && branch.GetPendingDecisions().Single().Options.Count == 3,
                $"Seat {seat} must discover again after paying {cost} once.");
        }
    }

    private static void FairBoardReturns()
    {
        bool transferred = false, retained = false;
        foreach (int seed in new[] { 11, 2, 17, 31 })
        {
            var game = FairFixture(CardClass.DRUID);
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            var old = Add(p.Opponent, "BE_349t", Zone.PLAY);
            Add(p, "CS2_231", Zone.PLAY);
            var source = Add(p, seed is 2 or 11 ? "EDR_232" : "MEND_046t", Zone.HAND);
            if (source.Card.Id == "MEND_046t") PayloadRules.StoreCard(source, 1, Cards.FromId("EDR_232"));
            var trace = FairTrace(game);
            var changed = Generic.ChangeEntityBlock(p.Opponent, old, Cards.FromId("EDR_844"), true);
            trace.BeforeDecision(game);
            game.SetRandomSeed(seed);
            bool Play(PlayerTask t) => t.Source == source;
            var move = BotAction.From(Legal(game, 0).First(Play));
            var root = SrbFair(game, 1, seed, trace.Ledger(1));
            var branch = root.ApplyLegal(move);
            var consumed = SrbFair(game, 1, seed, trace.Ledger(1)).ApplyConsumable(move, true);
            FairMove(game, trace, Play);
            transferred |= changed.Controller == p;
            retained |= changed.Controller == p.Opponent;
            foreach (int seat in new[] { 1, 2 })
            {
                var player = Seat(game, seat);
                var expected = AutoCounts(player.DeckZone.Select(c => c.Card.Id));
                Require(SrbEncode(game, trace, seat).State.OwnDeck.SequenceEqual(expected),
                    $"Typhoon after transform, live seat {seat}, seed {seed}.");
                var rebuilt = SrbFair(game, seat, seed, trace.Ledger(seat));
                Require(EncodeOwnDeck(rebuilt.Facts.OwnDeckKnowledge).SequenceEqual(expected),
                    $"Typhoon after transform, rebuilt seat {seat}, seed {seed}.");
            }
            foreach (var view in new[] { branch, consumed })
            {
                var expected = AutoCounts(view.FingerprintGame.Player1.DeckZone.Select(c => c.Card.Id));
                Require(EncodeOwnDeck(view.Facts.OwnDeckKnowledge).SequenceEqual(expected),
                    $"Typhoon after transform, search seed {seed}.");
            }
            Require(root.Facts.OwnDeckKnowledge.Count == 1, "Typhoon changed root.");
            var owner = changed.Controller;
            Require(changed.Card.Id == "EDR_844" && changed.Zone == owner.DeckZone, "Expected transformed board return.");
            Generic.Draw(owner, changed);
            trace.BeforeDecision(game);
            Require(!trace.Ledger(owner.PlayerId).Known(game, owner).ContainsKey("EDR_844"),
                "Drawing a transformed return must remove its visible definition.");
        }
        Require(transferred && retained, "Typhoon must test both owners.");
    }

    private static void FairEndTurnIds()
    {
        foreach (int owner in new[] { 1, 2 })
        {
            var game = FairFixture();
            var visible = Add(game.Player1, "CS2_231", Zone.PLAY);
            visible[GameTag.ATTACKABLE_BY_RUSH] = 1;
            game.RushMinions.Add(visible.Id);
            var trace = FairTrace(game);
            var player = Seat(game, owner);
            var echo = Add(game.Player2, "DAL_432", Zone.HAND);
            echo[GameTag.GHOSTLY] = 1;
            game.GhostlyCards.Add(echo.Id);
            var returned = Entity.FromCard(player, Cards.FromId("CS2_182"), zone: player.DeckZone);
            // 洗回牌库会重置突袭标记，原实体仍可在回合末清理队列里。
            game.RushMinions.Add(returned.Id);
            game.RushMinions.Add(returned.Id);
            trace.BeforeDecision(game);
            var view = SrbFair(game, 1, 37, trace.Ledger(1));
            var root = view.FingerprintGame;
            Require(root.RushMinions.SequenceEqual([visible.Id]), "Hidden Rush cleanup survived masking.");
            int slot = root.Player2.HandZone[echo.ZonePosition].Id;
            Require(slot != echo.Id, $"Echo fixture did not change hand slot {slot}.");
            Require(root.GhostlyCards.SequenceEqual([slot]), "Echo cleanup lost its hand slot.");
            var branch = view.ApplyLegal(BotAction.From(EndTurnTask.Any(game.Player1))).FingerprintGame;
            Require(branch.IdEntityDic[visible.Id][GameTag.ATTACKABLE_BY_RUSH] == 0 &&
                !branch.Player2.HandZone.Any(c => c.Id == slot), "Turn end missed public Rush or Echo expiry.");
            Require(root.IdEntityDic[visible.Id][GameTag.ATTACKABLE_BY_RUSH] == 1 &&
                game.RushMinions.Count == 3 && game.GhostlyCards.Single() == echo.Id,
                "Turn end mutated the fair root or the source game.");
        }
    }

    private static void FairDeckChanges()
    {
        foreach (string id in new[] { "CORE_EX1_002", "BE_566", "TLC_514", "JAIL_225", "CATA_136" })
            Check(id);
        Check("JAIL_225", survives: true);

        static void Check(string id, bool survives = false)
        {
            var game = FairFixture(CardClass.DRUID);
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            var target = Add(p.Opponent, survives ? "CS2_182" : "CS2_231", Zone.PLAY);
            var source = Add(p, id, Zone.HAND);
            var trace = FairTrace(game);
            var root = SrbFair(game, 1, 37, trace.Ledger(1));
            var consume = SrbFair(game, 1, 37, trace.Ledger(1));
            var kind = id == "CORE_EX1_002" ? PlayerTaskType.TRADE_CARD : PlayerTaskType.PLAY_CARD;
            bool Select(PlayerTask t) => t.Source == source && t.PlayerTaskType == kind &&
                (id != "JAIL_225" || t.ActionTarget == target);
            var move = BotAction.From(Legal(game, 0).First(Select));
            var branch = root.ApplyLegal(move);
            consume = consume.ApplyConsumable(move, true);
            FairMove(game, trace, Select);
            var expected = Enumerable.Repeat("CS2_182", kind == PlayerTaskType.TRADE_CARD ? 25 : 26).ToList();
            if (kind == PlayerTaskType.TRADE_CARD) expected.Add(id);
            if (id == "JAIL_225" && !survives) expected.Add("CS2_231");
            if (id is "BE_566" or "TLC_514")
            {
                int pick = p.Choice.Choices[0];
                foreach (int offer in p.Choice.Choices)
                    if ((offer == pick) == (id == "BE_566")) expected.Add(game.IdEntityDic[offer].Card.Id);
                var answer = BotAction.From(ChooseTask.Pick(p, pick));
                branch = branch.ApplyLegal(answer);
                consume = consume.ApplyConsumable(answer, true);
                FairMove(game, trace, t => t is ChooseTask choice && choice.Choices.Contains(pick));
            }
            var known = AutoCounts(expected);
            Require(SrbEncode(game, trace, 1).State.OwnDeck.SequenceEqual(known), $"{id}: real deck observation.");
            foreach (var view in new[] { branch, consume })
                Require(EncodeOwnDeck(view.Facts.OwnDeckKnowledge, true).SequenceEqual(known) &&
                    view.OwnDeckEncoding.SequenceEqual(known.SelectMany(c => new[] { Card.InternCardId(c.Id), c.Count })),
                    $"{id}: simulated deck or endpoint encoding.");
            Require(root.Facts.OwnDeckKnowledge.Single() is { Key: "CS2_182", Value: 26 },
                $"{id}: a branch changed the root ledger.");
        }
    }

    private static void FairGeneratedDeckEntries()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            Check(seat, "BE_153", "BE_153t", 1);
            Check(seat, "TIME_025", "TIME_025t", 2);
            Check(seat, "JAIL_892", null, 2);
            Check(seat, "JAIL_399", "JAIL_399t1", 2);
            Check(seat, "CATA_136", null, 0);
            Check(seat, "CAP_404", null, 0);
        }

        static void Check(int seat, string id, string generated, int count)
        {
            var game = FairFixture(id == "JAIL_892" ? CardClass.DEMONHUNTER : CardClass.DRUID);
            var trace = FairTrace(game);
            if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            int before = p.DeckZone.Count, other = p.Opponent.DeckZone.Count;
            var target = id == "JAIL_399" ? (Minion)Add(p, id, Zone.PLAY) : null;
            if (target != null) target.BaseHealth = 1;
            var source = Add(p, target != null ? "CS2_029" : id, Zone.HAND);
            trace.BeforeDecision(game);
            bool Play(PlayerTask t) => t is PlayCardTask && t.Source == source &&
                (id == "JAIL_892" ? t.ActionTarget == p.Opponent.Hero : t.ActionTarget == target);
            var action = BotAction.From(Legal(game, 0).First(Play));
            string label = $"{id} seat {seat}";
            if (id is "BE_153" or "JAIL_892" or "CATA_136" or "CAP_404") Search();
            var template = FairChoiceTemplate(game, seat, trace);
            var root = template.Instantiate(53);
            // 随机生成的牌名只跟同一模拟世界的展示包比较，不用实局随机结果。
            var logged = root.FingerprintGame.CloneExact(history: true);
            Apply(logged, action.Resolve(Legal(logged, 0)));
            var expected = Shown(logged, 0);
            int start = game.PowerHistory.Full.Count;
            FairMove(game, trace, Play);
            var live = Shown(game, start);
            Require(p.DeckZone.Count == before + (id == "CATA_136" ? 5 : count) &&
                p.Opponent.DeckZone.Count == other + (id == "CAP_404" ? 2 : 0), $"{label}: admission.");
            Require(SrbEncode(game, trace, seat).State.OwnDeck.SequenceEqual(live) &&
                EncodeOwnDeck(SrbFair(game, seat, 37, trace.Ledger(seat)).Facts.OwnDeckKnowledge).SequenceEqual(live),
                $"{label}: live or rebuilt deck.");
            foreach (var branch in new[] { root.ApplyLegal(action), template.Instantiate(53).ApplyConsumable(action, true) })
                Require(EncodeOwnDeck(branch.Facts.OwnDeckKnowledge, true).SequenceEqual(expected) &&
                    branch.OwnDeckEncoding.SequenceEqual(expected.SelectMany(c => new[] { Card.InternCardId(c.Id), c.Count })),
                    $"{label}: expected {expected.Sum(c => c.Count)} known after play, got {branch.Facts.OwnDeckKnowledge.Values.Sum()}.");
            Require(root.Facts.OwnDeckKnowledge.Count == 1 && root.Facts.OwnDeckKnowledge["CS2_182"] == before,
                $"{label}: changed root.");
            if (id == "BE_153")
            {
                FairMove(game, trace, t => t is EndTurnTask);
                Require(trace.Steps[^1].State.OwnDeck.SequenceEqual(live) && trace.EotSamples[^1].State.OwnDeck.SequenceEqual(live),
                    $"{label}: recorded decision or end of turn.");
            }

            CountAtom[] Shown(Game world, int cursor)
            {
                var shows = world.PowerHistory.Full.Skip(cursor).OfType<SabberStoneCore.Kettle.PowerHistoryShowEntity>()
                    .Where(e => e.Entity.Tags[GameTag.ZONE] == (int)Zone.DECK).ToArray();
                if (id == "CAP_404")
                    Require(shows.Length == 2 && shows.All(e => e.Entity.Tags[GameTag.CONTROLLER] == 3 - seat &&
                        DiscoverRealRules.VisibleCardId(e.Entity) == "CAP_400t2t"), $"{label}: missing opponent SHOW.");
                var cards = shows.Where(e => e.Entity.Tags[GameTag.CONTROLLER] == seat)
                    .Select(e => DiscoverRealRules.VisibleCardId(e.Entity)).ToArray();
                var pool = id == "JAIL_892" ? OfflineCardPools.Candidates(world, CardClass.DEMONHUNTER,
                    new OfflinePoolFilter(classMode: PoolClassMode.Exact, exactClass: CardClass.DEMONHUNTER, type: CardType.SPELL),
                    source.Card.AssetId) : null;
                Require(cards.Length == count && cards.All(c => pool != null ? pool.Any(x => x.Id == c) : c == generated),
                    $"{id} seat {seat} at {cursor}: expected {count} deck SHOW, got {string.Join(",", cards)}.");
                return AutoCounts(Enumerable.Repeat("CS2_182", before).Concat(cards));
            }

            void Search()
            {
                var steps = new List<AutoState>();
                var leaves = new List<AutoState>();
                var evaluator = new BeamVerifyEvaluator {
                    Prior = (state, _, a) => {
                        if (a.ActionType != AutoEnd) return 0;
                        steps.Add(state);
                        return 20;
                    },
                    Value = (state, _) => { leaves.Add(state); return 0; }
                };
                var options = AutoSearch(new() { ["search_mode"] = "gumbel", ["rollout_k"] = "16",
                    ["q_agg"] = "world2max", ["rollout_temp"] = "0" });
                var policy = new AutoStoneSeatPolicy(evaluator, 37, seat, null, 0, 0, options, trace, 0, 1);
                GumbelSearchSnapshot search = null;
                policy.ObserveGumbel = run => search = run;
                var tasks = Legal(game, trace.Steps.Count).ToArray();
                int play = Array.FindIndex(tasks, action.Matches);
                Require(play >= 0, $"{label}: missing root action.");
                var result = policy.ChooseGumbelSearch(game, tasks, 0, new float[tasks.Length], false, true, requiredRoot: play);
                Require(result.Visits[play] == 16 && search.AllRollouts.Count == 16 && trace.GumbelFailures(seat, 0) == null &&
                    steps.Count == 16 && leaves.Count == 2, $"{label}: incomplete K16 search ({steps.Count}/{leaves.Count}).");
                var worlds = new[] { search.Root, search.SecondRoot }.Select(root => {
                    Require(root.Facts.OwnDeckKnowledge.Count == 1 && root.Facts.OwnDeckKnowledge["CS2_182"] == before,
                        $"{label}: changed search root.");
                    var copy = root.FingerprintGame.CloneExact(history: true);
                    Apply(copy, action.Resolve(Legal(copy, 0)));
                    return Shown(copy, 0);
                }).ToArray();
                if (id == "JAIL_892")
                    Require(!worlds[0].SequenceEqual(worlds[1]), $"{label}: indistinguishable SHOW control.");
                // 固定首动后两世界交替，每个世界只有一个去重后的回合末输入。
                int misses = steps.Where((s, i) => !s.OwnDeck.SequenceEqual(worlds[i % 2])).Count();
                int endMisses = Math.Min(LeafMisses(0), LeafMisses(1));
                int LeafMisses(int first) => leaves.Where((s, i) => !s.OwnDeck.SequenceEqual(worlds[first ^ i])).Count();
                Console.WriteLine($"Gumbel {label}: known {before} -> {steps[0].OwnDeck.Sum(c => c.Count)} / {before + count}, " +
                    $"mismatch policy {misses}/16 EOT {endMisses}/2");
                Require(misses == 0 && endMisses == 0 && search.AllRollouts.All(r =>
                    r.Lane.Path.Count == 2 && r.Lane.BeforeEnd.Facts.Own.DeckCount == before + (id == "CATA_136" ? 5 : count) &&
                    r.Lane.BeforeEnd.Facts.Opponent.DeckCount == other + (id == "CAP_404" ? 2 : 0) &&
                    EncodeOwnDeck(r.Lane.BeforeEnd.Facts.OwnDeckKnowledge, true).SequenceEqual(worlds[r.Lane.WorldIndex]) &&
                    EncodeOwnDeck(r.Lane.State.Facts.OwnDeckKnowledge, true).SequenceEqual(worlds[r.Lane.WorldIndex])),
                    $"{label}: wrong deck in search.");
                if (id == "CATA_136")
                    Require(JsonSerializer.Serialize(steps[0], AutoJson) == JsonSerializer.Serialize(steps[1], AutoJson) &&
                        JsonSerializer.Serialize(leaves[0], AutoJson) == JsonSerializer.Serialize(leaves[1], AutoJson),
                        $"{label}: hidden random cards changed search inputs.");
            }
        }
    }

    private static void FairCopySpells()
    {
        Check("BE_143", 12, 5, 6, 6);
        Check("JAIL_882", 12, 5, 6, 11);
        Check("BE_143", 12, 5, 0, 0);
        Check("BE_143", 12, 5, 6, 18, doubled: true);
        // 留四个空位，不能从真实顺序推断先复制了哪一种法术。
        Check("JAIL_882", 88, 5, 6, 4);
        Check("JAIL_882", 88, 11, 0, 4);

        static void Check(string id, int minions, int fire, int holy, int added, bool doubled = false)
        {
            var deck = Enumerable.Repeat("CS2_182", minions).Concat(Enumerable.Repeat("CS2_029", fire))
                .Concat(Enumerable.Repeat("CS2_004", holy)).ToArray();
            var game = FairFixture(CardClass.DRUID, deck);
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            if (doubled) Add(p, "LOE_077", Zone.PLAY);
            var source = Add(p, id, Zone.HAND);
            var trace = FairTrace(game);
            var root = SrbFair(game, 1, 37, trace.Ledger(1));
            var consume = SrbFair(game, 1, 37, trace.Ledger(1));
            var move = BotAction.From(Legal(game, 0).First(t => t.Source == source));
            var branch = root.ApplyLegal(move);
            consume = consume.ApplyConsumable(move, true);
            int before = p.DeckZone.Count;
            FairMove(game, trace, t => t.Source == source);
            Require(p.DeckZone.Count == before + added, $"{id}: copy count.");
            var initial = deck.Skip(4).ToArray();
            var copies = initial.Where(card => card == "CS2_004" || card == "CS2_029" && id == "JAIL_882").ToArray();
            var expected = AutoCounts(initial.Concat(added == copies.Length || copies.Distinct().Count() == 1
                ? Enumerable.Repeat(copies, 3).SelectMany(group => group).Take(added) : []));
            Require(SrbEncode(game, trace, 1).State.OwnDeck.SequenceEqual(expected), $"{id}: live spell ledger.");
            Require(EncodeOwnDeck(root.Facts.OwnDeckKnowledge, true).SequenceEqual(AutoCounts(initial)), $"{id}: root changed.");
            foreach (var view in new[] { branch, consume, SrbFair(game, 1, 53, trace.Ledger(1)) })
                Require(EncodeOwnDeck(view.Facts.OwnDeckKnowledge, true).SequenceEqual(expected), $"{id}: fair spell ledger.");
        }
    }

    private static void FairNabSource()
    {
        foreach (int earlier in new[] { 4, 3 })
        {
            var game = FairFixture(own: Enumerable.Repeat("CS2_182", 99).ToArray());
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            var source = Add(p, "JAIL_225", Zone.HAND);
            var target = Add(p.Opponent, "CS2_231", Zone.PLAY);
            // 受伤触发先洗入匿名牌，击杀复制可能已无空位。
            new SabberStoneCore.Triggers.Trigger(TriggerType.TAKE_DAMAGE) {
                TriggerSource = TriggerSource.OP_MINIONS, FastExecution = true,
                SingleTask = new SabberStoneCore.Tasks.SimpleTasks.CustomTask((g, c, s, t, stack) => {
                    for (int i = 0; i < earlier; i++)
                        SabberStoneCore.Actions.Generic.ShuffleIntoDeck(c, s, Entity.FromCard(c, Cards.FromId("CS2_029")));
                })
            }.Activate(Add(p, "CS2_182", Zone.PLAY));
            var trace = FairTrace(game);
            bool Select(PlayerTask task) => task.Source == source && task.ActionTarget == target;
            var move = BotAction.From(Legal(game, 0).First(Select));
            var branch = SrbFair(game, 1, 37, trace.Ledger(1)).ApplyLegal(move);
            var consume = SrbFair(game, 1, 37, trace.Ledger(1)).ApplyConsumable(move, true);
            FairMove(game, trace, Select);
            var expected = AutoCounts(Enumerable.Repeat("CS2_182", 95).Concat(Enumerable.Repeat("CS2_231", 4 - earlier)));
            Require(p.DeckZone.IsFull && p.DeckZone.Count(c => c.Card.Id == "CS2_029") == earlier &&
                SrbEncode(game, trace, 1).State.OwnDeck.SequenceEqual(expected), $"JAIL_225: earlier shuffles {earlier}.");
            foreach (var view in new[] { branch, consume })
                Require(view.Facts.Own.DeckCount == 99 && EncodeOwnDeck(view.Facts.OwnDeckKnowledge, true).SequenceEqual(expected),
                    $"JAIL_225: misattributed an earlier shuffle ({earlier}).");
        }
    }

    private static void FairReplacements()
    {
        Check("TIME_707", countered: true);
        Check("TIME_707");
        Check("EDR_873");
        Check("EDR_873", watfinSeat: 1);
        Check("EDR_873", watfinSeat: 2);

        static void Check(string id, bool countered = false, int watfinSeat = 0)
        {
            var deck = Enumerable.Repeat("CS2_182", 12).Concat(Enumerable.Repeat("CS2_029", 5))
                .Concat(Enumerable.Repeat("CS2_004", 6)).ToArray();
            var game = FairFixture(CardClass.DRUID, deck);
            var trace = watfinSeat == 2 ? FairTrace(game) : null;
            if (watfinSeat == 2) FairMove(game, trace, t => t is EndTurnTask);
            var p = game.CurrentPlayer;
            p.BaseMana = 10;
            if (countered)
            {
                var secret = Entity.FromCard(p.Opponent, Cards.FromId("EX1_287"), zone: p.Opponent.SecretZone);
                secret.Card.Power.Trigger.Activate(secret);
            }
            IPlayable source = Add(p, watfinSeat == 0 ? id : "JAIL_EVENT_100", Zone.HAND);
            trace ??= FairTrace(game);
            if (watfinSeat != 0)
            {
                game.SetRandomSeed(73);
                FairMove(game, trace, t => t.Source == source);
                source = p.Choice.Choices.Select(i => game.IdEntityDic[i]).Single(x => x.Card.Id == WatfinAnswer);
                Require(AutoCardId(source) == id, "Expected Watfin to offer Envoy of the Glade.");
                FairMove(game, trace, t => t is ChooseTask pick && pick.Choices.Contains(source.Id));
            }
            int seat = p.PlayerId, count = p.DeckZone.Count;
            var root = SrbFair(game, seat, 37, trace.Ledger(seat));
            var consume = SrbFair(game, seat, 37, trace.Ledger(seat));
            var move = BotAction.From(Legal(game, 0).First(t => t.Source == source));
            FairMove(game, trace, t => t.Source == source);
            var expected = AutoCounts(deck.Skip(countered ? 4 : id == "TIME_707" ? deck.Length : 12));
            Require(count == (seat == 1 ? 19 : 18) && p.DeckZone.Count == count &&
                p.DeckZone.Count(c => c.Card.Id == "CS2_182") == (countered ? 8 : 0),
                $"{id}: replacement precondition.");
            Require(SrbEncode(game, trace, seat).State.OwnDeck.SequenceEqual(expected), $"{id}: live replacement.");
            var template = FairBotState.CreateTemplate(game, seat, DeckStyle.Control,
                new FairOptions { TrackOwnDeck = true, RemoveOpponentSecrets = true,
                    MaterializeOwnDeckTriggers = true, Observations = trace.Ledger(seat) });
            foreach (var view in new[] { template.Instantiate(37), template.Instantiate(53), SrbFair(game, seat, 53, trace.Ledger(seat)) })
            {
                Require(EncodeOwnDeck(view.Facts.OwnDeckKnowledge, true).SequenceEqual(expected), $"{id}: sampled replacement.");
                if (id == "EDR_873")
                    Require(Seat(view.FingerprintGame, seat).DeckZone.Count(c => c.Card.Class == CardClass.DRUID) ==
                        count - expected.Sum(c => c.Count),
                        "EDR_873: failed to materialize the sampled world.");
            }
            if (countered) return; // 公开视角的搜索移除了未知奥秘。
            foreach (var view in new[] { root.ApplyLegal(move), consume.ApplyConsumable(move, true) })
                Require(EncodeOwnDeck(view.Facts.OwnDeckKnowledge, true).SequenceEqual(expected), $"{id}: simulated replacement.");
            Require(root.Facts.OwnDeckKnowledge.Values.Sum() == count, $"{id}: changed root.");
            if (id == "TIME_707")
            {
                SabberStoneCore.Actions.Generic.Draw(p);
                trace.BeforeDecision(game);
                Require(p.DeckZone.Count == 18 && SrbEncode(game, trace, 1).State.OwnDeck.Length == 0,
                    "TIME_707: drawing a replacement restored old identities.");
            }
        }
    }

    private static void FairSearchHistory()
    {
        var game = FairFixture();
        var p = game.CurrentPlayer;
        p.BaseMana = 4;
        var spell = Add(p, "CS2_029", Zone.HAND);
        var trace = FairTrace(game);
        var log = trace.Log(1);
        for (int i = 0; i < 257; i++) log.AddStartOfGame(2, "JAIL_384", i);
        var targets = new HashSet<int>();
        var evaluator = new BeamVerifyEvaluator
        {
            Value = (state, events) =>
            {
                var cast = events[^2];
                Require(events.Length == 256 && cast is { SourceCardId: "CS2_029", TargetSide: 1 or 2 } &&
                    events[^1].EventType == AutoEnd + 1 && events[..^2].All(e => e.EventType == AutoStartOfGameEventType),
                    "Gumbel endpoint inherited an unrelated action.");
                var hero = state.Tokens[cast.TargetSide - 1];
                Require(hero.Attrs[0] == 2.4f, "Spell target and simulated hero health disagree.");
                targets.Add(cast.TargetSide);
                return 0;
            }
        };
        var options = AutoSearch(new Dictionary<string, string> { ["search_mode"] = "gumbel", ["rollout_k"] = "16" });
        var policy = new AutoStoneSeatPolicy(evaluator, 37, 1, null, 0, 0, options, trace, 0, 1);
        var choices = LegalTasks(game).Where(t => t.Source == spell && t.ActionTarget is Hero).ToArray();
        var result = policy.ChooseGumbelSearch(game, choices, 0, new float[choices.Length], false, false);
        Require(!policy.GumbelFallback && result.Visits.Sum() == 16 && targets.SetEquals([1, 2]) && log.Count == 257,
            "Both targets must be searched without mutating the root log.");
        var expired = policy.ChooseGumbelSearch(game, choices, 0, new float[choices.Length], false, false, deadline: 1);
        Require(expired.Chosen == -1 && expired.Visits.Sum() == 0 && policy.StoppedForTime && policy.GumbelFallback &&
            trace.GumbelFailures(1, 0) == null && log.Count == 257,
            "Expired Gumbel search should fall back to the root policy.");
        Require(policy.Choose(game, [choices[0]], false) == choices[0] && !policy.GumbelFallback && !policy.StoppedForTime,
            "A forced action inherited the previous search fallback.");

        var fork = trace.ForkReplay();
        var own = fork.ForkReplay();
        FairMove(game.CloneExact(), fork, t => t.Source?.Id == spell.Id && t.ActionTarget == t.Controller.Opponent.Hero);
        FairMove(game.CloneExact(), own, t => t.Source?.Id == spell.Id && t.ActionTarget == t.Controller.Hero);
        FairMove(game, trace, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
        Require(fork.Log(1).Since(257).Single().TargetSide == 2 && own.Log(1).Since(257).Single().TargetSide == 1 &&
            log.Since(257).Single().EventType == AutoEnd + 1, "Replay siblings overwrote each other's events.");
        foreach (var branch in new[] { trace, fork, own })
        {
            var events = branch.Log(1);
            var (counts, window) = events.PublicContext();
            int code = 16 + (branch == trace ? AutoEnd + 1 : AutoPlay + 1);
            Require(counts.Sum() == 1 && counts[code] == 1 && window.Length == 1 && (window[0] & 31) == code,
                "Forked public history crossed branches or included opening triggers.");
            Require(events.Count == 258 && events.Recent().Length == 256 && events.All().Take(257)
                .All(e => e.EventType == AutoStartOfGameEventType) && branch.Steps.Single().EventCursor == 257,
                "Branch lost its prefix or included a future action at the decision cursor.");
        }
    }
}

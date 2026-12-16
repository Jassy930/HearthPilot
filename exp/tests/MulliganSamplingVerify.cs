using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed class MulliganProbe : IAutoStoneEvaluator
    {
        public IReadOnlyList<string> Pool { get; private set; }
        public MetaSample[] Samples { get; private set; }

        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask)
        {
            Pool = deckCardIds;
            return MetaSearchEnsemble.ChooseMulliganWith(null, offered, hasCoin, deckCardIds, ownClass, oppClass,
                seed, drawsPerMask, null, batch =>
                {
                    Samples = batch;
                    return new float[batch.Length];
                });
        }

        public (float, float[]) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] actions) => throw new NotSupportedException();
        public (float, float[])[] EvaluateSteps(AutoState[] states, AutoEvent[][] histories, AutoAction[][] sets) => throw new NotSupportedException();
        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories) => throw new NotSupportedException();
    }

    public static int MulliganSamplingVerify()
    {
        const string quest = "TLC_602", sidequest = "END_017", twin = "CS2_182";
        const string unique = "CS2_231", filler = "CS2_168", coin = "GAME_005";
        const int draws = 64;

        static void Check(bool condition, string message)
        {
            if (!condition) throw new InvalidDataException(message);
        }

        static IEnumerable<string> Sorted(IEnumerable<string> ids) => ids.OrderBy(id => id, StringComparer.Ordinal);

        static void CheckDeck(MetaSample sample, string[] deck, int deckSize)
        {
            var remaining = sample.OwnDeck.SelectMany(c => Enumerable.Repeat(c.Id, c.Count)).ToArray();
            Check(remaining.Length == deckSize && sample.Dense64[21] == Math.Min(30, deckSize) / 10.0, "Wrong remaining deck size.");
            Check(Sorted(remaining.Concat(sample.Hand.Select(c => c.Id).Where(id => id != coin)))
                .SequenceEqual(Sorted(deck)), "Hand and deck must account for every original copy.");
        }

        static MetaSample[] Capture(MulliganCard[] offered, bool hasCoin, string[] deck, int masks, int[] expectedKeeps)
        {
            var scalar = new List<MetaSample>();
            MetaSample[] batch = null;
            static float Score(MetaSample sample) => sample.Hand.Count(c => c.Id == twin);
            static double Bonus(string id, bool hasCoin) => -10;

            var scalarKeeps = MetaSearchEnsemble.ChooseMulliganWith(sample =>
            {
                scalar.Add(sample);
                return Score(sample);
            }, offered, hasCoin, deck, CardClass.WARRIOR, CardClass.MAGE, 12345, draws, Bonus);
            var batchKeeps = MetaSearchEnsemble.ChooseMulliganWith(null, offered, hasCoin, deck,
                CardClass.WARRIOR, CardClass.MAGE, 12345, draws, Bonus, samples =>
                {
                    batch = samples;
                    return samples.Select(Score).ToArray();
                });

            Check(scalarKeeps.SequenceEqual(expectedKeeps) && batchKeeps.SequenceEqual(expectedKeeps), "Wrong scalar or batch keep IDs.");
            Check(batch != null && scalar.Count == masks * draws && batch.Length == scalar.Count, "Wrong number of samples.");
            for (int i = 0; i < scalar.Count; i++)
                Check(batch[i].Seat == scalar[i].Seat && batch[i].Hand.SequenceEqual(scalar[i].Hand) &&
                    batch[i].OwnDeck.SequenceEqual(scalar[i].OwnDeck) && batch[i].Dense64.SequenceEqual(scalar[i].Dense64),
                    "Scalar and batch samples differ.");
            return batch;
        }

        MulliganCard[] secondOffers = [new(40, twin, 4), new(11, quest, 1), new(31, unique, 1), new(12, sidequest, 1), new(99, coin, 0)];
        string[] secondDeck = [quest, sidequest, unique, twin, twin, filler, filler];
        var second = Capture(secondOffers, true, secondDeck, masks: 4, expectedKeeps: [11, 12]);
        foreach (var sample in second)
        {
            CheckDeck(sample, secondDeck, 3);
            Check(sample.Seat == 2 && sample.Hand.Length == 5 && sample.Hand.Count(c => c.Id == coin) == 1,
                "Second seat must keep exactly one Coin and take no turn-one draw.");
        }
        var replaceBoth = second.Take(draws).ToArray();
        Check(replaceBoth.All(s => s.Hand.All(c => c.Id != unique)), "A thrown entity was redrawn during replacements.");
        Check(replaceBoth.All(s => s.Hand.Count(c => c.Id == twin) <= 1), "Only the copy already in the deck is eligible for replacement.");
        Check(replaceBoth.Any(s => s.Hand.Any(c => c.Id == twin) && s.OwnDeck.Any(c => c.Id == twin && c.Count == 1)),
            "A separate copy of a thrown card must remain eligible for replacement.");

        MulliganCard[] firstOffers = [new(3, unique, 1), new(2, quest, 1), new(1, quest, 1)];
        string[] firstDeck = [quest, quest, unique, twin, filler, filler];
        var first = Capture(firstOffers, false, firstDeck, masks: 4, expectedKeeps: [1]);
        foreach (var sample in first)
        {
            CheckDeck(sample, firstDeck, 2);
            Check(sample.Seat == 1 && sample.Hand.Length == 4 && sample.Hand.All(c => c.Id != coin),
                "First seat must take a turn-one draw and receive no Coin.");
        }
        var firstReplaceBoth = first.Take(draws).ToArray();
        Check(firstReplaceBoth.All(s => s.Hand[0].Id == quest && s.Hand.Skip(1).Take(2).All(c => c.Id == twin || c.Id == filler)),
            "Only one copy of a quest is forced, and replacements must exclude thrown entities.");
        Check(firstReplaceBoth.Any(s => s.Hand[^1].Id == unique) && firstReplaceBoth.Any(s => s.Hand[^1].Id == quest) &&
            firstReplaceBoth.Any(s => s.Hand[^1].Id == twin || s.Hand[^1].Id == filler),
            "The first draw must be able to pick either a returned card or an untouched card.");

        var shortDeck = Capture([new(1, unique, 1), new(2, filler, 1)], false, [unique, filler, twin], masks: 4, expectedKeeps: []);
        Check(shortDeck.Take(draws).All(s => s.Hand.Select(c => c.Id).SequenceEqual(new[] { twin, filler, unique }) && s.OwnDeck.Length == 0),
            "With only one replacement available, the unfilled slot stays and the first draw picks the returned card.");

        var pending = Capture([new(1, unique, 1), new(2, filler, 1)], false,
            [unique, filler, twin, "TIME_020", "TIME_875t"], masks: 4, expectedKeeps: []);
        for (int i = 0; i < pending.Length; i++)
            Check(pending[i].Hand.SequenceEqual(shortDeck[i].Hand) && pending[i].OwnDeck.Length == 0 &&
                pending[i].Dense64[21] == 0, "Self-removing opening cards cannot be replacements or the first draw.");

        var blocked = Capture(secondOffers, true,
            [quest, sidequest, unique, twin, "TIME_020", "TIME_875t"], masks: 4, expectedKeeps: [11, 12]);
        foreach (var sample in blocked)
        {
            CheckDeck(sample, [quest, sidequest, unique, twin], 0);
            Check(sample.Hand.Count(c => c.Id == coin) == 1, "No replacement available must preserve the Coin.");
        }

        const string storm = "TLC_EVENT_400";
        var side = Capture([new(30, unique, 1), new(20, storm, 1), new(10, twin, 4)], false,
            [unique, storm, twin, filler, filler], masks: 4, expectedKeeps: [20]);
        Check(side.All(s => s.Hand[1].Id == storm), "A forced Sidequest cannot displace another slot.");

        // 只剩一张可换牌时，每个保留集合的换入和先手首抽都唯一，可直接与实局逐槽核对。
        foreach (int seat in new[] { 1, 2 })
        {
            string[] deck = seat == 1 ? [unique, twin, filler, "CS2_029"] : [unique, twin, filler, "CS2_029", "CS2_179"];
            var game = FairFixture(own: seat == 1 ? deck : null, enemy: seat == 2 ? deck : null, mulligan: true);
            var offered = Seat(game, seat).HandZone.Select(c => new MulliganCard(c.Id, c.Card.Id, c.Card.Cost)).ToArray();
            var byId = offered.Where(c => c.CardId != coin).OrderBy(c => c.EntityId).ToArray();
            int masks = 1 << byId.Length;
            var samples = Capture(offered, seat == 2, deck, masks, expectedKeeps: []);
            for (int mask = 0; mask < masks; mask++)
            {
                var branch = game.CloneExact(history: true);
                var player = Seat(branch, seat);
                var keep = byId.Where((_, i) => (mask & (1 << i)) != 0).Select(c => c.EntityId).ToList();
                foreach (var p in new[] { branch.Player2, branch.Player1 })
                    Check(branch.Process(ChooseTask.Mulligan(p, p == player ? keep : p.Choice.Choices.ToList())), "Opening rejected.");
                branch.MainBegin();
                var actual = player.HandZone.Select(c => c.Card.Id).ToArray();
                foreach (var sample in samples.Skip(mask * draws).Take(draws))
                    Check(sample.Hand.Select(c => c.Id).SequenceEqual(actual), $"Wrong hand slots for seat {seat}, mask {mask}.");
                var tokens = AutoTurn0State(samples[mask * draws], player.BaseClass, player.Opponent.BaseClass).Tokens.Where(t => t.Zone == 3);
                Check(tokens.Select(t => t.CardId).SequenceEqual(actual) && !tokens.Where((t, i) => t.Slot != i || t.Attrs[9] != i / 10f).Any(),
                    "Opening tokens or slot features differ from the game.");
            }
        }

        // 两份公开牌码沿实局发牌。每种先后手都保留未见备牌和已见一张的反例。
        const string paladinCode = "AAECAZ8FCJyfBO6oB++oB/CoB+XBB+jBB6vGB53dBwvJoAS6lgfLqQfErge+sgfiwQfqwQeDwgfc1QeZ3QfX4gcAAQGa3Qed3QcAAA==";
        const string otherCode = "AAECAea5AwaongbDgweD2gfX6Qen9wfziQgM4fgF0J4G3v8G/oMHqocHtpcHm7AHlb8Ht+EHqvoHvoEI+4kIAAA=";
        const string extra = "JAIL_328";
        var meta = ExperimentMeta.Load("black-empire");
        var paladin = ImportedDeck.Parse("40753372", paladinCode, meta);
        var other = ImportedDeck.Parse("43017131", otherCode, meta);
        var main = paladin.Main.Select(c => c.Id).ToArray();
        var expanded = main.Concat(Enumerable.Repeat(extra, 10)).ToArray();
        var ordinary = other.Main.Select(c => c.Id).ToArray();
        static void CheckLedger(Game game, AutoMatchTrace trace, int seat, string[] pool, string selection = null)
        {
            var player = Seat(game, seat);
            var rest = pool.ToList();
            var hand = player.HandZone.Select(c => c.Card.Id).Where(id => id != coin).ToList();
            // MainBegin 会拆开起手牌。两片都在手时才按一张母牌扣库。
            foreach (var card in player.HandZone)
                if (card.Card.Shatter is { } family && card.Card.Id == family.FirstHalfId)
                {
                    Check(hand.Remove(family.FirstHalfId) && hand.Remove(family.SecondHalfId),
                        $"Opening seat {seat} missing a half of {family.ParentId}.");
                    hand.Add(family.ParentId);
                }
            foreach (string id in hand)
                Check(rest.Remove(id), $"Unexpected opening card {id} on seat {seat}.");
            Check(rest.Count == player.DeckZone.Count, $"Opening deck size mismatch on seat {seat}.");
            var expected = AutoCounts(rest);
            var ledger = trace.Ledger(seat);
            var known = ledger.Known(game, player);
            Check(EncodeOwnDeck(known).SequenceEqual(expected),
                $"Opening ledger seat {seat}: known {known.Values.Sum()}, expected {rest.Count}.");
            Check(trace.Openings.Single(s => s.Seat == seat).State.OwnDeck.SequenceEqual(expected) &&
                SrbEncode(game, trace, seat).State.OwnDeck.SequenceEqual(expected), "Opening and decision disagree.");
            var originals = new Dictionary<string, int>();
            var sample = ledger.Sample(game, player, 37, originals: originals);
            var world = SrbFair(game, seat, 37, ledger);
            Check(EncodeOwnDeck(sample).SequenceEqual(expected) && (selection == null || !originals.ContainsKey(selection)) &&
                EncodeOwnDeck(world.Facts.OwnDeckKnowledge).SequenceEqual(expected),
                "Search lost a known copy or counted it as a main-deck card.");
            Check(!DeckbuildingRules.Remaining(Seat(world.FingerprintGame, 3 - seat), DeckbuildingRules.Beatrix).Any(),
                "The search world retained the opponent's private sideboard.");
        }

        foreach (int seat in new[] { 1, 2 })
        {
            var needed = new HashSet<int> { 0, 1 };
            for (int seed = 1; seed <= 32 && needed.Count != 0; seed++)
            {
                var game = CreateGame(paladin, other, seat, seed, meta);
                var owner = Seat(game, seat);
                if (!needed.Remove(owner.HandZone.Count(c => c.Card.Id == extra))) continue;
                var trace = FairTrace(game, opening: true);
                for (int step = 0; step < 2; step++)
                {
                    var legal = Legal(game, step);
                    var player = legal[0].Controller;
                    bool ours = player == owner;
                    var expected = ours ? expanded : ordinary;
                    var probe = new MulliganProbe();
                    var policy = new AutoStoneSeatPolicy(probe, seed, player.PlayerId, ours ? paladin : other,
                        0, 0, default, null, 0, draws);
                    var task = (ChooseTask)policy.Choose(game, legal, recordPolicy: true);
                    var request = new AdvisorRequest
                    {
                        Type = "mulligan", HasCoin = player != game.FirstPlayer, DeckCode = ours ? paladinCode : otherCode,
                        OpponentClass = player.Opponent.BaseClass.ToString(),
                        Offered = player.HandZone.Where(c => c.Card.Id != coin).Select(c => new LiveMulliganCardDto
                            { EntityId = c.Id, CardId = c.Card.Id, Cost = c.Card.Cost }).ToArray()
                    };
                    var advisor = new MulliganProbe();
                    var submitted = ours ? paladin : other;
                    AutoAdvisorMulligan(request, submitted, advisor, 4);
                    Check(probe.Pool.SequenceEqual(expected) && advisor.Pool.SequenceEqual(expected),
                        $"Seat {player.PlayerId}, seed {seed}: worker {probe.Pool.Count}, advisor {advisor.Pool.Count}, expected {expected.Length}.");
                    foreach (var sample in advisor.Samples) CheckDeck(sample, expected, expected.Length - 4);
                    request.DeckCode = null;
                    request.DeckName = submitted.Label;
                    AutoAdvisorMulligan(request, submitted, advisor, 4);
                    Check(advisor.Pool.SequenceEqual(expected), "Named deck differs from submitted code.");
                    request.DeckName = "unknown";
                    AutoAdvisorMulligan(request, submitted, advisor, 4);
                    Check(advisor.Pool.SequenceEqual(ours ? main : ordinary), "Fallback deck disclosed an unconfirmed selection.");
                    int dealt = player == game.FirstPlayer ? 3 : 4;
                    foreach (var sample in probe.Samples) CheckDeck(sample, expected, expected.Length - 4);
                    if (ours)
                    {
                        // 自定义牌表可以把默认标签映射到骑士，省略牌名仍只能使用主牌。
                        var preset = paladin with { Label = "防战" };
                        foreach (var (json, pool) in new[] { ("""{"type":"mulligan"}""", main),
                            ("""{"type":"mulligan","deckName":"防战"}""", expanded) })
                        {
                            var req = System.Text.Json.JsonSerializer.Deserialize<AdvisorRequest>(json, AdvisorJsonOpts);
                            req.HasCoin = request.HasCoin;
                            req.Offered = request.Offered;
                            req.OpponentClass = request.OpponentClass;
                            AutoAdvisorMulligan(req, preset, advisor, 4);
                            Check(req.DeckName == preset.Label && advisor.Pool.SequenceEqual(pool),
                                $"Default label: {json}, got {advisor.Pool.Count}, expected {pool.Length}.");
                        }
                        // 同分时第一个掩码全换。换回同名副本合法，已退回的实体也必须计入余牌。
                        var replaced = probe.Samples.Take(draws).ToArray();
                        Check(task.Choices.Count == 0 && replaced.Any(s => s.Hand.Take(dealt).Any(c => c.Id == extra))
                            && replaced.Any(s => s.OwnDeck.Any(c => c.Id == extra && c.Count == 10)),
                            $"Beatrix replacement or return missing for seat {seat}, seed {seed}.");
                    }
                    ComboApply(game, trace, legal, task);
                    trace.BeforeDecision(game);
                }
                Check(owner.DeckZone.Count == 36 && owner.Opponent.DeckZone.Count == 26, "Physical opening sizes changed.");
                if (seat == 2 && seed == 1)
                    Check(owner.HandZone.Any(c => c.Card.Id == "CATA_479t") && owner.HandZone.Any(c => c.Card.Id == "CATA_479t2"),
                        "Expected both halves of Flight Maneuvers after the second-seat mulligan.");
                CheckLedger(game, trace, seat, expanded, extra);
                CheckLedger(game, trace, 3 - seat, ordinary);
            }
            Check(needed.Count == 0, $"Missing Beatrix opening coverage for seat {seat}.");

            // 只改变对手的私有备牌，双方都全留。另一座的决策帧和事件必须相同。
            string EnemyView(string choice)
            {
                var deck = paladin with { Sideboards = new Dictionary<string, string[]> { ["JAIL_397"] = [choice] } };
                var game = CreateGame(deck, other, seat, 1, meta);
                var trace = FairTrace(game, opening: true);
                for (int i = 0; i < 2; i++)
                    FairMove(game, trace, t => t is ChooseTask c && c.Choices.Count == t.Controller.Choice.Choices.Count);
                CheckLedger(game, trace, seat, [.. main, .. Enumerable.Repeat(choice, 10)], choice);
                CheckLedger(game, trace, 3 - seat, ordinary);
                var (state, history) = SrbEncode(game, trace, 3 - seat);
                return System.Text.Json.JsonSerializer.Serialize(new { state, history }, AutoJson);
            }
            Check(EnemyView(extra) == EnemyView("BE_152"), "The opponent observed a private Beatrix choice.");
        }
        Check(main.Length == 30 && paladin.Main.Select(c => c.Id).SequenceEqual(main)
            && paladin.Sideboards["JAIL_397"] is [extra], "Mulligan changed the submitted list.");

        // 人工叠加开局效果，单独检查发牌前、匿名复制和发牌后的传说复制。
        var staged = new Game(new GameConfig
        {
            StartPlayer = 1, RandomSeed = 19, History = true, Logging = false, SkipMulligan = true,
            FormatType = FormatType.FT_WILD, Player1HeroClass = CardClass.PALADIN, Player2HeroClass = CardClass.PRIEST,
            Player1Deck = new[] { "JAIL_397", "JAIL_384" }.Concat(Enumerable.Repeat(twin, 28)).Select(Cards.FromId).ToList(),
            Player2Deck = Enumerable.Repeat(twin, 19).Prepend("JAIL_430").Select(Cards.FromId).ToList(),
            Player1Sideboards = new Dictionary<string, string[]> { ["JAIL_397"] = ["EX1_012"] }
        });
        Dictionary<string, int> Known(int seat) =>
            OwnDeckLedger.Observe(staged, Seat(staged, seat), null).Known(staged, Seat(staged, seat));
        Check(Known(1).Values.Sum() == 30, "An unactivated selection was counted.");
        staged.StartGame(stopBeforeShuffling: true);
        Check(Known(1).GetValueOrDefault("EX1_012") == 10 && Known(1).Values.Sum() == 40 &&
            Known(2).Values.Sum() == 20 && staged.Player2.DeckZone.Count == 40, "Opening batches crossed seats.");
        staged.NextStep = Step.BEGIN_FIRST;
        Check(Known(1).GetValueOrDefault("EX1_012") + staged.Player1.HandZone.Count(c => c.Card.Id == "EX1_012") == 20,
            "Hogger must copy each legendary Beatrix addition once.");

        Console.WriteLine("Mulligan sampling regression passed.");
        return 0;
    }
}

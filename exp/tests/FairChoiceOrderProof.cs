using System.Text.Json;
using SabberStoneCore.Actions;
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
            "ICC_415", "UNG_029", "BOT_435", "CFM_605", "TRL_339", "TSC_030" })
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

        static (string[] Raw, string[] Pairs, Dictionary<string, string> Rows) Run(int seat, string scenario,
            bool reverse, bool changeGifts = false)
        {
            string source = scenario.Split('-')[0];
            bool gift = scenario is "EDR_856" or "EDR_528-combo";
            bool enemy = scenario is "TIME_432" or "CAP_403" or "TLC_521" or "EDR_528" or "EDR_528-combo" or "BOT_435" or "CFM_605";
            bool hand = source is "JAIL_303" or "JAIL_851";
            bool duplicate = hand || source == "TLC_521";
            string[] pool = source switch {
                "UNG_029" => ["CS2_024", "CS2_029"],
                "TLC_515" or "TIME_701" or "CATA_591" => ["CS2_182", "CS2_231", "CS2_200"],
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
            var spell = Add(owner, source, Zone.HAND);
            // 两张普通随从，种子 29/54 分别给复制、吸血和吸血、复制。交换库序后配对相同。
            game.SetRandomSeed(gift && reverse && !changeGifts ? 54 : 29);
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
}

using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyRetainedDeck()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string id in new[] { "JAIL_509", "JAIL_719" })
        {
            bool backlog = id == "JAIL_509";
            string host = backlog ? "JAIL_509e" : "JAIL_719e2";
            var deck = Enumerable.Repeat("CS2_182", 20).ToArray();
            deck[0] = deck[12] = "CS2_029";
            deck[1] = "CS2_231";
            deck[2] = id;
            var start = FairFixture(own: deck, mulligan: true);
            var prefix = FairTrace(start, opening: true);
            int swapped = Seat(start, seat).HandZone.Single(c => c.Card.Id == "CS2_029").Id;
            for (int s = 2; s >= 1; s--)
                FairMove(start, prefix, t => t.Controller.PlayerId == s && t is ChooseTask c &&
                    c.Choices.Count == c.Controller.Choice.Choices.Count - (s == seat ? 1 : 0) && !c.Choices.Contains(swapped));
            if (seat == 2) FairMove(start, prefix, t => t is EndTurnTask);
            start.CurrentPlayer.BaseMana = 10;
            start.SetRandomSeed(37);
            var cards = start.CurrentPlayer.DeckZone.ToArray();
            int slot = cards.Length - 1 - (backlog ? 0 : start.Random.Clone().Next(cards.Length));
            int from = Array.FindIndex(cards, c => c.Id == swapped);
            Require(from >= 0, "Expected the returned spell to remain in the deck.");
            (cards[slot], cards[from]) = (cards[from], cards[slot]);
            int twin = Array.FindIndex(cards, c => c.Card.Id == "CS2_029" && c.Id != swapped);
            Require(twin >= 0, "Expected two identical spells after mulligan.");
            if (!backlog)
            {
                // 第一张领回的虚空牌与常规抽牌相同，均被观察后不能再采到第三张。
                int first = cards.Length - (slot == cards.Length - 1 ? 2 : 1);
                (cards[first], cards[twin]) = (cards[twin], cards[first]);
                twin = first;
            }
            Require(Run(false).SequenceEqual(Run(true)), $"{id}/{seat}: hidden mulligan identity changed a search input.");

            List<string> Run(bool reverse)
            {
                var game = Game.LoadSnapshot(start.SaveSnapshot());
                var trace = prefix.ForkReplay();
                var owner = game.CurrentPlayer;
                // 仅交换两张同名牌，公开的暂存牌面和虚空外的幸存牌均不变。
                for (int i = 0; i < cards.Length; i++) owner.DeckZone.SetEntity(i, game.IdEntityDic[cards[i].Id]);
                if (reverse)
                {
                    owner.DeckZone.SetEntity(slot, game.IdEntityDic[cards[twin].Id]);
                    owner.DeckZone.SetEntity(twin, game.IdEntityDic[swapped]);
                }
                int expected = reverse ? cards[twin].Id : swapped;
                if (backlog)
                {
                    while (!owner.HandZone.IsFull) Add(owner, "CS2_182", Zone.HAND);
                    Generic.Draw(owner);
                    trace.BeforeDecision(game);
                    Require(Entries(owner).Single().Id == expected &&
                        game.PowerHistory.Full.OfType<PowerHistoryRetainedOverdraw>().Single().Entity.Name == "CS2_029",
                        "Retained overdraw did not show the expected spell.");
                }
                else
                {
                    FairMove(game, trace, t => t is PlayCardTask && t.Source.Card.Id == id);
                    Require(owner.DeckZone.Single().Id == expected && Entries(owner).Length == cards.Length - 1,
                        "Wrong void survivor.");
                }
                var rows = new List<string>();
                foreach (int s in new[] { 1, 2 })
                {
                    rows.Add(JsonSerializer.Serialize(SrbEncode(game, trace, s).State, AutoJson));
                    rows.Add(JsonSerializer.Serialize(trace.Log(s).All(), AutoJson));
                }
                var retained = new List<string>();
                trace.Ledger(seat).Sample(game, owner, 37, retained);
                int slots = Entries(owner).Length;
                Require(retained.Count == slots, $"{id}/{seat}: {retained.Count} samples for {slots} retained slots.");
                if (backlog)
                {
                    var known = trace.Ledger(seat).Known(game, owner);
                    Require(known.Values.Sum() == owner.DeckZone.Count && known.GetValueOrDefault("CS2_029") == 1,
                        $"{id}/{seat}: public overdraw should remove exactly one known spell.");
                }
                var template = GumbelTemplate(game, seat, trace);
                var loaded = GumbelTemplate(Game.LoadSnapshot(game.SaveSnapshot()), seat, trace);
                var cloned = GumbelTemplate(game.CloneExact(history: true), seat, trace);
                foreach (int seed in new[] { 2, 17, 37 })
                {
                    var state = template.Instantiate(seed);
                    var entries = Entries(state.FingerprintGame.CurrentPlayer).Select(e => e.Card.Id).ToArray();
                    Require(entries.Length == slots && entries.All(c => !string.IsNullOrEmpty(c)),
                        $"{id}/{seat}: lost retained cards on projection.");
                    foreach (var copy in new[] { loaded, cloned })
                        Require(entries.SequenceEqual(Entries(copy.Instantiate(seed).FingerprintGame.CurrentPlayer).Select(e => e.Card.Id)),
                            $"{id}/{seat}: retained cards changed on clone or reload.");
                    rows.AddRange(entries);
                    if (!backlog) continue;
                    Require(entries.Single() == "CS2_029", $"{id}/{seat}: lost publicly shown backlog card.");
                    var play = AutoSearchTasks(state).First(t => t is PlayCardTask && t.Source.Card.Id == "CS2_231");
                    var next = state.ApplyLegal(BotAction.From(play)).FingerprintGame.CurrentPlayer;
                    Require(next.HandZone.IsFull && next.HandZone.Last().Card.Id == entries.Single() &&
                        Entries(next).Length == 0 && Entries(owner).Length == slots, "Backlog delivery or branch isolation failed.");
                    rows.Add(next.HandZone.Last().Card.Id);
                }
                RecordChoiceSearch(game, trace.ForkReplay(), Legal(game, trace.Steps.Count), rows, prefer: "CS2_231");
                if (!backlog)
                {
                    var joint = Game.LoadSnapshot(game.SaveSnapshot());
                    var jointTrace = trace.ForkReplay();
                    var fullOwner = joint.CurrentPlayer;
                    QuestRules.AddPlayerEffect(fullOwner, fullOwner.Hero, "JAIL_509e");
                    while (!fullOwner.HandZone.IsFull) Add(fullOwner, "CS2_182", Zone.HAND);
                    Generic.Draw(fullOwner);
                    jointTrace.BeforeDecision(joint);
                    IPlayable Pending(Controller player) =>
                        PayloadRules.Entries(player.AppliedEnchantments.Single(e => e.Card.Id == "JAIL_509e")).Single();
                    Require(Pending(fullOwner).Card.Id == "CS2_029", "Expected the visible survivor in the backlog.");
                    var jointTemplate = GumbelTemplate(joint, seat, jointTrace);
                    foreach (int seed in new[] { 2, 17, 37 })
                    {
                        var projected = jointTemplate.Instantiate(seed).FingerprintGame.CurrentPlayer;
                        Require(Pending(projected).Card.Id == "CS2_029" && Entries(projected).Length == slots &&
                            Entries(projected).Count(e => e.Card.Id == "CS2_029") == 1,
                            $"Backlog and void samples mixed for seat {seat}, seed {seed}.");
                        rows.AddRange(Entries(projected).Select(c => c.Card.Id));
                    }
                    foreach (bool full in new[] { false, true })
                    {
                        var next = Game.LoadSnapshot(game.SaveSnapshot());
                        var path = trace.ForkReplay();
                        var recipient = next.CurrentPlayer;
                        if (full) while (!recipient.HandZone.IsFull) Add(recipient, "CS2_182", Zone.HAND);
                        FairMove(next, path, t => t is EndTurnTask);
                        FairMove(next, path, t => t is EndTurnTask);
                        Require(next.CurrentPlayer == recipient && Entries(recipient).Length == slots - 2 &&
                            recipient.HandZone.Count(c => c.Card.Id == "CS2_029") == (full ? 0 : 2),
                            $"Unexpected void returns for seat {seat}, full={full}.");
                        var after = GumbelTemplate(next, seat, path);
                        var restored = GumbelTemplate(Game.LoadSnapshot(next.SaveSnapshot()), seat, path);
                        var fork = GumbelTemplate(next.CloneExact(history: true), seat, path);
                        foreach (int seed in new[] { 2, 17, 37 })
                        {
                            var remaining = new List<string>();
                            path.Ledger(seat).Sample(next, recipient, seed, remaining);
                            Require(remaining.Count == slots - 2, $"Void samples include retired entries for seat {seat}.");
                            var world = after.Instantiate(seed).FingerprintGame.CurrentPlayer;
                            var ids = Entries(world).Select(c => c.Card.Id).ToArray();
                            Require(ids.Length == remaining.Count && (full || !ids.Contains("CS2_029")),
                                $"Observed spell returned to the void for seat {seat}.");
                            foreach (var copy in new[] { restored, fork })
                                Require(ids.SequenceEqual(Entries(copy.Instantiate(seed).FingerprintGame.CurrentPlayer).Select(c => c.Card.Id)),
                                    $"Void returns changed on clone or reload for seat {seat}.");
                            rows.AddRange(ids);
                        }
                    }
                }
                return rows;
            }

            IPlayable[] Entries(Controller p) => PayloadRules.Entries(p.AppliedEnchantments.Single(e => e.Card.Id == host));
        }
    }
}

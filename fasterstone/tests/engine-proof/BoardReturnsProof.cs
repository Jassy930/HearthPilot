using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks;
using SabberStoneCore.Tasks.SimpleTasks;
using static Core2026Proof;

internal static class BoardReturnsProof
{
    [GroupProof("board-returns")]
    internal static void Run()
    {
        foreach (int seed in new[] { 11, 2, 17, 31 })
        {
            var game = CorpseProof.NewGame(CardClass.DRUID, enabled: false);
            var p = game.CurrentPlayer;
            var old = Summon(p.Opponent, "BE_349t");
            var plain = Summon(p, "CS2_231");
            if (seed == 31)
            {
                Core2026Proof.Check(Generic.TransformBlock(p.Opponent, Cards.FromId("EDR_844"), old), "replacement transform");
                old = p.Opponent.BoardZone.Single();
            }
            else Generic.ChangeEntityBlock(p.Opponent, old, Cards.FromId("EDR_844"), true);
            if (seed == 17) new ControlTask(EntityType.TARGET).Process(game, p, plain, old, new TaskStack());
            var source = Add(p, seed is 11 or 2 ? "EDR_232" : "MEND_046t");
            var visible = new Dictionary<int, string> { [old.Id] = "EDR_844", [plain.Id] = "CS2_231" };
            if (source.Card.Id == "MEND_046t")
            {
                PayloadRules.StoreCard(source, 1, Cards.FromId("EDR_232"));
                visible.Add(source.Id, source.Card.Id);
            }
            game.SetRandomSeed(seed);
            PlayEntity(game, p, source);
            var expected = game.HistoryFacts.Records.OfType<ResidenceChangedFact>()
                .Where(m => m.Entered && m.Zone == Zone.DECK && visible.ContainsKey(m.EntityId)).ToArray();
            Core2026Proof.Check(expected.Length == visible.Count, "all public bodies entered a deck");

            void Verify(Game branch, string stage)
            {
                string label = $"board return seed={seed} {stage}";
                var cache = branch.HistoryFacts.BoardReturns;
                Core2026Proof.Check(cache?.Count == expected.Length && expected.All(m =>
                    cache.TryGetValue(m.Sequence, out string id) && id == visible[m.EntityId]), label + " frozen identity");
                foreach (var owner in new[] { branch.Player1, branch.Player2 })
                {
                    var known = OwnDeckLedger.Observe(branch, owner, null).Known(branch, owner);
                    var added = expected.Where(m => m.ControllerId == owner.Id).Select(m => visible[m.EntityId]);
                    Core2026Proof.Check(known.GetValueOrDefault("CS2_182") == 26 && known.Count == 1 + added.Count() &&
                        added.All(id => known.GetValueOrDefault(id) == 1), label + $" seat {owner.PlayerId}");
                }
            }

            Verify(game, "live");
            var clone = game.CloneExact(history: true);
            Core2026Proof.Check(clone.PowerHistory.Full.Count == 0, "clone has no display prefix");
            Verify(clone, "clone");
            Verify(Game.LoadSnapshot(clone.SaveSnapshot()), "without display prefix");
            Verify(Game.LoadSnapshot(game.SaveSnapshot()), "snapshot");

            // 洗入后的隐藏变形不能覆盖当时的公开身份。
            Generic.ChangeEntityBlock(old.Controller, old, Cards.FromId("CS2_179"), true);
            Verify(Game.LoadSnapshot(game.SaveSnapshot()), "hidden change");
            Play(game, p, "TIME_001");
            var pending = Game.LoadSnapshot(game.SaveSnapshot());
            RewindTestHelpers.KeepIfOffered(pending);
            Verify(pending, "loaded keep");
            RewindTestHelpers.AnswerRewind(game);
            Verify(game, "rewind");
        }
        var hidden = CorpseProof.NewGame();
        var card = Summon(hidden.Player2, "CS2_231");
        Generic.ReturnToHandBlock(hidden.Player2, card);
        hidden.Player2.HandZone.Remove(card);
        Core2026Proof.Check(Generic.ShuffleIntoDeck(hidden.Player2, hidden.Player2.Hero, card), "private return");
        Core2026Proof.Check(Game.LoadSnapshot(hidden.SaveSnapshot()).HistoryFacts.BoardReturns == null, "hand breaks public return");
        Console.WriteLine("PASS board returns: both seats, transform, control, no packets, snapshot, Rewind and private hand");
    }
}

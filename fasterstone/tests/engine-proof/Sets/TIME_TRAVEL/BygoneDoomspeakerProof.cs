using SabberStoneCore.Actions;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks;
using static Core2026Proof;
using static StandardSetsProof;
using static PoolPilotProof;
using static TimeTravelS2Proof;

internal static class BygoneDoomspeakerProof
{
    [GroupProof("fair-discard")]
    internal static void FairDiscard()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            string Branch(string hidden)
            {
                var game = HistoryFactsProof.Fixture();
                if (seat == 2) End(game);
                var owner = game.CurrentPlayer;
                Add(owner.Opponent, hidden);
                Add(owner, "CS2_182");
                var card = Add(owner, "TIME_008");
                var root = FairBotState.CreateTemplate(game, seat, DeckStyle.Value, new FairOptions()).Instantiate(37);
                var after = root.ApplyLegal(root.Actions.First(a => a.Source == card.Id)).FingerprintGame;
                foreach (var branch in new[] { after, after.CloneExact() })
                {
                    var events = branch.HistoryFacts.Query.Discards().ToArray();
                    Core2026Proof.Check(events.Length == 2 && events[0].Definition.ReadDefinition().Id == "CS2_182"
                        && !events[1].DefinitionKnown && !events[1].OriginKnown
                        && branch.IdEntityDic[events[1].EntityId] is Unknown && branch.CurrentPlayer.Opponent.HandZone.IsEmpty,
                        "known and anonymous discards must both resolve");
                    branch.HistoryFacts.NormalizeSnapshotTail();
                    branch.HistoryFacts.Validate(branch);
                }
                Core2026Proof.Check(owner.Opponent.HandZone.Count == 1 && root.Facts.Opponent.Hand.Count == 1,
                    "discard must stay in its branch");
                var reply = after.CloneExact();
                reply.ProjectHistoryForFairView(3 - seat);
                reply.HistoryFacts.Validate(reply);
                Core2026Proof.Check(!reply.HistoryFacts.Query.Discards().Last().DefinitionKnown,
                    "changing seats must not reveal the simulated discard");
                PlayEntity(game, owner, card);
                Core2026Proof.Check(game.HistoryFacts.Query.Discards().Last().Definition.ReadDefinition().Id == hidden,
                    "the live discard retains its identity");
                return after.HistoryFacts.CanonicalText();
            }
            Core2026Proof.Check(Branch("CS2_182") == Branch("CS2_029"), "hidden discard leaked card type");
        }
        Console.WriteLine("PASS fair discard: both seats, alternate hands, authoritative and anonymous events");
    }

    internal static void Run() => StandardSetsProof.Case("TIME_008", (g, p, id) => {
        var own = Enumerable.Range(0, 3).Select(_ => Add(p, "CS2_182")).ToArray();
        var other = Enumerable.Range(0, 3).Select(_ => Add(p.Opponent, "CS2_171")).ToArray();
        long draws = g.Random.DrawCount;
        Resume(g, next => { Play(next, next.Player1, id); RewindTestHelpers.KeepIfOffered(next); });
        Core2026Proof.Check(p.HandZone.Count == 2 && p.Opponent.HandZone.Count == 2 && g.Random.DrawCount == draws + 2,
            "one seeded discard per player; played source excluded");
        Core2026Proof.Check(own.Count(c => c.Zone.Type == Zone.GRAVEYARD) == 1 && other.Count(c => c.Zone.Type == Zone.GRAVEYARD) == 1
            && p.DiscardedEntities.Count == 1 && p.Opponent.DiscardedEntities.Count == 1, "real discard bookkeeping on both owners");
        EmptyHand(p); EmptyHand(p.Opponent); draws = g.Random.DrawCount;
        Play(g, p, id); RewindTestHelpers.KeepIfOffered(g);
        Core2026Proof.Check(g.Random.DrawCount == draws && p.HandZone.IsEmpty && p.Opponent.HandZone.IsEmpty, "empty hands no RNG");
        var last = Add(p.Opponent, "CS2_182"); draws = g.Random.DrawCount;
        Play(g, p, id); RewindTestHelpers.KeepIfOffered(g);
        Core2026Proof.Check(last.Zone.Type == Zone.GRAVEYARD && p.Opponent.DiscardedEntities.Contains(last.Id)
            && g.Random.DrawCount == draws + 1, "singleton opposing hand discarded by its owner");
    });
}

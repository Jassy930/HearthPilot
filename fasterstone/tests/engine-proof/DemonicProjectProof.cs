using SabberStoneCore.Enums;
using SabberStoneCore.Tasks.SimpleTasks;
using static Core2026Proof;

internal static class DemonicProjectProof
{
    [GroupProof("demonic-project")]
    internal static void Run()
    {
        foreach (bool second in new[] { false, true })
        foreach (int own in new[] { 0, 1, 3 })
        foreach (int enemy in new[] { 0, 1, 3 })
        {
            var g = CorpseProof.NewGame(CardClass.WARLOCK, enabled: false);
            if (second) End(g);
            foreach (var p in new[] { g.CurrentPlayer, g.CurrentOpponent })
            {
                PoolPilotProof.EmptyHand(p);
                Add(p, "CS2_008");
                for (int i = 0; i < (p == g.CurrentPlayer ? own : enemy); ++i) Add(p, "CS2_182");
            }
            PoolPilotProof.Resume(g, branch =>
            {
                var owner = branch.CurrentPlayer;
                var spell = Add(owner, "BOT_913");
                var pool = RandomCardTask.GetCardList(spell, CardType.MINION, race: Race.DEMON);
                var rng = branch.Random.Clone();
                var expected = new Dictionary<int, string>();
                foreach (var p in new[] { owner, owner.Opponent })
                {
                    var candidates = p.HandZone.Where(c => c.Card.Type == CardType.MINION).ToArray();
                    foreach (var card in p.HandZone.Where(c => c != spell)) expected.Add(card.Id, card.Card.Id);
                    if (candidates.Length == 0) continue;
                    var target = candidates[candidates.Length == 1 ? 0 : rng.Next(candidates.Length)];
                    expected[target.Id] = pool[rng.Next(pool.Count)].Id;
                }
                PlayEntity(branch, owner, spell);
                string label = $"Demonic Project P{owner.PlayerId} {own}/{enemy}";
                foreach (var p in new[] { owner, owner.Opponent })
                    Core2026Proof.Check(p.HandZone.Count == 1 + (p == owner ? own : enemy) &&
                        p.HandZone.All(c => c.Controller == p && expected[c.Id] == c.Card.Id), label + " transform each hand independently");
                Core2026Proof.Check(branch.Random.CaptureState().Equals(rng.CaptureState()), label + " target then Demon in seat order");
            });
        }
        Console.WriteLine("PASS Demonic Project: both seats, each hand has zero, one or three eligible minions");
    }
}

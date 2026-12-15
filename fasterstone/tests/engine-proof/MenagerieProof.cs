using SabberStoneCore.Enums;
using static Core2026Proof;

internal static class MenagerieProof
{
    [GroupProof("menagerie-battlecries")]
    internal static void Run()
    {
        string[] tribes = { "CS2_120", "EX1_043", "EX1_506" };
        foreach (string id in new[] { "KAR_095", "KAR_702" })
        foreach (bool second in new[] { false, true })
        for (int mask = 0; mask < 8; ++mask)
        {
            var g = CorpseProof.NewGame(CardClass.HUNTER, enabled: false);
            if (second) End(g);
            var p = g.CurrentPlayer;
            for (int i = 0; i < tribes.Length; ++i)
            {
                Summon(p.Opponent, tribes[i]);
                if ((mask & (1 << i)) == 0) continue;
                Summon(p, tribes[i]);
                if (mask == 7) Summon(p, tribes[i]);
            }
            PoolPilotProof.Resume(g, branch =>
            {
                var owner = branch.CurrentPlayer;
                var rng = branch.Random.Clone();
                var selected = new List<int>();
                foreach (var tribe in tribes)
                {
                    var targets = owner.BoardZone.Where(m => m.Card.Id == tribe).ToArray();
                    if (targets.Length > 0) selected.Add(targets[targets.Length == 1 ? 0 : rng.Next(targets.Length)].Id);
                }
                Play(branch, owner, id);
                foreach (var minion in owner.BoardZone.Concat(owner.Opponent.BoardZone))
                {
                    int gain = selected.Contains(minion.Id) ? (id == "KAR_095" ? 1 : 2) : 0;
                    Core2026Proof.Check(minion.AttackDamage == minion.Card.ATK + gain && minion.Health == minion.Card.Health + gain,
                        $"{id} P{owner.PlayerId} mask={mask} {minion.Card.Id} expected +{gain}/+{gain}");
                }
                Core2026Proof.Check(branch.Random.CaptureState().Equals(rng.CaptureState()), id + " RNG only for competing targets");
            });
        }
        Console.WriteLine("PASS Menagerie: both battlecries and seats, eight tribe subsets, seeded picks");
    }
}

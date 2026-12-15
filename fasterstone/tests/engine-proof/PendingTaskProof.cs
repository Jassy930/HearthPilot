using SabberStoneCore.Tasks.SimpleTasks;
using static Core2026Proof;

internal static class PendingTaskProof
{
    [GroupProof("pending-tasks")]
    internal static void Run()
    {
        var root = HistoryFactsProof.Fixture();
        foreach (var g in new[] { root, root.CloneExact(history: true),
            root.CloneForSimulation(37, history: false, suppressPowerHistory: true, lazyDormant: true) })
        {
            var queue = g.TaskQueue;
            var p = g.Player1;
            var order = new List<int>();
            CustomTask Step(int id) => new((game, controller, source, target, stack) => order.Add(id));
            queue.Enqueue(Step(5), p, p.Hero, null);
            queue.StartEvent();
            queue.Enqueue(Step(3), p, p.Hero, null);
            queue.EnqueuePendingTask(Step(1), p, p.Hero, null);
            queue.EnqueuePendingTask(Step(2), p, p.Hero, null);
            queue.StartEvent();
            g.ProcessTasks();
            Core2026Proof.Check(order.SequenceEqual(new[] { 1, 2 }), "pending tasks alone drain in the inner event");
            queue.EndEvent();
            queue.EnqueuePendingTask(Step(4), p, p.Hero, null);
            g.ProcessTasks();
            Core2026Proof.Check(order.SequenceEqual(new[] { 1, 2, 3, 4 }), "ordinary tasks precede resumed tasks");
            queue.EndEvent();
            g.ProcessTasks();
            Core2026Proof.Check(order.SequenceEqual(new[] { 1, 2, 3, 4, 5 }) && queue.IsQuiescent,
                "parent queue survives nested drains without replay or loss");
        }
        foreach (var effect in new[] { "TRL_085", "TRL_319" })
        {
            var g = HistoryFactsProof.Fixture();
            Play(g, g.Player1, effect);
            for (int i = 0; i < 3; i++) Summon(g.Player2, "CS2_200");
            PoolPilotProof.Resume(g, branch =>
            {
                var p = branch.Player1;
                var targets = branch.Player2.BoardZone;
                if (effect == "TRL_085")
                {
                    Play(branch, p, "CORE_BAR_541", targets[1]);
                    Core2026Proof.Check(p.Choice?.Choices.Count == 3, "Runed Orb retains the player's Discover");
                    CoreCostProof.Answer(branch);
                    Core2026Proof.Check(p.HandZone.Count == 3 && p.NumSpellsPlayedThisGame == 1,
                        "one hand play, one Discover per target");
                }
                else
                {
                    B15HeroPowersProof.Use(branch, p.Hero.HeroPower, targets[1]);
                    Core2026Proof.Check(p.HeroPowerActivationsThisTurn == 1 && !branch.HistoryFacts.Query.Casts().Any(),
                        "Dragonhawk does not replay the payment or count as casting a spell");
                }
                Core2026Proof.Check(targets.Count == 3 && targets.All(m => m.Damage == (effect == "TRL_085" ? 2 : 1))
                    && p.Choice == null && branch.TaskQueue.IsQuiescent, effect + " resolves all three targets once");
            });
        }
        Console.WriteLine("PASS pending tasks: nested event order, lazy clone, Zentimo, Dragonhawk, snapshot");
    }
}

using SabberStoneCore.Actions;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;

internal static class FairAutonomousTurnProof
{
    [GroupProof("fair-autonomous-turn")]
    internal static void Run()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            PlayTurn(seat, null, false);
            Core2026Proof.Check(CopyHand(seat, "CS2_182") == CopyHand(seat, "CS2_029"),
                "A private hand identity changed the controlled turn.");
            foreach (bool weapon in new[] { false, true })
                Core2026Proof.Check(PlayTurn(seat, "CS2_182", weapon) == PlayTurn(seat, "CS2_200", weapon),
                    "A private deck identity changed the controlled turn.");
        }
        Console.WriteLine("PASS fair autonomous turns: both seats, known draws, anonymous draws, Kingslayers and hidden copies");
    }

    private static FairBotState Root(Game game, int seat) =>
        FairBotState.CreateTemplate(game, seat, DeckStyle.Control, new FairOptions {
            TrackOwnDeck = true, MaterializeOwnDeckTriggers = true, RemoveOpponentSecrets = true,
            ShowOwnCarriedCards = true, ShowPublicCaptures = true
        }).Instantiate(37);

    private static string CopyHand(int seat, string hidden)
    {
        var game = HistoryFactsProof.Fixture();
        if (seat == 2) End(game);
        var owner = game.CurrentPlayer;
        PoolPilotProof.EmptyHand(owner);
        Add(owner.Opponent, hidden);
        var satyr = Add(owner, "EDR_521");
        var yogg = Add(owner, "BE_009");
        var root = Root(game, seat);
        var before = root.FingerprintGame.CurrentPlayer;
        Core2026Proof.Check(root.CanExpand && before.DeckZone.All(c => c is not Unknown) &&
            before.Opponent.HandZone.Single() is Unknown, "Only the opponent hand can supply the anonymous copy.");
        var branch = root.ApplyLegal(root.Actions.First(a => a.Source == yogg.Id)).FingerprintGame;
        var actor = branch.ControllerById(owner.Id);
        var copy = actor.HandZone.Single();
        var facts = branch.HistoryFacts.Query;
        Core2026Proof.Check(copy is Unknown && facts.LatestHandEntry(copy.Id).EntryKind == HistoryHandEntryKind.Generated &&
            facts.Plays().Any(f => f.EntityId == satyr.Id && f.Turn == game.Turn + 1) &&
            !facts.Payments().Any(f => f.EntityId == copy.Id) && branch.CurrentPlayer == actor.Opponent,
            "A copy made during the controlled turn must stay anonymous and unplayed.");
        return branch.HistoryFacts.CanonicalText();
    }

    private static string PlayTurn(int seat, string hidden, bool weapon)
    {
        var game = HistoryFactsProof.Fixture();
        if (seat == 2) End(game);
        var owner = game.CurrentPlayer;
        PoolPilotProof.EmptyHand(owner);
        int anonymous = hidden == null ? 0 : weapon ? 2 : 1;
        if (hidden != null)
        {
            PoolPilotProof.ClassDeck(owner);
            for (int i = 0; i < anonymous; i++)
                owner.DeckZone.AddGenerated(Cards.FromId(hidden), owner.Hero, shuffle: true);
        }
        if (weapon) Play(game, owner, "TIME_875t1");
        owner.UsedMana = 0;
        var wisp = Add(owner, "CS2_231");
        var yogg = Add(owner, "BE_009");
        var root = Root(game, seat);
        var before = root.FingerprintGame.CurrentPlayer;
        Core2026Proof.Check(root.CanExpand && before.HandZone.All(c => c is not Unknown) &&
            before.DeckZone.Count(c => c is Unknown) == anonymous, "Unknown slots must start in the projected deck.");

        var after = root.ApplyLegal(root.Actions.First(a => a.Source == yogg.Id)).FingerprintGame;
        var actor = after.ControllerById(owner.Id);
        int turn = game.Turn + 1;
        var facts = after.HistoryFacts.Query;
        var draws = facts.HandEntries().Where(e => e.ControllerId == actor.Id && e.Turn == turn).ToArray();
        Core2026Proof.Check(after.CurrentPlayer == actor.Opponent && after.Turn == turn + 1 &&
            AutonomousTurnRules.HasUsed(actor) && !AutonomousTurnRules.IsActive(after) &&
            OldGodRules.UsedAbilities((Minion)after.IdEntityDic[yogg.Id]) == 12,
            "Yogg must finish both abilities and pass control.");
        Core2026Proof.Check(draws.Length == (weapon ? 2 : 1) && draws[0].EntryKind == HistoryHandEntryKind.TurnStartDraw &&
            (!weapon || draws[1].EntryKind == HistoryHandEntryKind.Draw && facts.AttacksStarted().Any(f => f.Turn == turn)),
            "Expected the start draw and the optional Kingslayers draw.");
        var plays = facts.Plays().Where(f => f.Turn == turn).ToArray();
        Core2026Proof.Check(plays.Length == (hidden == null ? 2 : 1) && plays.All(f => f.DefinitionKnown) &&
            plays.Any(f => f.EntityId == wisp.Id) && actor.HandZone.Count == anonymous &&
            actor.HandZone.All(c => c is Unknown && draws.Any(d => d.EntityId == c.Id) &&
                !facts.Payments().Any(f => f.Turn == turn && f.EntityId == c.Id)),
            "Only known cards may be paid for and played, including a zero-cost Wisp.");
        after.HistoryFacts.NormalizeSnapshotTail();
        after.HistoryFacts.Validate(after);
        Core2026Proof.Check(root.CanExpand && yogg.Zone == owner.HandZone && before.HandZone.Count == 2 &&
            !AutonomousTurnRules.HasUsed(owner), "Controlled turn mutated the root or live game.");

        Core2026Proof.Check(game.Process(PlayCardTask.Any(owner, yogg)) &&
            game.HistoryFacts.Query.Plays().Any(f => f.Turn == turn && f.DbfId == Cards.FromId(hidden ?? "CS2_182").AssetId),
            "The live controlled turn must still play the actual draw.");
        return after.HistoryFacts.CanonicalText();
    }
}

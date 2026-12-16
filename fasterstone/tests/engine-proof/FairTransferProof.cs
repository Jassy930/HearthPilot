using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class FairTransferProof
{
    [GroupProof("fair-transfer")]
    internal static void Run()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            var minion = Smuggle(seat, "CS2_182", false);
            var spell = Smuggle(seat, "CS2_029", false);
            Core2026Proof.Check(minion == spell, "Private card type or identity changed simulated history.");
            Smuggle(seat, "CS2_029", true);
            TransferredRoots(seat, fromDeck: false);
            TransferredRoots(seat, fromDeck: true);
            var game = HistoryFactsProof.Fixture();
            if (seat == 2) End(game);
            var branch = Root(game, seat).FingerprintGame;
            var owner = branch.CurrentPlayer;
            var card = Generic.DrawFrom(owner, owner.Opponent);
            Core2026Proof.Check(card is Unknown && card.Zone == owner.HandZone, "Cross-deck draw must stay anonymous.");
            CheckTransfer(branch, card, Zone.DECK, null);
        }
        Console.WriteLine("PASS fair transfers: both seats, hidden and revealed hands, deck draws, branches and live snapshots");
    }

    private static FairBotState Root(Game game, int seat) =>
        FairBotState.CreateTemplate(game, seat, DeckStyle.Control, new FairOptions {
            TrackOwnDeck = true, RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
            ShowOwnCarriedCards = true, ShowPublicCaptures = true
        }).Instantiate(37);

    private static void TransferredRoots(int seat, bool fromDeck)
    {
        var game = HistoryFactsProof.Fixture();
        if (seat == 2) End(game);
        var owner = game.CurrentPlayer;
        var enemy = owner.Opponent;
        IPlayable roots;
        if (fromDeck)
        {
            roots = Entity.FromCard(enemy, Cards.FromId("CORE_AT_037"), zone: enemy.DeckZone);
            Generic.DrawFrom(owner, enemy, roots);
        }
        else
        {
            Summon(owner, "JAIL_205");
            roots = Add(enemy, "CORE_AT_037");
            End(game);
            End(game);
        }

        var legal = owner.Options().Where(t => t.Source?.Id == roots.Id).Select(BotAction.From).ToArray();
        var hit = legal.Single(a => a.ChooseOne == 1 && a.Target == enemy.Hero.Id);
        var summon = legal.Single(a => a.ChooseOne == 2);
        foreach (var live in new[] { game, game.CloneExact(), Game.LoadSnapshot(game.SaveSnapshot()) })
        {
            var root = Root(live, seat);
            Core2026Proof.Check(root.Actions.Where(a => a.Source == roots.Id).SequenceEqual(legal),
                "Transferred Living Roots lost targets or gained a spurious untargeted action.");
            var damage = root.Apply(hit).FingerprintGame.CurrentPlayer;
            var swarm = root.Apply(summon).FingerprintGame.CurrentPlayer;
            Core2026Proof.Check(damage.Opponent.Hero.Damage == enemy.Hero.Damage + 2 &&
                swarm.BoardZone.Count(m => m.Card.Id == "AT_037t") == 2 &&
                root.FingerprintGame.IdEntityDic[roots.Id].Zone == root.FingerprintGame.CurrentPlayer.HandZone,
                "Transferred modes must resolve independently for their new controller.");
            var held = live.IdEntityDic[roots.Id];
            Core2026Proof.Check(held.Zone == live.CurrentPlayer.HandZone && held.ChooseOnePlayables.All(o =>
                o.Controller == live.CurrentPlayer && o.Zone == live.CurrentPlayer.SetasideZone &&
                o[Generic.PrivateDecisionOfferTag] == seat && o[GameTag.PARENT_CARD] == held.Id),
                "Private options must follow their parent through a transfer.");
        }
        var other = Root(game, enemy.PlayerId).FingerprintGame;
        Core2026Proof.Check(!other.IdEntityDic.Values.Any(c => c.Card.Id is "AT_037a" or "AT_037b"),
            "The other seat must not inherit private options from the new hand.");
        ChooseOneProof.PlayOption(game, owner, roots, 2);
        Core2026Proof.Check(owner.BoardZone.Count(m => m.Card.Id == "AT_037t") == 2, "Live transferred summon.");
    }

    private static string Smuggle(int seat, string id, bool revealed)
    {
        var game = HistoryFactsProof.Fixture();
        if (seat == 2) End(game);
        var owner = game.CurrentPlayer;
        var original = Add(owner.Opponent, id);
        original.Cost = 1;
        if (revealed) original[GameTag.REVEALED] = 1;
        var trial = B16ObjectivesTrialProof.Trial(owner, "CAP_405tb1", "CAP_405t3", "CAP_405t8");
        owner.Hero.Damage = 15;
        var root = Root(game, seat);
        var move = root.Actions.First(a => a.Source == trial.Id);
        var after = root.ApplyLegal(move);
        var branch = after.FingerprintGame;
        var held = after.Facts.Own.Hand.Last();
        Core2026Proof.Check(branch.CurrentPlayer.Opponent.HandZone.IsEmpty && branch.CurrentPlayer.Hero.Damage == 3 &&
            after.CanExpand == revealed, "Trial must finish both effects and stop on an unknown hand.");
        Core2026Proof.Check(revealed ? held.CardId == id && held.Cost == 1 :
            held.Unknown && held.CardId == null && held.EntityId == 0 && held.Cost == 0,
            "Transfer exposed a hidden card or forgot a reveal.");
        foreach (var copy in new[] { branch, branch.CloneExact() })
            CheckTransfer(copy, copy.CurrentPlayer.HandZone.Last(), Zone.HAND, revealed ? id : null);
        Core2026Proof.Check(root.Facts.Opponent.Hand.Count == 1 && !root.FingerprintGame.HistoryFacts.Query.Transfers().Any()
            && original.Controller == owner.Opponent && original.Zone == owner.Opponent.HandZone,
            "Speculative transfer mutated the root or the live hand.");

        PlayEntity(game, owner, trial);
        Core2026Proof.Check(original.Controller == owner && original.Zone == owner.HandZone && original.Cost == 1,
            "Live transfer must preserve the physical card and its cost.");
        var restored = Game.LoadSnapshot(game.SaveSnapshot());
        CheckTransfer(restored, restored.IdEntityDic[original.Id], Zone.HAND, id);
        return branch.HistoryFacts.CanonicalText();
    }

    private static void CheckTransfer(Game game, IPlayable card, Zone from, string id)
    {
        var query = game.HistoryFacts.Query;
        var fact = query.Transfers().Single();
        var entry = query.LatestHandEntry(card.Id);
        Core2026Proof.Check(fact.ControllerId == card.Controller.Id && fact.FromControllerId == card.Controller.Opponent.Id &&
            fact.EntityId == card.Id && fact.FromZone == from && fact.Sequence == entry.Sequence + 1 &&
            entry.ControllerId == fact.ControllerId && entry.FromZone == from, "Broken hand-entry and transfer pair.");
        Core2026Proof.Check(id == null ? !fact.DefinitionKnown && !fact.OriginKnown : fact.Definition.ReadDefinition().Id == id,
            "Incorrect transfer identity or origin.");
        game.HistoryFacts.NormalizeSnapshotTail();
        game.HistoryFacts.Validate(game);
    }
}

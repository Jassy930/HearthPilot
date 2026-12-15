using System.Reflection;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using static Core2026Proof;

internal static class SuppressedHandProof
{
    [GroupProof("suppressed-hand")]
    internal static void Run()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            var game = HistoryFactsProof.Fixture();
            if (seat == 2) End(game);
            var owner = game.CurrentPlayer;
            var card = Add(owner, "CS2_231");
            var template = FairBotState.CreateTemplate(game, seat, DeckStyle.Control,
                new FairOptions { TrackOwnDeck = true, RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true });
            var a = template.Instantiate(37).FingerprintGame;
            var b = template.Instantiate(38).FingerprintGame;
            var source = a.IdEntityDic[card.Id];
            source.Cost = 6;
            Generic.RevealCardBlock(a.CurrentPlayer.Hero, source);
            Core2026Proof.Check(!a.EmitPowerHistory && !b.EmitPowerHistory && source[GameTag.REVEALED] == 0 &&
                b.IdEntityDic[card.Id].Cost != 6 && !b.PowerHistory.TryGetPublicHandReveal(card.Id, seat, out _, out _),
                "one suppressed search world disclosed its hand to another");
            var other = FairBotState.Create(b, owner.Opponent.PlayerId, 19, DeckStyle.Control);
            Core2026Proof.Check(other.Facts.Opponent.Hand.All(c => c.Unknown), "opposite seat inherited a sibling reveal");
            Core2026Proof.Check(typeof(PowerHistory).GetField("_publicHandReveals", BindingFlags.Instance | BindingFlags.NonPublic)
                .GetValue(PowerHistory.Suppressed) == null, "suppressed history allocated shared hand observations");

            Generic.RevealCardBlock(owner.Hero, card);
            foreach (var branch in new[] { game, game.CloneExact(history: false), game.CloneExact(history: true),
                Game.LoadSnapshot(game.SaveSnapshot()) })
                Core2026Proof.Check(branch.PowerHistory.TryGetPublicHandReveal(card.Id, seat, out string id, out int cost) &&
                    id == card.Card.Id && cost == card.Cost, "ordinary clone lost a local public reveal");
        }
        Console.WriteLine("PASS suppressed hand: both seats, search worlds, opposite view, normal clones and snapshots");
    }
}

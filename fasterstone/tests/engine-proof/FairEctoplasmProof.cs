using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class FairEctoplasmProof
{
    [GroupProof("fair-ectoplasm")]
    internal static void Run()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            foreach (int seed in new[] { 2, 3 })
            {
                var p = Slime(seat);
                var g = p.Game;
                var spell = p.HandZone.Last();
                var target = Summon(p.Opponent, "CS2_231");
                g.SetRandomSeed(seed);
                Play(g, p, "CATA_978", target);
                End(g);
                int cost = seed == 2 ? 3 : 0;
                Core2026Proof.Check(spell.Cost == cost && spell[GameTag.REVEALED] == 0, "discount fixture");
                Hidden(p, "random discount");
                Hidden(Game.LoadSnapshot(g.SaveSnapshot()).CurrentPlayer.Opponent, "snapshot");
                var own = View(p).Facts.Own.Hand.Single(c => c.CardId == "CAP_805t");
                Core2026Proof.Check(own.Cost == cost && own.Held.SequenceEqual(new[] { "CS2_182" }), "owner keeps the real spell");
                spell[GameTag.REVEALED] = 1;
                var shown = View(p.Opponent).Facts.Opponent.Hand.Single(c => c.CardId == "CAP_805t");
                Core2026Proof.Check(shown.Cost == cost && shown.Held.SequenceEqual(own.Held), "explicit reveal");
                spell[GameTag.REVEALED] = 0;
                Hidden(p, "expired reveal");
            }

            foreach (int seed in new[] { 2, 3 })
            {
                var p = Slime(seat);
                End(p.Game);
                p.Game.SetRandomSeed(seed);
                Play(p.Game, p.Opponent, "EDR_521");
                var copy = p.Opponent.HandZone.Last();
                Core2026Proof.Check(copy.Card.Id == (seed == 2 ? "CS2_023" : "CAP_805t"), "random copy fixture");
                Hidden(p.Opponent, "private copy");
                if (seed == 3) {
                    copy[GameTag.REVEALED] = 1;
                    var shown = View(p).Facts.Opponent.Hand.Single(c => c.CardId == "CAP_805t");
                    Core2026Proof.Check(shown.Held == null, "revealing a copy cannot identify its private source");
                }
            }

            var player = Slime(seat);
            var game = player.Game;
            var holder = player.HandZone.Last();
            player.HandZone.Swap(holder, player.HandZone[0]);
            Hidden(player, "reordered hand");
            player.SetasideZone.Add(player.HandZone.Remove(holder));
            Hidden(player, "left hand");
            player.HandZone.Add(player.SetasideZone.Remove(holder));
            Hidden(player, "same entity returned");
            Hidden(game.CloneExact(history: true).CurrentPlayer, "cold clone");
            Hidden(Slime(seat, history: false), "no packets");

            player = Slime(seat);
            holder = player.HandZone.Last();
            player.Game.SetRandomSeed(2);
            Play(player.Game, player, "JAIL_852");
            Core2026Proof.Check(holder.Controller == player.Opponent, "hand exchange fixture");
            Hidden(player, "exchange sender");
            Hidden(player.Opponent, "exchange recipient");

            foreach (bool history in new[] { true, false })
                PublicGenerator(seat, history);
        }
        Console.WriteLine("PASS fair Ectoplasm: both seats, discount, copy, hand changes, snapshot, reveal and fixed generator");
    }

    private static void PublicGenerator(int seat, bool history)
    {
        var game = LocationProofs.Game(41, history);
        if (seat == 2) End(game);
        Play(game, game.CurrentPlayer, "EX1_014");
        var bananas = game.CurrentPlayer.Opponent.HandZone.Where(c => c.Card.Id == "EX1_014t").ToArray();
        Core2026Proof.Check(bananas.Length == 2 && bananas.All(c => c[GameTag.REVEALED] == 0), "Mukla fixture");
        bananas[0].Cost = 0;
        foreach (var branch in new[] { game, game.CloneExact(history: true), Game.LoadSnapshot(game.SaveSnapshot()) })
        {
            var known = View(branch.CurrentPlayer).Facts.Opponent.Hand.Where(c => !c.Unknown).ToArray();
            Core2026Proof.Check(known.Length == 2 && known.All(c => c.CardId == "EX1_014t" && c.Cost == 1),
                "Mukla publicly promises two Bananas without revealing a private cost change");
        }
    }

    private static Controller Slime(int seat, bool history = true)
    {
        var g = LocationProofs.Game(41, history);
        if (seat == 2) End(g);
        var p = g.CurrentPlayer;
        foreach (var owner in new[] { p, p.Opponent })
            while (owner.HandZone.Count != 0) owner.SetasideZone.Add(owner.HandZone.Remove(0));
        Add(p, "CS2_023");
        Summon(p, "CS2_182");
        Play(g, p, "CAP_805");
        Core2026Proof.Check(p.HandZone.Last().Card.Id == "CAP_805t" && p.HandZone.All(c => c.Cost == 3), "two three-cost cards");
        return p;
    }

    private static FairBotState View(Controller viewer) =>
        FairBotState.CreateTemplate(viewer.Game, viewer.PlayerId, DeckStyle.Control, new FairOptions {
            TrackOwnDeck = true, ShowPublicCaptures = true, MaterializeOwnDeckTriggers = true,
            RemoveOpponentSecrets = true, ShowOwnCarriedCards = true
        }).Instantiate(37);

    private static void Hidden(Controller owner, string label)
    {
        var view = View(owner.Opponent);
        var game = view.FingerprintGame;
        var opponent = owner.PlayerId == 1 ? game.Player1 : game.Player2;
        Core2026Proof.Check(opponent.HandZone.Count == owner.HandZone.Count && opponent.HandZone.All(c => c is Unknown) &&
            view.Facts.Opponent.Hand.All(c => c.Unknown && c.EntityId == 0 && c.Cost == 0 && c.Held == null),
            "unrevealed Ectoplasm exposed by " + label);
    }
}

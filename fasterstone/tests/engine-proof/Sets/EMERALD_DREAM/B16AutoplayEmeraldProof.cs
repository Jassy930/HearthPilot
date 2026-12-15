using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;

internal static class B16AutoplayEmeraldProof
{
    internal static void Run()
    {
        StandardSetsProof.Case("EDR_031", Unpinned_Ohnahra);
        Unpinned_OhnahraCastsCrossClassHeraldSpell();
        StandardSetsProof.Case("FIR_907", Amirdrassil);
    }

    [GroupProof("fair-autoplay")]
    internal static void FairAutoplay()
    {
        foreach (int seat in new[] { 1, 2 })
            Core2026Proof.Check(Project(seat, "CS2_120") == Project(seat, "CS2_200"),
                "A hidden deck addition changed the autoplay history.");
        Console.WriteLine("PASS fair autoplay: both seats, mixed known and unknown slots and live resolution");

        static string Project(int seat, string hidden)
        {
            var game = HistoryFactsProof.Fixture();
            if (seat == 2) End(game);
            var owner = game.CurrentPlayer;
            B16AutoplayProof.EmptyDeck(owner);
            Summon(owner, "EDR_031");
            foreach (var id in new[] { hidden, "CS2_182", hidden, "CS2_182" })
                owner.DeckZone.AddGenerated(Cards.FromId(id), owner.Hero, shuffle: false);
            var root = FairBotState.CreateTemplate(game, seat, DeckStyle.Control, new FairOptions {
                ExplicitOwnDeck = new Dictionary<string, int> { ["CS2_182"] = 2 },
                TrackOwnDeck = true, MaterializeOwnDeckTriggers = true, RemoveOpponentSecrets = true
            }).Instantiate(37);
            var deck = root.FingerprintGame.CurrentPlayer.DeckZone;
            var top = deck.Reverse().Take(3).ToArray();
            int known = top.Count(c => c is not Unknown);
            Core2026Proof.Check(known is 1 or 2, "Expected mixed cards on top.");
            var branch = root.ApplyLegal(root.Actions.Single(a => a.Type == PlayerTaskType.END_TURN)).FingerprintGame;
            var actor = branch.ControllerById(owner.Id);
            Core2026Proof.Check(actor.DeckZone.Count == 1 && actor.BoardZone.Count == 1 + known &&
                actor.BoardZone.Count(c => c.Card.Id == "CS2_182") == known &&
                top.Where(c => c is Unknown).All(c => branch.IdEntityDic[c.Id].Zone == actor.SetasideZone),
                "Three attempts must consume three slots and resolve the known minions.");
            Core2026Proof.Check(deck.Count == 4 && owner.DeckZone.Count == 4, "Autoplay changed a parent deck.");
            End(game);
            Core2026Proof.Check(owner.DeckZone.Count == 1 && owner.BoardZone.Count == 4 &&
                owner.BoardZone.Any(c => c.Card.Id == hidden), "The live draw must use its real card.");
            return branch.HistoryFacts.CanonicalText();
        }
    }

    private static void Unpinned_OhnahraCastsCrossClassHeraldSpell()
    {
        var game = LocationProofs.Game(); var p = game.Player1;
        Summon(p, "EDR_031");
        B16AutoplayProof.EmptyDeck(p);
        var fourth = Entity.FromCard(p, Cards.FromId("CS2_179"), zone: p.DeckZone);
        var third = Entity.FromCard(p, Cards.FromId("CS2_120"), zone: p.DeckZone);
        var second = Entity.FromCard(p, Cards.FromId("CS2_182"), zone: p.DeckZone);
        var rejected = (Spell)Entity.FromCard(p, Cards.FromId("CATA_561"), zone: p.DeckZone);
        // Herald cards are playable by every class: a Hunter's Ritual of Power resolves, with the card's own Shaman Soldier.
        Core2026Proof.Check(p.HeroClass == CardClass.HUNTER && HeraldRules.CanCast(p, rejected, null), "Hunter may cast Ritual of Power");
        int hand = p.HandZone.Count;
        foreach (var next in B16AutoplayProof.Futures(game))
        {
            End(next); var owner = next.Player1;
            Core2026Proof.Check(next.IdEntityDic[rejected.Id].Zone == owner.GraveyardZone
                && next.IdEntityDic[second.Id].Zone == owner.BoardZone
                && next.IdEntityDic[third.Id].Zone == owner.BoardZone
                && owner.DeckZone.Single().Id == fourth.Id,
                "Ohnahra casts the cross-class Herald spell once, then advances through remaining two attempts");
            Core2026Proof.Check(HeraldRules.Count(owner) == 1 && owner.HandZone.Count == hand + 2
                && owner.BoardZone.Any(m => m.Card.Id == "CATA_565t") && owner[HeraldRules.Profile] == 0,
                "Ritual resolves for a Hunter: Shaman Soldier, two Breezlings, no profile lock-in");
        }
    }
    private static void Unpinned_Ohnahra(Game game, Controller p, string id)
    {
        var source = Summon(p, id);
        B16AutoplayProof.EmptyDeck(p);
        var weapon = Entity.FromCard(p, Cards.FromId("CS2_106"), zone: p.DeckZone);
        var location = Entity.FromCard(p, Cards.FromId("CORE_REV_990"), zone: p.DeckZone);
        var archer = Entity.FromCard(p, Cards.FromId("CS2_189"), zone: p.DeckZone);
        p.UsedMana = 10;
        End(game);
        Core2026Proof.Check(archer.Zone == p.BoardZone && location.Zone == p.BoardZone && p.Hero.Weapon == weapon
            && p.Opponent.Hero.Damage == 0 && p.DeckZone.IsEmpty, "Ohnahra mixed top-three no Battlecry, free weapon and location");
        End(game);
        while (!p.BoardZone.IsFull) Summon(p, "CS2_182");
        var a = Entity.FromCard(p, Cards.FromId("CS2_182"), zone: p.DeckZone);
        var b = Entity.FromCard(p, Cards.FromId("CORE_REV_990"), zone: p.DeckZone);
        var c = Entity.FromCard(p, Cards.FromId("CS2_189"), zone: p.DeckZone);
        foreach (var next in B16AutoplayProof.Futures(game))
        {
            End(next);
            Core2026Proof.Check(new[] { a.Id, b.Id, c.Id }.All(i => next.IdEntityDic[i].Zone == next.Player1.HandZone), "full board draws minions and locations without stalling");
        }
    }
    private static void Amirdrassil(Game game, Controller p, string id)
    {
        var location = LocationProofs.Play(p, id);
        var crowded = game.CloneExact(history: true);
        var owner = crowded.Player1;
        var crampedLocation = (BoardObject)crowded.IdEntityDic[location.Id];
        while (!owner.BoardZone.IsFull) Summon(owner, "CS2_171");
        owner.UsedMana = 10;
        int initialDeck = owner.DeckZone.Count, initialArmor = owner.Hero.Armor;
        B16AutoplayProof.Ready(crampedLocation);
        LocationProofs.Use(crampedLocation);
        Core2026Proof.Check(owner.BoardZone.IsFull && crampedLocation.Location.UsesCompleted == 1
            && owner.DeckZone.Count == initialDeck - 1 && owner.Hero.Armor == initialArmor + 1 && owner.RemainingMana == 1,
            "Amirdrassil skips only the summon on a full board");
        int slot = crampedLocation.ZonePosition;
        crampedLocation[GameTag.DAMAGE] = crampedLocation[GameTag.HEALTH] - 1;
        B16AutoplayProof.Ready(crampedLocation);
        LocationProofs.Use(crampedLocation);
        Core2026Proof.Check(crampedLocation.Zone == owner.GraveyardZone && owner.BoardZone.IsFull
            && owner.BoardZone.GetSlot(slot).Card.Cost == 2, "Amirdrassil uses its own slot on the last charge");
        for (int n = 1; n <= 3; n++)
        {
            p.UsedMana = 10;
            int deck = p.DeckZone.Count, armor = p.Hero.Armor, board = p.BoardZone.Count;
            B16AutoplayProof.Ready(location); LocationProofs.Use(location);
            Core2026Proof.Check(p.Hero.Armor == armor + n && p.DeckZone.Count == deck - n && p.RemainingMana == n,
                "Amirdrassil matching armor/draw/refresh magnitude " + n);
            Core2026Proof.Check(p.BoardZone.Count == board + 1 && p.BoardZone.Any(m => m.Card.Cost == n), "Amirdrassil exact-cost summon " + n);
            if (n == 1) B16AutoplayProof.AssertSaved(game);
        }
        Core2026Proof.Check(location.Zone == p.GraveyardZone && location.Location.UsesCompleted == 3, "three completed Amirdrassil uses");
    }
}

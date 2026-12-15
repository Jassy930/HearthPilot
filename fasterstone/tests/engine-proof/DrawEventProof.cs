using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class DrawEventProof
{
    [GroupProof("legacy-when-drawn")]
    internal static void WhenDrawn()
    {
        foreach (string id in new[] { "GVG_007", "AT_130" })
        foreach (bool second in new[] { false, true })
        foreach (bool stolen in new[] { false, true })
        foreach (bool full in new[] { false, true })
        {
            var game = HeraldProof.New(CardClass.MAGE, 41, CardClass.WARRIOR);
            if (second) End(game);
            var owner = game.CurrentPlayer;
            var deck = stolen ? owner.Opponent : owner;
            var card = Entity.FromCard(deck, Cards.FromId(id), zone: deck.DeckZone);
            var mine = Summon(owner, "CS2_182");
            var theirs = Summon(owner.Opponent, "CS2_182");
            while (full && !owner.HandZone.IsFull) Add(owner, "CS2_182");
            PoolPilotProof.Resume(game, branch => {
                var p = branch.CurrentPlayer;
                int hand = p.HandZone.Count, draws = p.NumCardsDrawnThisTurn, cursor = branch.PowerHistory.Full.Count;
                var drawn = Generic.Draw(p, branch.IdEntityDic[card.Id]);
                branch.DeathProcessingAndAuraUpdate();
                string label = $"{id} player={p.PlayerId} stolen={stolen} full={full}";
                Core2026Proof.Check(drawn.Controller == p && (full ? drawn.Zone == p.GraveyardZone : drawn.Zone == p.HandZone)
                    && p.HandZone.Count == hand + (full ? 0 : 1) && p.NumCardsDrawnThisTurn == draws + 1, label + " draw/zone");
                int all = !full && id == "GVG_007" ? 2 : 0;
                Core2026Proof.Check(p.Hero.Damage == all && p.Opponent.Hero.Damage == all && ((Minion)branch.IdEntityDic[theirs.Id]).Damage == all
                    && ((Minion)branch.IdEntityDic[mine.Id]).Damage == (full ? 0 : id == "GVG_007" ? 2 : 1), label + " damage");
                var rows = branch.PowerHistory.Full.Skip(cursor);
                Core2026Proof.Check(rows.OfType<PowerHistoryBlockStart>().Count(b => b.Source == card.Id && b.TriggerKeyword == (int)GameTag.TOPDECK)
                    == (full ? 0 : 1), label + " TOPDECK count");
                if (!full) Core2026Proof.Check(!DrawRevealed(rows, card.Id), label + " private hand card revealed");
            });
        }
        foreach (string id in new[] { "CAP_400t2t", "EDR_260t", "TLC_513t2", "GVG_056t" })
        {
            var game = HeraldProof.New(CardClass.MAGE, 41, CardClass.WARRIOR);
            var p = game.CurrentPlayer;
            var card = Entity.FromCard(p, Cards.FromId(id), zone: p.DeckZone);
            int cursor = game.PowerHistory.Full.Count, draws = p.NumCardsDrawnThisTurn;
            Generic.Draw(p, card);
            game.DeathProcessingAndAuraUpdate();
            Core2026Proof.Check(card.Zone != p.HandZone && DrawRevealed(game.PowerHistory.Full.Skip(cursor), card.Id)
                && p.NumCardsDrawnThisTurn == draws + 2 && p.HandZone.Single().Card.Id == "CS2_182", id + " public replacement draw");
        }
        Console.WriteLine("PASS when drawn: 16 hand/burn cases, 3 summoned minions and 1 spell");
    }

    private static bool DrawRevealed(IEnumerable<IPowerHistoryEntry> rows, int id) =>
        rows.OfType<PowerHistoryShowEntity>().Single(e => e.Entity.Id == id && e.Entity.Tags[GameTag.ZONE] == (int)Zone.DECK)
            .Entity.Tags.TryGetValue(GameTag.REVEALED, out int shown) && shown != 0;

    internal static void Run()
    {
        for (int seed = 1; seed <= 3; seed++)
        {
            var game = new Game(new GameConfig { RandomSeed = seed, StartPlayer = 1, Shuffle = false,
                SkipMulligan = true, Logging = false, History = true, FormatType = FormatType.FT_WILD,
                Player1Deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList(),
                Player2Deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList() });
            game.StartGame();
            var owner = game.Player1;
            foreach (var card in owner.HandZone.ToArray()) owner.SetasideZone.Add(owner.HandZone.Remove(card));
            Summon(owner, "BRM_031"); // Chromaggus copies each friendly draw.
            var egg = Entity.FromCard(owner, Cards.FromId("EX1_557")); owner.DeckZone.Add(egg);
            var top = Entity.FromCard(owner, Cards.FromId("CS2_029")); owner.DeckZone.Add(top);
            Play(game, owner, "DINO_411");
            Core2026Proof.Check(owner.HandZone.Count == 2 && owner.HandZone.All(c => c.Card.Id == "EX1_557")
                && owner.HandZone.Contains(egg) && top.Zone == owner.DeckZone,
                "filtered draw fires DRAW: Chromaggus copies Holy Eggbearer's selected egg exactly once");

            int hand = owner.HandZone.Count;
            Add(owner, "CS2_182");
            Core2026Proof.Check(owner.HandZone.Count == hand + 1, "created card added to hand is not a draw");
            Generic.Draw(owner, top);
            Core2026Proof.Check(owner.HandZone.Count == hand + 3 && owner.HandZone.Count(c => c.Card.Id == "CS2_029") == 2,
                "direct selected draw fires DRAW exactly once");
            Generic.Draw(owner.Opponent);
            Core2026Proof.Check(owner.HandZone.Count == hand + 3, "opponent draw does not trigger friendly Chromaggus");

            while (!owner.HandZone.IsFull) Add(owner, "CS2_182");
            foreach (bool selected in new[] { false, true })
            {
                var burned = Entity.FromCard(owner, Cards.FromId("CS2_182")); owner.DeckZone.Add(burned);
                int drawn = owner.NumCardsDrawnThisTurn;
                Generic.Draw(owner, selected ? burned : null);
                Core2026Proof.Check(burned.Zone == owner.GraveyardZone && owner.HandZone.Count == 10
                    && owner.NumCardsDrawnThisTurn == drawn + 1, "burned draw behavior preserved");
            }
            foreach (var card in owner.DeckZone.ToArray()) owner.SetasideZone.Add(owner.DeckZone.Remove(card));
            int damage = owner.Hero.Damage;
            Core2026Proof.Check(Generic.Draw(owner) == null && owner.Hero.Damage == damage + 1 && owner.HandZone.Count == 10,
                "empty deck still fatigues without a draw");
        }
        BwonsamdiStopsWhenHandFills();
        Console.WriteLine("PASS filtered/direct DRAW events, generated cards, burn and fatigue boundaries");
    }

    private static void BwonsamdiStopsWhenHandFills()
    {
        for (int seed = 1; seed <= 3; seed++)
        foreach (bool copyDraw in new[] { false, true })
        {
            var game = new Game(new GameConfig { RandomSeed = seed, StartPlayer = 1, Shuffle = false,
                SkipMulligan = true, Logging = false, History = true, FormatType = FormatType.FT_WILD,
                Player1Deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList(),
                Player2Deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList() });
            game.StartGame();
            var owner = game.Player1;
            foreach (var card in owner.HandZone.ToArray()) owner.SetasideZone.Add(owner.HandZone.Remove(card));
            if (copyDraw) Summon(owner, "BRM_031");
            var eligible = Enumerable.Range(0, 2).Select(_ => Entity.FromCard(owner, Cards.FromId("CS2_171"))).ToArray();
            foreach (var card in eligible) owner.DeckZone.Add(card);
            for (int i = 0; i < 8; i++) Add(owner, "CS2_182");
            int deck = owner.DeckZone.Count, drawn = owner.NumCardsDrawnThisTurn;
            Play(game, owner, "TRL_260");
            int expectedDraws = copyDraw ? 1 : 2;
            Core2026Proof.Check(owner.HandZone.IsFull && owner.HandZone.Count(c => c.Card.Id == "CS2_171") == 2,
                "Bwonsamdi fills eight-card hand with eligible draws and any Chromaggus copy");
            Core2026Proof.Check(owner.DeckZone.Count == deck - expectedDraws
                && eligible.Count(c => c.Zone == owner.DeckZone) == 2 - expectedDraws
                && eligible.All(c => c.Zone != owner.GraveyardZone)
                && owner.NumCardsDrawnThisTurn == drawn + expectedDraws,
                "Bwonsamdi stops when Chromaggus fills hand; remaining eligible minion stays in deck, never burns");
        }
        Console.WriteLine("PASS Bwonsamdi stops at full hand after DRAW triggers; ordinary draws still fill hand");
    }
}

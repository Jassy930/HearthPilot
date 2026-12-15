using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;

internal static class ZentimoProof
{
    private static bool AdjacentTag(GameTag tag) => (int)tag is >= 32122 and <= 32124;

    [GroupProof("zentimo-casts")]
    internal static void OrdinaryCasts()
    {
        foreach (bool second in new[] { false, true })
        foreach (string setup in new[] { "fel", "silence", "holy", "bolt", "wrath1", "wrath2", "both" })
        {
            var g = CorpseProof.NewGame(CardClass.SHAMAN, enabled: false);
            if (second) End(g);
            var p = g.CurrentPlayer;
            PoolPilotProof.EmptyHand(p);
            var zentimo = (Minion)Play(g, p, "TRL_085");
            if (setup == "silence") zentimo.Silence();
            if (setup == "holy") PaladinAurasProof.Install(p, "BE_146");
            if (setup == "both") Summon(p, "OG_044");
            for (int i = 0; i < 3; ++i) Summon(p.Opponent, "CS2_200");
            var held = Add(p, "CATA_529");
            var violet = Add(p, "JAIL_735");
            var other = Add(p.Opponent, "CATA_529");
            p.Hero.Damage = 12;
            PoolPilotProof.Resume(g, branch =>
            {
                var owner = branch.CurrentPlayer;
                var board = owner.Opponent.BoardZone;
                int deck = owner.DeckZone.Count;
                bool fel = setup is "fel" or "silence";
                var spell = Add(owner, setup switch {
                    "fel" or "silence" => "CORE_BT_801", "holy" => "CORE_CS1_130", "bolt" => "EX1_238", _ => "EX1_154"
                });
                int mode = setup == "wrath1" ? 1 : setup == "wrath2" ? 2 : -1;
                var task = owner.Options().Single(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD &&
                    t.Source?.Id == spell.Id && t.Target?.Id == board[1].Id && t.ChooseOne == mode);
                Core2026Proof.Check(branch.Process(task), setup + " legal targeted spell");
                int count = setup == "silence" ? 1 : 3;
                int damage = setup == "wrath2" ? 1 : setup == "both" ? 4 : 3;
                var facts = branch.HistoryFacts.Query;
                var casts = facts.Casts().Where(f => f.EntityId == spell.Id).ToArray();
                var hits = facts.Damage().Where(f => f.SourceId == spell.Id).ToArray();
                var discount = branch.IdEntityDic[held.Id].Cost;
                string label = $"{setup} P{owner.PlayerId} cost={discount} casts={casts.Length} hits={hits.Length}";
                Core2026Proof.Check(board[1].Damage == damage && board[0].Damage == board[2].Damage &&
                    board[0].Damage == (count == 1 ? 0 : damage) && owner.Hero.Damage == 12 - (fel ? 3 * count : 0) &&
                    owner.OverloadOwed == (setup == "bolt" ? 3 : 0) &&
                    deck - owner.DeckZone.Count == (setup is "wrath2" or "both" ? 3 : 0), label + " effects");
                if (setup == "holy")
                    Core2026Proof.Check(owner.BoardZone.Count(m => m.Card.Id == "BE_142t" &&
                        m.AttackDamage == 1 && m.Health == 1 && m.HasDivineShield) == 3, label + " one Soldier per cast");
                Core2026Proof.Check(discount == 6 - (fel ? count : 0) && branch.IdEntityDic[other.Id].Cost == 6 &&
                    branch.IdEntityDic[violet.Id][GameTag.TAG_SCRIPT_DATA_NUM_1] == 1 &&
                    owner.NumSpellsPlayedThisGame == 1 && facts.Plays().Count(f => f.EntityId == spell.Id) == 1 &&
                    branch.TaskQueue.IsQuiescent, label + " one play, Fel discount per completed own cast");
                var starts = casts.Where(f => f.Outcome == HistoryCastOutcome.Started).ToArray();
                Core2026Proof.Check(starts.Length == count && starts[0].CasterKind == HistoryCastKind.Player &&
                    starts.Skip(1).All(f => f.CasterKind == HistoryCastKind.Repeat) &&
                    casts.GroupBy(f => f.CastId).All(c => c.Select(f => f.Outcome)
                        .SequenceEqual(new[] { HistoryCastOutcome.Started, HistoryCastOutcome.Completed })) &&
                    hits.Length == count * (setup == "both" ? 2 : 1) &&
                    starts.All(c => hits.Where(h => h.CastId == c.CastId).Sum(h => h.Amount) == damage) &&
                    hits.GroupBy(h => h.VictimId).All(gr => gr.Select(h => h.CastId).Distinct().Count() == 1) &&
                    hits.Single(h => h.VictimId == board[1].Id && h.Amount == (mode == 2 ? 1 : 3)).CastId == starts[0].CastId,
                    label + " one cast per target, including Choose Both");
            });
            Core2026Proof.Check(Game.LoadSnapshot(g.SaveSnapshot()).HistoryFacts.CanonicalText() ==
                g.HistoryFacts.CanonicalText(), setup + " completed cast history survives snapshot");
        }
        Console.WriteLine("PASS Zentimo ordinary casts: Fel discount, Lifesteal, silence, Holy aura, Overload, Wrath and Choose Both");
    }

    [GroupProof("zentimo")]
    internal static void Run()
    {
        foreach (bool second in new[] { false, true })
        foreach (string id in new[] { "BE_302", "CORE_BAR_541", "FIR_939" })
        foreach (string setup in new[] { "both", "shield", "location", "silence", "twice" })
        {
            var g = CorpseProof.NewGame(CardClass.SHAMAN, enabled: false);
            if (second) End(g);
            var p = g.CurrentPlayer;
            PoolPilotProof.EmptyHand(p);
            var source = (Minion)Play(g, p, "TRL_085");
            if (setup == "silence") source.Silence();
            if (setup == "twice") Summon(p, "TRL_085");
            var left = Summon(p.Opponent, "CS2_200");
            if (setup == "location") LocationProofs.Location(p.Opponent);
            var middle = Summon(p.Opponent, "CS2_200");
            var right = Summon(p.Opponent, "CS2_200");
            bool shield = setup == "shield";
            if (shield) middle.HasDivineShield = true;
            int repeats = setup switch { "silence" => 0, "location" => 1, "twice" => 4, _ => 2 };
            string label = $"Zentimo {id} {setup} P{p.PlayerId}";
            var spell = Play(g, p, id, middle);
            Core2026Proof.Check(g.TaskQueue.IsQuiescent && p.Choice != null && p.HandZone.Count == 0 &&
                left.Damage == 0 && right.Damage == 0 && middle.Damage == (shield ? 0 : 2) &&
                !middle.HasDivineShield && p.OverloadOwed == 0, label + " only the primary hit precedes the answer");
            int pick = id == "BE_302" ? p.Opponent.Hero.Id : p.Choice.Choices[0];
            Core2026Proof.Check(!PowerHistoryBuilder.FullEntity(spell).Entity.Tags.Keys.Any(AdjacentTag)
                && !g.PowerHistory.Full.OfType<PowerHistoryTagChange>().Any(e => AdjacentTag(e.Tag)), label + " private markers");
            if (setup == "shield")
            {
                var cancelled = g.CloneExact();
                cancelled.CancelChoicesForSimulationPass();
                Core2026Proof.Check(!cancelled.IdEntityDic[spell.Id].NativeTags.Keys.Any(AdjacentTag)
                    && !cancelled.HistoryFacts.Query.Casts().Any(f => f.CasterKind == HistoryCastKind.Repeat),
                    label + " cancelled choice leaves no repeats");
                if (id == "BE_302")
                {
                    var root = FairBotState.CreateTemplate(g, p.PlayerId, DeckStyle.Control,
                        new FairOptions { TrackOwnDeck = true, RemoveOpponentSecrets = true }).Instantiate(37);
                    var answer = root.Actions.Single(a => a.ChoicesText == pick.ToString());
                    var resolved = root.Apply(answer).FingerprintGame;
                    Core2026Proof.Check(resolved.CurrentPlayer.OverloadOwed == 3 && resolved.SpellCompletion == null &&
                        root.FingerprintGame.CurrentPlayer.Choice != null && p.Choice != null, label + " fair branch isolation");
                }
            }
            PoolPilotProof.Resume(g, branch =>
            {
                var owner = branch.CurrentPlayer;
                CoreCostProof.Answer(branch, pick);
                var casts = branch.HistoryFacts.Query.Casts().Where(f => f.EntityId == spell.Id).ToArray();
                Core2026Proof.Check(casts.Length == 2 * (1 + repeats) &&
                    casts.Count(f => f.CasterKind == HistoryCastKind.Repeat) == 2 * repeats &&
                    casts.GroupBy(f => f.CastId).All(group => group.Select(f => f.Outcome)
                        .SequenceEqual(new[] { HistoryCastOutcome.Started, HistoryCastOutcome.Completed })) &&
                    owner.NumSpellsPlayedThisGame == 1 && owner.Choice == null && branch.SpellCompletion == null &&
                    branch.TaskQueue.IsQuiescent && branch.IdEntityDic[spell.Id].Zone == owner.GraveyardZone &&
                    !branch.IdEntityDic[spell.Id].NativeTags.Keys.Any(AdjacentTag),
                    label + " one play and one completed cast per target");
                if (id == "BE_302")
                {
                    int damage = branch.HistoryFacts.Query.Damage().Where(f => f.SourceId == spell.Id).Sum(f => f.Amount);
                    Core2026Proof.Check(owner.OverloadOwed == 1 + repeats && damage == (1 + repeats) * 4 - (shield ? 2 : 0),
                        label + $" damage={damage} overload={owner.OverloadOwed}");
                }
                else
                {
                    var chosen = branch.HistoryFacts.Query.Discoveries().Select(f => branch.IdEntityDic[f.SelectedEntityIds.Single()]).ToArray();
                    bool SweetDreams(IPlayable c) => id == "FIR_939" && DarkGifts.GiftsOf(c).Single().Card.Id == "EDR_100t8e1";
                    Core2026Proof.Check(chosen.Length == 1 + repeats && chosen[0].Id == pick &&
                        chosen.All(c => c.Zone.Type == (SweetDreams(c) ? Zone.DECK : Zone.HAND)) &&
                        owner.HandZone.Count == chosen.Count(c => !SweetDreams(c)) &&
                        ((Minion)branch.IdEntityDic[left.Id]).Damage == (setup == "location" ? 0 : repeats) &&
                        ((Minion)branch.IdEntityDic[right.Id]).Damage == (setup == "location" ? 2 : repeats),
                        label + " chosen card and automatically resolved copies");
                }
            });
        }
        OtherChoices();
        SynchronousSpell();
        Console.WriteLine("PASS Zentimo: five decision spells, shield, location, silence, stacked triggers, fair play, clone and snapshot");
    }

    private static void SynchronousSpell()
    {
        var g = HistoryFactsProof.Fixture();
        Play(g, g.Player1, "TRL_085");
        for (int i = 0; i < 3; ++i) Summon(g.Player2, "CS2_182");
        PoolPilotProof.Resume(g, branch =>
        {
            var target = branch.Player2.BoardZone[1];
            var spell = Play(branch, branch.Player1, "CATA_554", target);
            var casts = branch.HistoryFacts.Query.Casts().Where(f => f.EntityId == spell.Id).ToArray();
            Core2026Proof.Check(branch.Player1.Choice == null && branch.Player2.BoardZone.All(m => m.Health == 1) &&
                casts.Length == 6 && casts[1].CasterKind == HistoryCastKind.Player && casts[1].Outcome == HistoryCastOutcome.Completed,
                "without a Dragon the primary spell finishes before either adjacent cast");
        });
    }

    private static void OtherChoices()
    {
        foreach (string id in new[] { "CATA_554", "DINO_414", "BE_302" })
        {
            var g = HistoryFactsProof.Fixture();
            var p = g.Player1;
            Play(g, p, "TRL_085");
            if (id == "CATA_554") Add(p, "CATA_484");
            var left = Summon(g.Player2, id == "BE_302" ? "EX1_506" : "CS2_182");
            var middle = Summon(g.Player2, "CS2_200");
            var right = Summon(g.Player2, "CS2_200");
            var spell = Play(g, p, id, middle);
            PoolPilotProof.Resume(g, branch =>
            {
                CoreCostProof.Answer(branch, left.Id);
                var board = branch.Player2.BoardZone;
                int repeats = branch.HistoryFacts.Query.Casts().Count(f => f.EntityId == spell.Id &&
                    f.Outcome == HistoryCastOutcome.Completed && f.CasterKind == HistoryCastKind.Repeat);
                Core2026Proof.Check(branch.Player1.Choice == null && branch.SpellCompletion == null &&
                    repeats == (id == "BE_302" ? 1 : 2), id + " completes without retargeting a dead neighbour");
                if (id == "BE_302") Core2026Proof.Check(board.Count == 2 && branch.Player1.OverloadOwed == 2 &&
                    ((Minion)branch.IdEntityDic[right.Id]).Damage >= 2, "surviving neighbour still gets a cast");
                if (id == "CATA_554") Core2026Proof.Check(board.All(m => m.Health == 1), "all original targets set to one");
                if (id == "DINO_414") Core2026Proof.Check(board[1].Card.Id == "CS2_182" &&
                    board[2].Card.Id != "CS2_200", "primary and adjacent transformations resolve independently");
            });
        }
    }
}

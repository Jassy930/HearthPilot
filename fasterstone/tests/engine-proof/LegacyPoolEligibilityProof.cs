using System.IO.Compression;
using System.Text.Json;
using HsSim;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class LegacyPoolEligibilityProof
{
    private static void Check(bool value, string message) => Core2026Proof.Check(value, message);
    internal static readonly string[] Ids = { "EX1_028", "GVG_070", "AT_101" };

    [GroupProof("anima-golem")]
    internal static void AnimaGolem()
    {
        var failures = new List<string>();
        foreach (bool second in new[] { false, true })
        foreach (bool ownTurn in new[] { false, true })
        foreach (string setup in new[] { "alone", "ally", "location", "dormant", "silenced" })
        {
            var game = HeraldProof.New(CardClass.WARLOCK, 47, CardClass.WARLOCK);
            var p = second ? game.Player2 : game.Player1;
            if ((game.CurrentPlayer == p) != ownTurn) End(game);
            var golem = Summon(p, "GVG_077");
            Summon(p.Opponent, "CS2_182");
            if (setup == "ally") Summon(p, "CS2_182");
            if (setup == "location") LocationProofs.Location(p);
            if (setup == "dormant") Summon(p, "CS2_182")[GameTag.DORMANT] = 1;
            if (setup == "silenced") golem.Silence();
            PoolPilotProof.Resume(game, End);
            bool dies = setup is "alone" or "location" or "dormant";
            if (dies ? golem.Zone != p.GraveyardZone : golem.Zone != p.BoardZone)
                failures.Add($"P{p.PlayerId} ownTurn={ownTurn} {setup} {golem.Zone.Type}");
        }
        Check(failures.Count == 0, $"Anima Golem {failures.Count}/20 failures: " + string.Join(", ", failures));
        var card = Cards.FromId("GVG_077");
        Check(Cards.IsFormatLegal(card, FormatType.FT_WILD) && Cards.AllWild.Contains(card)
            && !Cards.IsFormatLegal(card, FormatType.FT_STANDARD), "Anima Golem Wild identity");
        Console.WriteLine("PASS Anima Golem: both turns, both seats, ally, location, dormant and Silence");
    }

    [GroupProof("wee-spellstopper")]
    internal static void WeeSpellstopper()
    {
        foreach (bool second in new[] { false, true })
        foreach (bool friendly in new[] { false, true })
        {
            var game = HeraldProof.New(CardClass.MAGE, 53);
            if (second) End(game);
            var p = game.CurrentPlayer;
            var owner = friendly ? p : p.Opponent;
            var left = Summon(owner, "CS2_182");
            var first = Summon(owner, "GVG_122");
            var middle = Summon(owner, "CS2_182");
            var last = Summon(owner, "GVG_122");
            LocationProofs.Location(owner);
            var distant = Summon(owner, "CS2_182");
            var spell = Add(p, "CS2_029");
            PoolPilotProof.Resume(game, branch => {
                void CanTarget(Minion body, bool expected)
                {
                    var tasks = branch.CurrentPlayer.Options().Where(t => t.ActionTarget?.Id == body.Id).ToArray();
                    Check(tasks.Any(t => t.Source?.Id == spell.Id) == expected &&
                        tasks.Any(t => t.PlayerTaskType == SabberStoneCore.Tasks.PlayerTasks.PlayerTaskType.HERO_POWER) == expected,
                        $"GVG_122 P{p.PlayerId} friendly={friendly} target={body.Id} expected={expected}");
                }
                CanTarget(first, true);
                CanTarget(left, false);
                CanTarget(middle, false);
                CanTarget(distant, true);
                ((Minion)branch.IdEntityDic[first.Id]).Silence();
                branch.DeathProcessingAndAuraUpdate();
                CanTarget(left, true);
                CanTarget(middle, false);
                Kill(branch, (Minion)branch.IdEntityDic[last.Id]);
                CanTarget(middle, true);
            });
        }
        var card = Cards.FromId("GVG_122");
        Check(Cards.IsFormatLegal(card, FormatType.FT_WILD) && Cards.AllWild.Contains(card)
            && !Cards.IsFormatLegal(card, FormatType.FT_STANDARD), "Wee Spellstopper Wild identity");
        Console.WriteLine("PASS Wee Spellstopper: spell and hero power, both sides, location, overlapping sources, Silence and death");
    }

    internal static void Run()
    {
        var definitions = ClientExport.TryCards();
        foreach (string id in Ids)
        {
            var card = Cards.FromId(id);
            Check(card.Implemented && card.Collectible, id + " registered");
            if (definitions != null)
            {
                var data = definitions[id];
                Check(card.AssetId == data.GetProperty("dbfId").GetInt32(), id + " registered pinned identity");
                Check(card.Cost == data.GetProperty("cost").GetInt32() && card.ATK == data.GetProperty("atk").GetInt32()
                    && card.Health == data.GetProperty("health").GetInt32() && (card.Text ?? "") == data.GetProperty("text").GetString(), id + " current export stats/cost/text");
                Check(card.Races.Select(r => r.ToString()).Order().SequenceEqual(data.GetProperty("races").EnumerateArray().Select(r => r.GetString()).Order()), id + " current export races");
                foreach (var tag in new[] { GameTag.STEALTH, GameTag.TAUNT, GameTag.CHARGE, GameTag.WINDFURY, GameTag.DIVINE_SHIELD })
                    Check(card[tag] == (data.GetProperty("tags").TryGetProperty(((int)tag).ToString(), out var value) ? value.GetInt32() : 0), id + " current text-relevant tag " + tag);
            }
            else ClientExport.Skip("Legacy pool eligibility cards against the client export");
            foreach (bool summon in new[] { false, true })
            {
                var game = new Game(new GameConfig { RandomSeed = 27, StartPlayer = 1, SkipMulligan = true, Shuffle = false,
                    History = true, Logging = false, Player1Deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList(),
                    Player2Deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList() });
                game.StartGame();
                var minion = summon ? Summon(game.Player1, id) : (Minion)Play(game, game.Player1, id);
                Check(minion.AttackDamage == card.ATK && minion.Health == card.Health && minion.Cost == 5 && minion.Zone.Type == Zone.PLAY, id + " play/summon stats");
                Check(minion.HasStealth == (id == "EX1_028"), id + " printed Stealth");
                Check(Canonical.State(game) == Canonical.State(game.CloneExact(history: true)), id + " clone before attack");
                Check(Canonical.State(game) == Canonical.State(Game.LoadSnapshot(game.SaveSnapshot())), id + " snapshot before attack");
                int health = game.Player2.Hero.Health;
                Attack(game, minion, game.Player2.Hero);
                Check(game.Player2.Hero.Health == health - card.ATK && !minion.HasStealth, id + " attack damage/removes Stealth");
                Check(Canonical.State(game) == Canonical.State(game.CloneExact(history: true)), id + " clone after attack");
            }
            PoolProofEvidence.Passed(id, "LegacyPoolEligibilityProof.Run:" + id);
            Console.WriteLine("PASS legacy pool eligibility " + id);
        }
    }
}

using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyHandConditions()
    {
        foreach (int seat in new[] { 1, 2 })
        foreach (string id in new[] { "EDR_524", "CAP_401" })
        {
            string Observe(bool hidden)
            {
                var game = FairFixture();
                var trace = FairTrace(game);
                if (seat == 2) FairMove(game, trace, t => t is EndTurnTask);
                var player = game.CurrentPlayer;
                var enemy = player.Opponent;
                while (enemy.HandZone.Count > 0) enemy.SetasideZone.Add(enemy.HandZone.Remove(0));
                Add(player, "CS2_029", Zone.HAND);
                var card = Add(player, id, Zone.HAND);
                if (id == "EDR_524") Add(enemy, hidden ? "CS2_029" : "CS2_200", Zone.HAND);
                else Entity.FromCard(enemy, Cards.FromId(hidden ? "CAP_400t2t" : "CS2_200"), zone: enemy.DeckZone);
                Require(PoweredUp.IsMet(card) == hidden, $"{id}: invalid hidden condition fixture.");
                var (state, history) = SrbEncode(game, trace, seat);
                Require(state.Tokens.Single(t => t.Zone == 3 && t.CardId == id).Attrs[35] == 0,
                    $"{id}: a private opponent condition reached the hand input.");
                return JsonSerializer.Serialize(state, AutoJson) + JsonSerializer.Serialize(history, AutoJson);
            }
            Require(Observe(false) == Observe(true), $"{id}: changing a hidden card changed the observation.");
        }

        var own = FairFixture().Player1;
        while (own.HandZone.Count > 0) own.SetasideZone.Add(own.HandZone.Remove(0));
        while (own.DeckZone.Count > 0) own.SetasideZone.Add(own.DeckZone.Remove(0));
        Entity.FromCard(own, Cards.FromId("CS2_029"), zone: own.DeckZone);
        foreach (string id in new[] { "TIME_443", "TIME_448", "TIME_449", "TLC_110", "JAIL_035", "EDR_256" })
        {
            var card = Add(own, id, Zone.HAND);
            Require(PoweredUp.IsMet(card) && !VisiblePoweredUp(card), $"{id}: raw deck contents reached the policy.");
        }
        var parts = GeneratedDefinitionRules.Creation(Cards.FromId("CAP_401"), Cards.FromId("JAIL_734"));
        var combined = Entity.FromCard(own, parts, zone: own.HandZone);
        Entity.FromCard(own.Opponent, Cards.FromId("CAP_400t2t"), zone: own.Opponent.DeckZone);
        Require(PoweredUp.IsMet(combined) && !VisiblePoweredUp(combined), "Inherited private hand condition.");
        own.SetasideZone.Add(own.DeckZone.Remove(0));
        Require(VisiblePoweredUp(combined), "A public empty-deck condition was lost with the private part.");
    }
}

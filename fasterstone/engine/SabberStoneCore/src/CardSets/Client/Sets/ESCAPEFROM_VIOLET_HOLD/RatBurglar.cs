using System.Collections.Generic;
using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.Auras;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.SimpleTasks;
using SabberStoneCore.Triggers;

namespace SabberStoneCore.CardSets.Client.Sets
{
    internal static class RatBurglar
    {
        internal const int DbfId = 131316;
        // 对手旧入手只保留匿名计数。离手可能消耗其中一张，不能据实局槽位反查。
        private static IPlayable[] ProjectedCards(Game game, Controller enemy)
        {
            var tracked = new HashSet<int>();
            int exits = 0, anonymous = 0;
            var history = game.HistoryFacts;
            for (long i = history.RecordCount; i > 0; i--)
            {
                var fact = history.RecordAt(i);
                if (fact.Turn != game.Turn) break;
                if (fact.ControllerId != enemy.Id) continue;
                if (fact is ResidenceChangedFact { Zone: Zone.HAND, Entered: false }) exits++;
                if (fact is not HandEnteredFact entry) continue;
                if (entry.EntityId != 0)
                {
                    // 分支中可识别的牌已离手或再次入手，抵消其自己的离手记录。
                    if ((!tracked.Add(entry.EntityId) || !enemy.HandZone.Any(c => c.Id == entry.EntityId)) && exits > 0)
                        exits--;
                }
                else if (exits > 0) exits--;
                else anonymous++;
            }
            foreach (var card in enemy.HandZone)
            {
                if (anonymous == 0) break;
                if (card is Unknown && tracked.Add(card.Id)) anonymous--;
            }
            return enemy.HandZone.Where(card => tracked.Contains(card.Id)).ToArray();
        }

        internal static void Configure(Card card)
        {
            card.Implemented = true;
            card.ExcludeFromLegacyRandomPools = true;
            card.ConsumesHistory = true;
            // Rule: latest successful entry this global turn qualifies; steal left-to-right, burning overflow via normal hand admission (history-facts R8).
            card.Power = new Power { Trigger = new Trigger(TriggerType.TURN_END) {
                SingleTask = new CustomTask((g, c, s, t, stack) => {
                    var cards = g.HistoryFacts.IsProjected ? ProjectedCards(g, c.Opponent) : c.Opponent.HandZone.Where(p => {
                        var entry = g.HistoryFacts.Query.LatestHandEntry(p.Id);
                        return entry != null && entry.ControllerId == c.Opponent.Id && entry.Turn == g.Turn;
                    }).ToArray();
                    foreach (var stolen in cards)
                    {
                        using var historyTransfer=g.Facts.CardTransfer(stolen,c.Opponent.Id,Zone.HAND,s);
                        using var temporaryTransfer = TemporaryRules.PreserveHandTransfer(stolen);
                        if (stolen.OngoingEffect is AdaptiveCostEffect costEffect) costEffect.Remove();
                        // Hand-to-hand theft preserves permanent costs; normal Remove resets them.
                        c.Opponent.HandZone.RemoveForTrade(stolen);
                        stolen.Controller = c;
                        stolen[GameTag.CONTROLLER] = c.PlayerId;
                        Generic.AddHandPhase(c, stolen);
                    }
                })
            } };
        }
    }
}

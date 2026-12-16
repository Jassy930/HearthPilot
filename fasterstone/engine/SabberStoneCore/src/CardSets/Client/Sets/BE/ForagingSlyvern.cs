using SabberStoneCore.Actions;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Model.Events;
using SabberStoneCore.Tasks.SimpleTasks;
using System;

namespace SabberStoneCore.CardSets.Client.Sets
{
    internal static class ForagingSlyvern
    {
        internal const int DbfId = 134936;
        internal static void Configure(Card card)
        {
            card.Implemented = true;
            card.ExcludeFromLegacyRandomPools = true;
            card.Power = new Power { DeathrattleTask = new CustomTask((g, c, s, t, stack) => {
                int count = Math.Max(0, ((Minion)s).AttackDamage);
                // Infinity is numeric and can be debuffed. Keep ordinary draws and their individual history blocks.
                bool oversized = (long)count * (count + 1L) / 2 > InfinityRules.Value;
                for (int left = count; left > 0; left--)
                {
                    if (oversized && c.DeckZone.IsEmpty)
                    {
                        var hero = c.Hero;
                        // The enclosing death phase owns resurrection, other Deathrattles and the game result.
                        if (hero.IsDead || g.State == State.COMPLETE) break;
                        // Pre-damage reactions can run before immunity unless a shield intercepts the hit.
                        if (hero.IsImmune && (hero.HasDivineShield || !hero.Events.HasSubscribers<PreDamageEvent>()))
                        {
                            Generic.DrawFatigue(c, left);
                            break;
                        }
                    }
                    Generic.Draw(c);
                }
            }) };
        }

    }
}

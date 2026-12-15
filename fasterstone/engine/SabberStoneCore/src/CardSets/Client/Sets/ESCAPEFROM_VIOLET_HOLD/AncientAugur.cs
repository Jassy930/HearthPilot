using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.SimpleTasks;

namespace SabberStoneCore.CardSets.Client.Sets
{
    internal static class AncientAugur
    {
        internal const int DbfId = 125878;
        internal static void Configure(Card card)
        {
            card.Implemented = true; card.ExcludeFromLegacyRandomPools = true;
            card.Power = new Power { PowerTask = new DecisionBattlecryTask("client/JAIL_303/v1",
                new DiscoverThenContinueTask(DiscoverEntitySource.EnemyHand),
                new CustomTask((g, c, s, t, stack) => {
                    var chosen = stack.Playables?.LastOrDefault();
                    if (chosen == null) return;
                    var actor = Enchantment.GetInstance(c, (IPlayable)s, s, Cards.FromId("JAIL_303e"));
                    actor[DiscoverRealRules.BoundEntity] = chosen.Id;
                    actor[DiscoverRealRules.WatchedController] = chosen.Controller.Id;
                    actor[DiscoverRealRules.Residence] = checked((int)g.HistoryFacts.Sequence);
                    if (!g.HistoryFacts.IsProjected)
                        actor[DiscoverRealRules.WatchedTurn] = g.HistoryFacts.Query.Residences(chosen.Id, Zone.HAND).Count();
                })) };
        }

        // 对方驻留事实在投影中不带实体号，后续入手事实仍能识别同一张牌。
        private static bool Stayed(HistoryFacts history, int start, int owner, int target = 0)
        {
            if (start <= 0 || start > history.Sequence) return false;
            for (long i = start; i <= history.RecordCount; i++)
            {
                var fact = history.RecordAt(i);
                if (target == 0)
                {
                    if (fact is ResidenceChangedFact { Zone: Zone.HAND, Entered: false } exit && exit.ControllerId == owner)
                        return false;
                    continue;
                }
                if (fact is HandEnteredFact hand && hand.EntityId == target ||
                    fact is ResidenceChangedFact { Zone: Zone.HAND } move && move.EntityId == target) return false;
            }
            return true;
        }

        // 新根没有真实槽位的观察。只要对方有牌离手就放弃追踪，否则用匿名槽模拟承诺。
        internal static void Project(Controller projected)
        {
            var history = projected.Game.HistoryFacts;
            if (!history.IsProjected || history.ProjectionOwner != projected.Id) return;
            foreach (var host in projected.BoardZone)
            {
                if (host.AppliedEnchantments == null) continue;
                foreach (var watch in host.AppliedEnchantments)
                {
                    if (watch.Card.Id != "JAIL_303e" || watch.Controller != projected) continue;
                    int start = watch[DiscoverRealRules.Residence];
                    watch.NativeTags.Remove(DiscoverRealRules.WatchedTurn);
                    watch.NativeTags.Remove(DiscoverRealRules.BoundEntity);
                    watch.NativeTags.Remove(DiscoverRealRules.Residence);
                    var enemy = projected.Opponent;
                    if (watch[DiscoverRealRules.WatchedController] != enemy.Id || !Stayed(history, start, enemy.Id)) continue;
                    var slot = enemy.HandZone.FirstOrDefault(card => card is Unknown);
                    if (slot == null) continue;
                    watch[DiscoverRealRules.BoundEntity] = slot.Id;
                    watch[DiscoverRealRules.Residence] = checked((int)history.Sequence);
                }
            }
        }

        internal static void ConfigureDeathrattle(Card card)
        {
            card.Implemented = true;
            card.Power = new Power { DeathrattleTask = new CustomTask((g, c, s, t, stack) => {
                var actor = t as Enchantment ?? s as Enchantment;
                if (actor == null || !g.IdEntityDic.TryGetValue(actor[DiscoverRealRules.BoundEntity], out var chosen)) return;
                var owner = g.ControllerById(actor[DiscoverRealRules.WatchedController]);
                if (chosen.Zone != owner.HandZone) return;
                if (g.HistoryFacts.IsProjected)
                {
                    if (actor[DiscoverRealRules.WatchedTurn] != 0 ||
                        !Stayed(g.HistoryFacts, actor[DiscoverRealRules.Residence], owner.Id, chosen.Id)) return;
                }
                else if (g.HistoryFacts.Query.Residences(chosen.Id, Zone.HAND).Count() != actor[DiscoverRealRules.WatchedTurn]) return;
                Generic.DiscardBlock(owner, chosen);
            }) };
        }
    }
}

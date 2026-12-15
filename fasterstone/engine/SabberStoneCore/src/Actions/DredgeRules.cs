using System;
using System.Linq;
using System.Collections.Generic;
using SabberStoneCore.Actions;
using SabberStoneCore.Auras;
using SabberStoneCore.Conditions;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks;
using SabberStoneCore.Tasks.SimpleTasks;
using SabberStoneCore.Triggers;

namespace SabberStoneCore.Actions
{
    public static class DredgeRules
    {
        internal const string RecipeKey = "engine/after-attack/71984/v1";
        // 本人答复过的展示代理。零为未选，正数为出库序号，洗牌后取负保留移位事实。
        internal const GameTag PickedAt = (GameTag)31009;

        internal static void ForgetTop(Controller owner)
        {
            if (owner.Game.Turn == 0 || owner.Game.HistoryFacts.IsProjected) return;
            foreach (var offer in owner.SetasideZone)
                if (offer.NativeTags.TryGetValue(PickedAt, out int at) && at > 0)
                    offer.NativeTags[PickedAt] = -at;
        }

        public static DiscoverThenContinueTask Choose() => new DiscoverThenContinueTask(Offers, Prepare);
        private static Card[] Offers(Game g, Controller c, IEntity s, TaskStack k) => c.DeckZone.Take(3).Select(p => p.Card).ToArray();
        private static void Prepare(IEntity source, IPlayable offer)
        {
            var c = source.Controller;
            int index = c.Choice.Choices.IndexOf(offer.Id);
            offer[Generic.PrivateDecisionOfferTag] = c.PlayerId;
            offer[DiscoverRealRules.BoundEntity] = c.DeckZone[index].Id;
            DiscoverRealRules.CopyDisplay(offer, c.DeckZone[index]);
        }
        public static ISimpleTask PutOnTop() => new CustomTask((g,c,s,t,k) => {
            var offer = k.Playables.LastOrDefault();
            if (offer == null || !g.IdEntityDic.TryGetValue(offer[DiscoverRealRules.BoundEntity], out var real) || real.Zone != c.DeckZone) return;
            if (offer.NativeTags.ContainsKey(PickedAt)) offer.NativeTags[PickedAt] = checked((int)g.HistoryFacts.Sequence);
            c.DeckZone.PutOnTop(real);
        });
    }
}

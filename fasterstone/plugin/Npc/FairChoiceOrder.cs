#if ENGINE_SOURCE
using System;
using System.Collections.Generic;
using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

internal static class FairChoiceOrder
{
    // 继承攻击后效果时来源实体可能已变，挂起的配方仍然标识探底。
    internal static bool IsDredge(Controller player) => player.Choice is { } choice &&
        (player.Game.Resolution.SuspendedEffect is { RecipeKey: "engine/after-attack/71984/v1" } frame &&
            frame.ControllerId == player.Id && frame.SourceId == choice.SourceId ||
         player.Game.IdEntityDic.TryGetValue(choice.SourceId, out var source) && source.Card.Id == "TSC_030");

    // 小池发现沿用原区域顺序。只看已经展示的候选，不查暗区有多少种牌，也不改实局选择。
    internal static List<int> For(Controller player)
    {
        var choice = player.Choice;
        if (choice?.ChoiceType != ChoiceType.GENERAL || choice.Choices.Count < 2 || IsDredge(player)) return null;
        var game = player.Game;
        game.IdEntityDic.TryGetValue(choice.SourceId, out var source);
        bool gifted = source?.Card.Id == "EDR_102t";
        if (gifted)
            game.IdEntityDic.TryGetValue(source[GameTag.CREATOR], out source);
        // 对手牌库的复制和旧版发现只生成新卡，不带原实体链接。
        if (source?.Card.Id is not ("EDR_528" or "ICC_415" or "UNG_029" or "BOT_435" or "CFM_605" or "TRL_339")
            && !choice.Choices.Any(id => game.IdEntityDic.RawAt(id) is { } card &&
                (card.Zone?.Type == Zone.DECK || card[DiscoverRealRules.BoundEntity] != 0))) return null;
        return Order(game, choice.Choices, gifted ? choice.SourceId : 0);
    }

    // 同名副本可能有不同的展示身材、费用和关键词。完全相同也保留每个选项和原任务号。
    internal static List<int> Order(Game game, IEnumerable<int> ids, int giftSource = 0) =>
        ids.Select(id => game.IdEntityDic.RawAt(id))
            .OrderBy(c => (c as Character)?.AttackDamage ?? c.Card.ATK)
            .ThenBy(c => DiscoverRealRules.VisibleBase(c.Card)?.Id, StringComparer.Ordinal)
            .ThenBy(c => c.Cost)
            .ThenBy(c => (c as Character)?.Health ?? c.Card.Health)
            // TIME_429 可将变体和原版调整为同一身材，Zone 8 仍展示各自的定义攻血。
            .ThenBy(c => c.Card.ATK)
            .ThenBy(c => c.Card.Health)
            .ThenBy(Keywords)
            .ThenBy(c => c.Card.Id == DiscoverRealRules.WatfinAnswer ? 0 : Part(c, GameTag.MODULAR_ENTITY_PART_1))
            .ThenBy(c => Part(c, GameTag.MODULAR_ENTITY_PART_2))
            .ThenBy(c => Part(c, AssembleRules.FirstHalf))
            .ThenBy(c => Part(c, AssembleRules.SecondHalf))
            // Watfin 洗回后可能和原版一起展示，差别只在可见名称或种族。
            .ThenBy(c => c.Card.Name, StringComparer.Ordinal)
            .ThenBy(c => string.Join(",", c.Card.Races), StringComparer.Ordinal)
            // 只比较本次发现的赠礼牌面，不能用上次选择留下的链接或实体号。
            .ThenBy(c => giftSource != 0 && game.IdEntityDic.TryGetValue(c[GameTag.DARK_GIFT_ENTITY], out var gift)
                && gift[GameTag.CREATOR] == giftSource ? gift.Card.Id : null, StringComparer.Ordinal)
            .Select(c => c.Id).ToList();

    // 首轮未选项已经展示过。重新建根时只从同一配方的展示还原，不跟随牌库链接或复制实局队列。
    internal static void RestoreStoneQueue(Controller owner, Controller projected)
    {
        if (owner.Choice is not { } choice || projected.Hero.Weapon is not { Card.Id: "TLC_460t" } stone ||
            owner.Game.Resolution.SuspendedEffect is not { ChosenEntities.Length: 1 } frame ||
            frame.ControllerId != owner.Id || frame.SourceId != choice.SourceId ||
            frame.RecipeKey is not ("b18/intertwined-fate/v1" or "client/TIME_857/v1" or "client/TIME_730/v1" or "client/EDR_517/v1"))
            return;
        // 帧中保存的可能是实牌编号，发现事实记录的是玩家点选的展示对象。
        var history = owner.Game.HistoryFacts.Query;
        var previous = history.Discoveries(history.ThisTurn).LastOrDefault(f => f.ControllerId == owner.Id);
        if (previous is not { EntityIdsKnown: true, SelectedEntityIds.Count: 1 } ||
            !owner.Game.IdEntityDic.TryGetValue(previous.SelectedEntityIds[0], out var selected) ||
            selected[GameTag.DISPLAYED_CREATOR] != frame.SourceId) return;

        var rejected = owner.SetasideZone.Where(c => c[Generic.PrivateDecisionOfferTag] == owner.PlayerId &&
            c[GameTag.DISPLAYED_CREATOR] == frame.SourceId && !PayloadRules.IsStored(c) &&
            c.Id != selected.Id && !choice.Choices.Contains(c.Id)).Select(c => c.Id).ToList();
        if (rejected.Count is < 1 or > 2) return;
        bool fromDeck = frame.RecipeKey == "b18/intertwined-fate/v1";
        if (fromDeck) rejected = Order(owner.Game, rejected);
        foreach (int id in rejected)
        {
            var offer = owner.Game.IdEntityDic[id];
            var entry = PayloadRules.StoreCard(projected, stone.Card.AssetId, offer.Card, 0);
            entry[GameTag.CREATOR] = stone.Id;
            if (!fromDeck) continue;
            SabberStoneCore.CardSets.Client.Sets.Watfin.RedactForFairView(entry);
            entry.Cost = offer.Cost;
            if (entry is Minion minion && offer is Minion shown)
            {
                minion.AttackDamage = shown.AttackDamage;
                minion.BaseHealth = shown.BaseHealth;
            }
            foreach (var tag in DisplayedKeywords)
                if (offer[tag] != entry[tag]) entry[tag] = offer[tag];
        }
    }

    // 与 Zone 8 的组件栏一致。这里只使用已展示的部件定义，不跟随代理或脚本里的实体引用。
    private static int Part(IPlayable c, GameTag tag) => c.Card[tag] != 0 ? c.Card[tag] : c[tag];

    private static readonly GameTag[] DisplayedKeywords = {
        GameTag.TAUNT, GameTag.DIVINE_SHIELD, GameTag.DEATHRATTLE, GameTag.RUSH, GameTag.CHARGE,
        GameTag.LIFESTEAL, GameTag.POISONOUS, GameTag.REBORN, GameTag.WINDFURY, GameTag.BATTLECRY
    };

    internal static bool HasKeyword(IPlayable c, GameTag tag) => tag switch
    {
        GameTag.TAUNT => c is Minion m && m.HasTaunt || c.Card.Taunt,
        GameTag.DIVINE_SHIELD => c is Minion m && m.HasDivineShield || c.Card.DivineShield,
        GameTag.DEATHRATTLE => c[tag] != 0 || c.Card.Deathrattle,
        GameTag.WINDFURY => c.Card.Windfury || c[tag] != 0 || c.Card[tag] != 0 || HasKeyword(c, GameTag.MEGA_WINDFURY),
        _ => c[tag] != 0 || c.Card[tag] != 0
    };

    private static int Keywords(IPlayable card)
    {
        int value = 0;
        foreach (var tag in DisplayedKeywords) value = (value << 1) | (HasKeyword(card, tag) ? 1 : 0);
        return value;
    }
}
#endif

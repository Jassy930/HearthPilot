using EngineZone = SabberStoneCore.Enums.Zone;
using EngineState = SabberStoneCore.Enums.State;
using EngineUnknown = SabberStoneCore.Model.Entities.Unknown;
using EngineWeapon = SabberStoneCore.Model.Entities.Weapon;
using EngineMinion = SabberStoneCore.Model.Entities.Minion;
using EngineHero = SabberStoneCore.Model.Entities.Hero;
using EngineController = SabberStoneCore.Model.Entities.Controller;
using EngineGame = SabberStoneCore.Model.Game;
using EngineEntity = SabberStoneCore.Model.Entities.Entity;
using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Threading;
using System.Linq;
using System.Reflection;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
#if ENGINE_SOURCE
using DiscoverRealRules = SabberStoneCore.Actions.DiscoverRealRules;
using DredgeRules = SabberStoneCore.Actions.DredgeRules;
using PayloadRules = SabberStoneCore.Actions.PayloadRules;
using PayloadPolicy = SabberStoneCore.Actions.PayloadPolicy;
using SabberStoneCore.Model.Rewind;
#endif

public sealed class FairOptions
{
    public bool RemoveOpponentSecrets;
    internal bool MaskOpponentHand;
    internal int AdditionalOpponentSecretSlots;
    public bool TrackOwnDeck;
    public bool MaterializeOwnDeckTriggers;
#if ENGINE_SOURCE
    public IReadOnlyDictionary<string, int> ExplicitOwnDeck;
    internal OwnDeckLedger Observations;
    internal FairOptions BeforeRewind()
    {
        var copy = (FairOptions)MemberwiseClone();
        // 本次尝试可能已抽到新牌。不能把尝试后的余牌数量当作行动前的数量。
        copy.ExplicitOwnDeck = null;
        copy.Observations = null;
        return copy;
    }
#endif
    // Reply views only: the simulated replier's opponent is the bot, whose Secrets the bot itself placed and knows.
    internal bool KeepOpponentSecrets;
    // Reply views only, own-deck-value: keep the simulated deck orders, so a card the line added is not sorted to the top by its new id.
    internal bool KeepDeckOrder;
    // AiFixes "carried-cards" (golden factory): the owner's own stored payload that its own hand/board host displays by
    // identity stays in the fair copy. Default false keeps every stored actor private (pre-fix behaviour).
    public bool ShowOwnCarriedCards;
    // AiFixes "death-held" (golden factory): an opponent card whose rules publicly name the minions it holds stays known.
    public bool ShowPublicCaptures;
    // AiFixes "death-chip" (golden factory): the search-free fallbacks score with the pilot's own evaluator. Null keeps the legacy one-ply score.
    public IStateEvaluator FallbackEvaluator;
}

internal sealed class SimulationFailureException : Exception
{
    internal readonly BotAction Action;
    internal SimulationFailureException(BotAction action, Exception cause) : base("Speculative action failed.", cause) { Action = action; }
}

public interface IStateEvaluator
{
    double Evaluate(FairFacts facts);
}

// Snapshots contain values only, so an evaluator cannot walk back to a mutable engine game.
public sealed class FairCard
{
    public readonly int EntityId, Cost, Attack, Health, Damage, Armor, Durability, Position;
    public readonly string CardId;
    public readonly bool Unknown, Taunt, DivineShield, Frozen, Exhausted, GeneratedQuest;
    internal readonly bool HasAttachedEffects;
    public readonly bool HasStoredSpell;
    // doomed-minions: carries a delayed self-destroy (see DoomedMinions); false off the board and for hidden cards.
    public readonly bool Doomed;
    public readonly CardType Type;
    public readonly IReadOnlyDictionary<GameTag, int> Tags;
    internal readonly int CardInternId, ScriptData1, ScriptData2, SpellPower, Dormant;
    // Publish the search epoch and content ID together: snapshots can be read by concurrent searches.
    internal long EndpointInternStamp;
    internal readonly int EndpointSharedSlot = -1;
#if ENGINE_SOURCE
    private readonly EngineZone? snapshotZone;
    private readonly bool silenced;
    internal readonly bool HasEntityReference;
    internal static bool UsesEntityNumber(Card card) =>
        PayloadRules.ReferencesEntity(card, GameTag.TAG_SCRIPT_DATA_NUM_1) && !PayloadRules.UsesReferenceTag(card);
    internal static bool HasStoredComponent(IPlayable host) =>
        host?.Card?.Id is "MEND_046t" or "TIME_704t" or "EDR_259e1" or "EDR_454t" or "BE_055t";
    internal static IPlayable SharedComponent(EngineGame game, IPlayable host, int viewer)
    {
        if (host is EngineUnknown || !HasStoredComponent(host)) return null;
        // 惰性克隆的槽位可能仍借用父局实体，存储项与授权必须在当前分支读取。
        if (host.Game != game) host = game.IdEntityDic[host.Id];
        int key = host.Card.Id == "BE_055t" ? PayloadRules.WeaponSpell : 1;
        var stored = PayloadRules.Entries(host, key).FirstOrDefault();
        return stored != null && PayloadRules.SharedWith(stored, viewer) ? stored : null;
    }
    private static readonly FairCard[] MaskedHandSlots = new FairCard[20];
    private static readonly IReadOnlyList<FairCard>[] MaskedHands = new IReadOnlyList<FairCard>[22];
    [ThreadStatic] private static (int[] Tags, long First, long Second, Card Definition, FairCard Card)[] fairCardCache;

    internal static IReadOnlyList<FairCard> MaskedHand(SabberStoneCore.Model.Zones.HandZone hand)
    {
        int count = hand.Count;
        int owner = hand.Controller.PlayerId - 1;
        if ((uint)owner >= 2 || count > 10) return null;
        for (int i = 0; i < count; i++)
            if (!TryMaskedSlot(hand.ReadSlot(i), out int slot) || slot != owner * 10 + i) return null;
        int key = owner * 11 + count;
        var cached = Volatile.Read(ref MaskedHands[key]);
        if (cached != null) return cached;
        var cards = new FairCard[count];
        for (int i = 0; i < count; i++) cards[i] = For(hand.ReadSlot(i));
        return Interlocked.CompareExchange(ref MaskedHands[key], Array.AsReadOnly(cards), null) ?? MaskedHands[key];
    }

    private static bool TryMaskedSlot(IPlayable card, out int slot)
    {
        if (card is EngineUnknown && card.NativeTags.Count == 3 && card.AuraEffects == null &&
            card.Zone?.Type == EngineZone.HAND && card.NativeTags.TryGetValue(GameTag.CONTROLLER, out int owner) &&
            (uint)(owner - 1) < 2 && (uint)card.ZonePosition < 10 &&
            card[GameTag.ZONE] == (int)EngineZone.HAND && card[GameTag.ZONE_POSITION] == card.ZonePosition + 1 &&
            card.Cost == 0)
        {
            slot = (owner - 1) * 10 + card.ZonePosition;
            return true;
        }
        slot = -1;
        return false;
    }
#endif

    internal static FairCard For(IPlayable card)
    {
#if ENGINE_SOURCE
        if (TryMaskedSlot(card, out int slot))
            return MaskedHandSlots[slot] ?? InstallMaskedCard(slot, card);
        if (card.NativeTags is EntityData data && !card.Card.IsQuest && CanCacheEffects(card))
        {
            if (data.CachedFairCard is FairCard cached && ReferenceEquals(data.CachedFairDefinition, card.Card) &&
                cached.Matches(card))
                return cached;
            FairCard created = null;
            if (data.TryReadFrozenIdentity(out var tags, out long first, out long second))
            {
                var cache = fairCardCache ??= new (int[], long, long, Card, FairCard)[512];
                int index = (System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(tags) ^
                    (int)first ^ (int)(first >> 32) ^ (int)second ^ (int)(second >> 32)) & (cache.Length - 1);
                ref var slotCache = ref cache[index];
                if (ReferenceEquals(slotCache.Tags, tags) && slotCache.First == first && slotCache.Second == second &&
                    ReferenceEquals(slotCache.Definition, card.Card) && slotCache.Card.Matches(card))
                {
                    created = slotCache.Card;
                    if (!created.HasEntityReference && !IsMapBinding(created.CardId)) data.CachedFairTags = created.Tags;
                }
                else
                {
                    created = new FairCard(card);
                    slotCache = (tags, first, second, card.Card, created);
                }
            }
            created ??= new FairCard(card);
            data.CachedFairDefinition = card.Card;
            data.CachedFairCard = created;
            return created;
        }
#endif
        return new FairCard(card);
    }

#if ENGINE_SOURCE
    private bool Matches(IPlayable card) =>
        EntityId == (card is EngineUnknown ? 0 : card.Id) &&
        snapshotZone == card.Zone?.Type && Position == card.ZonePosition && Cost == card.Cost &&
        HasAttachedEffects == ((card.AppliedEnchantments?.Count ?? 0) != 0 && card is not EngineUnknown) &&
        HasStoredSpell == (card is not EngineUnknown && SabberStoneCore.Actions.PayloadRules.WeaponSpellDbfId(card) != 0) &&
        (card is not EngineMinion minion || MatchesMinion(minion)) &&
        (card is not EngineHero hero || MatchesHero(hero)) &&
        (card is not BoardObject location || Durability == location.Durability) &&
        (card is not EngineWeapon weapon || Durability == weapon.Durability && Attack == weapon.AttackDamage);

    private static FairCard InstallMaskedCard(int slot, IPlayable card)
    {
        var created = new FairCard(card, slot);
        return Interlocked.CompareExchange(ref MaskedHandSlots[slot], created, null) ?? created;
    }

    private static bool CanCacheEffects(IPlayable card)
    {
        if (card.AppliedEnchantments is not { Count: > 0 } effects) return true;
        if (card is EngineMinion && card.Zone?.Type == EngineZone.PLAY)
        {
            for (int i = 0; i < effects.Count; i++)
                if (effects[i].Power?.DeathrattleTask != null) return false;
            return true;
        }
        return !DeathMeasures.Holds(card.Card.Id);
    }

    private bool MatchesCharacter(Character character) =>
        CantAttack == character.CantAttack && CantAttackHeroes == character.CantAttackHeroes &&
        AttacksThisTurn == character.NumAttacksThisTurn &&
        AttackLimit == (character[GameTag.MEGA_WINDFURY] > 0 ? 4 : character.HasWindfury ? 2 : 1) &&
        Frozen == character.IsFrozen && Stealth == character.HasStealth && Immune == character.IsImmune;

    private bool MatchesMinion(EngineMinion minion)
    {
        minion.PeekStats(out int attack, out int maxHealth, out int damage);
        return Attack == attack && Damage == damage && Health == maxHealth - damage &&
            Armor == minion.Armor && Taunt == minion.HasTaunt && DivineShield == minion.HasDivineShield &&
            silenced == minion.IsSilenced && Untouchable == minion.Untouchable &&
            RushOnly == minion.AttackableByRush && MatchesCharacter(minion) &&
            (snapshotZone != EngineZone.PLAY || Doomed == DoomedMinions.Of(minion));
    }

    private bool MatchesHero(EngineHero hero) =>
        Attack == hero.AttackDamage && Health == hero.Health && Damage == hero.Damage &&
        Armor == hero.Armor && MatchesCharacter(hero);
#endif

    internal static bool IsMapBinding(string id) => id == "TLC_435e" || id == "TLC_442e" || id == "TLC_900e";
    internal static bool IsHandBinding(string id) => id == "BE_EVENT_103e" || IsMapBinding(id);

    internal (int First, int Second) HandBindingSlots(IReadOnlyList<FairCard> hand)
    {
        bool pair = CardId == "BE_EVENT_103e";
        int first = 0, second = 0;
        for (int i = 0; i < hand.Count; i++) {
            int id = hand[i].EntityId;
            if (id == 0) continue;
            if (id == ScriptData1) first = i + 1;
            if (pair && id == ScriptData2) second = i + 1;
        }
        return pair && second < first ? (second, first) : (first, second);
    }

    internal FairCard(IPlayable card, int endpointSharedSlot = -1)
    {
        EndpointSharedSlot = endpointSharedSlot;
        Unknown = card is EngineUnknown; EntityId = Unknown ? 0 : card.Id; CardId = Unknown ? null : card.Card.Id;
#if ENGINE_SOURCE
        CardInternId = Unknown ? 0 : card.Card.InternId;
        snapshotZone = card.Zone?.Type;
        silenced = card is EngineMinion snapshotMinion && snapshotMinion.IsSilenced;
#endif
        if (Unknown && !card.Card.IsQuest)
        {
            Type = card.Card.Type; Cost = card.Cost; Position = card.ZonePosition;
            Exhausted = card[GameTag.EXHAUSTED] != 0;
            AttackLimit = card[GameTag.MEGA_WINDFURY] > 0 ? 4 : 1;
            Tags = FairTags.For(card);
            ScriptData1 = ReadTag(GameTag.TAG_SCRIPT_DATA_NUM_1);
            ScriptData2 = ReadTag(GameTag.TAG_SCRIPT_DATA_NUM_2);
            SpellPower = ReadTag(GameTag.SPELLPOWER);
            Dormant = ReadTag(GameTag.DORMANT);
            return;
        }
#if ENGINE_SOURCE
        HasStoredSpell = !Unknown && SabberStoneCore.Actions.PayloadRules.WeaponSpellDbfId(card) != 0;
        if (card.Card.IsQuest) {
            var origin = card;
            // Parallel quest components inherit their root's provenance; installation is not generation.
            for (int i = 0; i < 8 && origin[GameTag.DISPLAYED_CREATOR] != 0
                && card.Game.IdEntityDic.TryGetValue(origin[GameTag.DISPLAYED_CREATOR], out var parent)
                && !(parent is EngineUnknown) && QuestValue.IsQuest(parent.Card.Id); i++) origin = parent;
            GeneratedQuest = origin[GameTag.DISPLAYED_CREATOR] != 0
                || card.Game.HistoryFacts.Query.Discoveries().Any(f => f.EntityIdsKnown && f.SelectedEntityIds.Contains(origin.Id));
        }
#endif
        HasAttachedEffects = !Unknown && (card.AppliedEnchantments?.Count ?? 0) > 0;
        Type = card.Card.Type; Cost = card.Cost; Position = card.ZonePosition;
        var character = card as Character;
        Attack = character?.AttackDamage ?? (card as EngineWeapon)?.AttackDamage ?? 0;
        Health = character?.Health ?? 0; Armor = character?.Armor ?? 0; Damage = character?.Damage ?? 0;
        Durability = (card as EngineWeapon)?.Durability ?? 0;
#if ENGINE_SOURCE
        if (card is BoardObject location) Durability = location.Durability;
#endif
        Taunt = (card as EngineMinion)?.HasTaunt ?? false;
        DivineShield = (card as EngineMinion)?.HasDivineShield ?? false;
        Frozen = character?.IsFrozen ?? false; Exhausted = card[GameTag.EXHAUSTED] != 0;
        CantAttack = character?.CantAttack ?? false;
        CantAttackHeroes = character?.CantAttackHeroes ?? false;
        Stealth = character?.HasStealth ?? false; Immune = character?.IsImmune ?? false;
        AttacksThisTurn = character?.NumAttacksThisTurn ?? 0;
        AttackLimit = card[GameTag.MEGA_WINDFURY] > 0 ? 4 : character?.HasWindfury == true ? 2 : 1;
#if ENGINE_SOURCE
        Untouchable = (card as EngineMinion)?.Untouchable ?? false;
        RushOnly = (card as EngineMinion)?.AttackableByRush ?? false;
#endif
        var minion = card as EngineMinion;
        if (minion != null && card.Zone?.Type == EngineZone.PLAY) {
            FairDeathValue death = default, reborn = default, rebornDeath = default;
            bool hasDeathValues = false;
            Doomed = DoomedMinions.Of(minion);
            if (!minion.IsSilenced) Triggers = TriggerMeasures.For(card.Card.Id);
            if (minion.HasDeathrattle && !minion.IsSilenced && card.Power?.DeathrattleTask != null) {
                death = FairDeathValue.For(card.Card, card.Card);
                hasDeathValues = true;
                Death = DeathMeasures.For(card.Card, card.Card);
            }
            var effects = card.AppliedEnchantments;
            if (effects != null)
                for (int i = 0; i < effects.Count; i++)
                    if (effects[i].Power?.DeathrattleTask != null) {
                        death = death.Plus(FairDeathValue.For(effects[i].Card, card.Card));
                        hasDeathValues = true;
                        var granted = DeathMeasures.For(effects[i].Card, card.Card);
                        Death = Death == null ? granted : Death.Plus(granted);
                    }
            if (card[GameTag.REBORN] != 0 && card[GameTag.HAS_BEEN_REBORN] == 0) {
                reborn = FairDeathValue.Body(card.Card, 1);
                hasDeathValues = true;
                if (card.Card.Power?.DeathrattleTask != null) {
                    rebornDeath = FairDeathValue.For(card.Card, card.Card);
                    RebornDeath = DeathMeasures.For(card.Card, card.Card);
                }
            }
            if (hasDeathValues) deathValues = new DeathValues(death, reborn, rebornDeath);
        }
#if ENGINE_SOURCE
        // Captured minions a held card brings back; the hand's privacy mask removes these enchantments from hidden hands.
        else if (!Unknown && (card.AppliedEnchantments?.Count ?? 0) > 0 && DeathMeasures.Holds(card.Card.Id)) {
            var held = new List<string>();
            foreach (var effect in card.AppliedEnchantments)
                if (effect.CapturedCard?.Type == CardType.MINION &&
                    SabberStoneCore.Actions.DiscoverRealRules.VisibleBase(effect.CapturedCard) is Card visible) held.Add(visible.Id);
            if (held.Count != 0) Held = held.ToArray();
        }
#endif
        bool quest = card.Card.IsQuest;
#if ENGINE_SOURCE
        // 文本引用需要实体号，模型只观察可见数值。不能改写实体或共享的标签数组。
        HasEntityReference = card.NativeTags.TryGetValue(GameTag.TAG_SCRIPT_DATA_NUM_1, out int reference) &&
            reference != 0 && UsesEntityNumber(card.Card);
        if (HasEntityReference)
            Tags = new FairTags(card.NativeTags.Where(t => t.Key != GameTag.TAG_SCRIPT_DATA_NUM_1), 0, 0, false);
        else if (IsMapBinding(CardId))
            Tags = new FairTags(card.NativeTags.Where(t => t.Key != GameTag.TAG_SCRIPT_DATA_NUM_2 &&
                t.Key != GameTag.TAG_SCRIPT_DATA_ENT_1), 0, 0, false);
        else
#endif
        Tags = quest ? new FairTags(card.NativeTags, card[GameTag.QUEST_PROGRESS], card[GameTag.QUEST_PROGRESS_TOTAL], true)
            : FairTags.For(card);
        ScriptData1 = ReadTag(GameTag.TAG_SCRIPT_DATA_NUM_1);
        ScriptData2 = ReadTag(GameTag.TAG_SCRIPT_DATA_NUM_2);
        SpellPower = ReadTag(GameTag.SPELLPOWER);
        Dormant = ReadTag(GameTag.DORMANT);
    }
    private int ReadTag(GameTag tag) => Tags.TryGetValue(tag, out int value) ? value : 0;
    private sealed class DeathValues
    {
        internal readonly FairDeathValue Death, Reborn, RebornDeath;
        internal DeathValues(FairDeathValue death, FairDeathValue reborn, FairDeathValue rebornDeath)
        {
            Death = death;
            Reborn = reborn;
            RebornDeath = rebornDeath;
        }
    }
    private readonly DeathValues deathValues;
    public FairDeathValue DeathValue => deathValues == null ? default : deathValues.Death;
    public FairDeathValue RebornValue => deathValues == null ? default : deathValues.Reborn;
    public FairDeathValue RebornDeathValue => deathValues == null ? default : deathValues.RebornDeath;
    // death-value (AiFixes): measured data for the same public effects; null when there is none. Only that flag reads them.
    public readonly FairDeathMeasure Death, RebornDeath;
    // trigger-value (AiFixes): measured printed event triggers of a working board minion; null when there are none. Only that flag reads them.
    public readonly FairTriggerMeasure[] Triggers;
    public readonly IReadOnlyList<string> Held;
    public readonly bool CantAttack, CantAttackHeroes, Stealth, Immune, Untouchable, RushOnly;
    public readonly int AttacksThisTurn, AttackLimit;
}

// Value-only summaries of public card definitions; never execute tasks or inspect creator/payload identities.
public struct FairDeathValue
{
    public double Bodies, Attack, Health, Cost, Taunt, Shield, Cards, OpponentCards, Other;
    public bool Any => Bodies != 0 || Cards != 0 || OpponentCards != 0 || Other != 0;
    public FairDeathValue Plus(FairDeathValue b) => new FairDeathValue {
        Bodies = Bodies + b.Bodies, Attack = Attack + b.Attack, Health = Health + b.Health,
        Cost = Cost + b.Cost, Taunt = Taunt + b.Taunt, Shield = Shield + b.Shield,
        Cards = Cards + b.Cards, OpponentCards = OpponentCards + b.OpponentCards, Other = Other + b.Other };
    internal static FairDeathValue Body(SabberStoneCore.Model.Card c, int health = 0) => new FairDeathValue {
        Bodies = 1, Attack = c.ATK, Health = health > 0 ? health : c.Health, Cost = c.Cost,
        Taunt = c[GameTag.TAUNT] != 0 ? 1 : 0, Shield = c[GameTag.DIVINE_SHIELD] != 0 ? 1 : 0 };
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, FairDeathValue> definitions
        = new System.Collections.Concurrent.ConcurrentDictionary<string, FairDeathValue>(StringComparer.Ordinal);
    private static readonly Func<string, FairDeathValue> describe = Describe;
    // "Resummon this minion" enchantments bind the host at use; every other row is a pure function of the effect.
    internal static bool HostBound(string effectId) => definitions.GetOrAdd(effectId, describe).Bodies < 0;
    internal static FairDeathValue For(SabberStoneCore.Model.Card effect, SabberStoneCore.Model.Card host)
    {
        // Resummons use the printed body, not buffs, damage, Battlecry or granted Deathrattles.
        var value = definitions.GetOrAdd(effect.Id, describe);
        return value.Bodies < 0 ? Body(host) : value;
    }
    private static int Number(string value)
    {
        switch (value.ToLowerInvariant()) { case "a": case "an": case "one": return 1; case "two": return 2; case "three": return 3; }
        int n; return int.TryParse(value, out n) ? Math.Min(7, n) : 1;
    }
    private static FairDeathValue Describe(string id)
    {
        var card = SabberStoneCore.Model.Cards.FromId(id);
        string text = System.Text.RegularExpressions.Regex.Replace(card.Text ?? "", "<[^>]+>|\\[x\\]", "")
            .Replace("\\n", " ").Replace("&", " ").Replace("#", "").Replace('_', ' ');
        text = System.Text.RegularExpressions.Regex.Replace(text, "\\s+", " ").Trim();
        int start = text.IndexOf("Deathrattle:", StringComparison.OrdinalIgnoreCase);
        if (start >= 0) text = text.Substring(start + "Deathrattle:".Length).Trim();
        if (text.Equals("Resummon this minion.", StringComparison.OrdinalIgnoreCase))
            return new FairDeathValue { Bodies = -1 }; // Cached template; For binds the public host definition.
        if (text.StartsWith("Summon", StringComparison.OrdinalIgnoreCase) && text.IndexOf("opponent", StringComparison.OrdinalIgnoreCase) >= 0)
            return new FairDeathValue { Other = -3 };
        // Recognise only simple standalone promises. Complex/conditional script text keeps the bounded fallback.
        var match = System.Text.RegularExpressions.Regex.Match(text,
            @"^Summon (a|an|one|two|three|[1-7]) random ([1-9])-Cost minions?\.$", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
        if (match.Success) {
            int n = Number(match.Groups[1].Value), cost = Number(match.Groups[2].Value);
            // shortcut: cost-sized vanilla body prior; use pool moments if random-summon decisions need finer pricing.
            return new FairDeathValue { Bodies = n, Attack = n * cost, Health = n * cost, Cost = n * cost };
        }
        match = System.Text.RegularExpressions.Regex.Match(text,
            @"^Summon (a|an|one|two|three|[1-7]) ([0-9]+)/([0-9]+) [^.]+\.$", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
        if (match.Success) {
            int n = Number(match.Groups[1].Value);
            var summon = card.Power?.DeathrattleTask as SabberStoneCore.Tasks.SimpleTasks.SummonTask;
            if (summon?.Card != null) {
                var body = Body(summon.Card); var result = new FairDeathValue();
                for (int i = 0; i < n; i++) result = result.Plus(body);
                return result;
            }
            return new FairDeathValue { Bodies = n, Attack = n * double.Parse(match.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture),
                Health = n * double.Parse(match.Groups[3].Value, System.Globalization.CultureInfo.InvariantCulture), Taunt = text.IndexOf("Taunt", StringComparison.OrdinalIgnoreCase) >= 0 ? n : 0 };
        }
        match = System.Text.RegularExpressions.Regex.Match(text, @"^Draw (a|one|two|three|[1-7]) cards?\.$", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
        if (match.Success) return new FairDeathValue { Cards = Number(match.Groups[1].Value) };
        match = System.Text.RegularExpressions.Regex.Match(text,
            @"^Your opponent draws (a|one|two|three|[1-7]) cards?\.$", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
        if (match.Success) return new FairDeathValue { OpponentCards = Number(match.Groups[1].Value) };
        // Known drawbacks must not get the generic positive retained-effect premium.
        if (id == "FP1_001" || id == "CORE_FP1_001") return new FairDeathValue { Other = -5 };
        if (id == "FP1_029" || id == "CORE_FP1_029") return new FairDeathValue { OpponentCards = 1 };
        // shortcut: opaque/conditional effects retain a modest prior, not a claim about a sampled outcome.
        return new FairDeathValue { Other = 3 };
    }
}

public sealed class FairPlayer
{
    public readonly int PlayerId, Mana, BaseMana, DeckCount;
    public readonly int MaxMana, Fatigue, Corpses;
    public readonly int CoinReplacement, JadeGolem;
    public readonly CardClass Class;
    public readonly PlayState PlayState;
    public readonly FairCard Hero, HeroPower, Weapon;
    public readonly IReadOnlyList<FairCard> Board, Hand, Locations, Auras, Quests, QuestEffects;
    public readonly IReadOnlyList<FairCard> PlayerEffects;
    public readonly IReadOnlyDictionary<GameTag, int> PublicTags;
    // own-deck-value: deck cards this search added or improved. Simulated identities only: a masked real card stays out.
    public readonly IReadOnlyList<FairCard> DeckAdded, DeckUpgraded;
    public readonly IReadOnlyList<string> PendingQuestRewards;
    // Entity -> publicly completed quest ID; never the hidden reward definition.
    public readonly IReadOnlyDictionary<int, string> OpaqueQuestRewards;
    internal FairPlayer(EngineController player, bool own = false, IReadOnlyDictionary<int, string> opaqueRewards = null,
        HashSet<int> deckRoot = null, int hiddenSecrets = 0, bool hideHand = false)
    {
        List<FairCard> added = null, upgraded = null;
        if (deckRoot != null
#if ENGINE_SOURCE
            && !player.DeckZone.IsCleanDeckObservation(deckRoot)
#endif
            )
        {
            for (int i = 0; i < player.DeckZone.Count; i++) {
#if ENGINE_SOURCE
                var c = player.DeckZone.ReadSlot(i);
#else
                var c = player.DeckZone[i];
#endif
                if (c is EngineUnknown) continue;
                if (!deckRoot.Contains(c.Id)) (added ??= new List<FairCard>()).Add(FairCard.For(c));
                else if (c.AppliedEnchantments?.Count > 0) (upgraded ??= new List<FairCard>()).Add(FairCard.For(c));
            }
#if ENGINE_SOURCE
            if (added == null && upgraded == null) player.DeckZone.CacheCleanDeckObservation(deckRoot);
#endif
        }
        DeckAdded = added == null ? NoCards : Array.AsReadOnly(added.ToArray());
        DeckUpgraded = upgraded == null ? NoCards : Array.AsReadOnly(upgraded.ToArray());
        Dictionary<int, string> handRewards = null;
        if (opaqueRewards != null && opaqueRewards.Count != 0)
            for (int i = 0; i < player.HandZone.Count; i++) {
#if ENGINE_SOURCE
                int id = player.HandZone.ReadSlot(i).Id;
#else
                int id = player.HandZone[i].Id;
#endif
                if (opaqueRewards.TryGetValue(id, out var reward))
                    (handRewards ?? (handRewards = new Dictionary<int, string>())).Add(id, reward);
            }
        OpaqueQuestRewards = handRewards == null ? NoRewards : new ReadOnlyDictionary<int, string>(handRewards);
        PlayerId = player.PlayerId; Mana = player.RemainingMana; BaseMana = player.BaseMana;
        int maxRes = player[GameTag.MAXRESOURCES];
        MaxMana = maxRes > 0 ? maxRes : 10;
        Fatigue = player[GameTag.FATIGUE];
        Corpses = player[GameTag.CORPSES];
#if ENGINE_SOURCE
        CoinReplacement = own ? player[PayloadRules.CoinReplacement] : 0;
        JadeGolem = player.JadeGolem;
#endif
        Class = player.BaseClass;
        OverloadOwed = player.OverloadOwed; OverloadLocked = player.OverloadLocked;
        // One pass over the secret zone, lists only on a hit: most players hold neither secrets nor quests.
        List<int> secretIds = null; List<FairCard> secretCards = null, quests = null;
        foreach (var c in player.SecretZone) {
            if (c.IsSecret) {
                (secretIds ?? (secretIds = new List<int>())).Add(c.Id);
                if (own) (secretCards ??= new List<FairCard>()).Add(FairCard.For(c));
            }
            // Quests are revealed on installation, including the opponent's quests and parallel components.
            if (c.Card.IsQuest) (quests ?? (quests = new List<FairCard>())).Add(new FairCard(c));
        }
        SecretEntityIds = secretIds == null ? NoIds : Array.AsReadOnly(secretIds.ToArray());
        SecretCount = SecretEntityIds.Count + hiddenSecrets;
        Secrets = secretCards == null ? NoCards : Array.AsReadOnly(secretCards.ToArray());
        Quests = quests == null ? NoCards : Array.AsReadOnly(quests.ToArray());
        List<FairCard> questEffects = null;
        var applied = player.AppliedEnchantments;
        if (applied != null)
            for (int i = 0; i < applied.Count; i++)
                if (QuestValue.IsPlayerEffect(applied[i].Card.Id)) (questEffects ?? (questEffects = new List<FairCard>())).Add(FairCard.For(applied[i]));
        QuestEffects = questEffects == null ? NoCards : Array.AsReadOnly(questEffects.ToArray());

        List<FairCard> playerEffects = null;
        AddPlayerEffects(applied, own, ref playerEffects);
        AddPlayerEffects(player.Hero?.AppliedEnchantments, own, ref playerEffects);
        PlayerEffects = playerEffects == null ? NoCards : Array.AsReadOnly(playerEffects.ToArray());

        PublicTags = SnapshotPublicTags(player);
#if ENGINE_SOURCE
        // 两个视角共用控制者的快照。硬币私选只对本人开放，公开打出的硬币由事件记录。
        if (!own && PublicTags.ContainsKey(PayloadRules.CoinReplacement))
            PublicTags = new FairTags(PublicTags.Where(t => t.Key != PayloadRules.CoinReplacement), 0, 0, false);
        // A full hand defers a publicly specified payout. Read only its public creator link, never queued card data.
        if (player.PendingQuestRewards.Count == 0) PendingQuestRewards = Array.Empty<string>();
        else {
            var publicQuests = player.SecretZone.Cast<IPlayable>().Concat(player.GraveyardZone)
                .Where(c => c.Card.IsQuest).ToDictionary(c => c.Id, c => QuestValue.For(c.Card.Id));
            PendingQuestRewards = Array.AsReadOnly(player.PendingQuestRewards.Select(r => {
                QuestValue.Recipe recipe; return publicQuests.TryGetValue(r.CreatorId, out recipe) ? recipe?.Reward : null;
            }).Where(id => id != null).ToArray());
        }
#else
        PendingQuestRewards = new string[0];
#endif
        DeckCount = player.DeckZone.Count; PlayState = player.PlayState;
        Hero = FairCard.For(player.Hero);
#if ENGINE_SOURCE
        var power = player.Hero.ReadHeroPower();
        HeroPower = FairCard.For(power.Game == player.Game || SabberStoneCore.Actions.CostRules.CanReadBorrowedHandCost(player, power)
            ? power : player.Hero.HeroPower);
#else
        HeroPower = FairCard.For(player.Hero.HeroPower);
#endif
        Weapon = player.Hero.Weapon == null ? null : FairCard.For(player.Hero.Weapon);
        Board = Snapshot(player.BoardZone);
        // The count-only view preserves hand size without inspecting hidden definitions.
        Hand = hideHand ? Array.AsReadOnly(new FairCard[player.HandZone.Count]) :
#if ENGINE_SOURCE
            (!own ? FairCard.MaskedHand(player.HandZone) : null) ??
#endif
            Snapshot(player.HandZone);
#if ENGINE_SOURCE
        var locations = player.BoardZone.GetLocations();
        Locations = SnapshotList(locations);
        Auras = SnapshotList(player.SecretZone.Auras);
#else
        Locations = NoCards;
        Auras = NoCards;
#endif
    }

    internal static FairTags SnapshotPublicTags(EngineController player)
    {
#if ENGINE_SOURCE
        if (player.NativeTags is EntityData data)
        {
            if (data.CachedFairTags is FairTags cached) return cached;
            Span<KeyValuePair<GameTag, int>> publicTags = data.Count <= 128
                ? stackalloc KeyValuePair<GameTag, int>[data.Count]
                : new KeyValuePair<GameTag, int>[data.Count];
            int count = 0;
            foreach (var pair in data)
                if (pair.Value != 0 && IsPublicCounterTag(pair.Key))
                    publicTags[count++] = pair;
            var snapshot = count == 0 ? FairTags.Empty : FairTags.FromPublicTags(publicTags.Slice(0, count));
            data.CachedFairTags = snapshot;
            return snapshot;
        }
#endif
        List<KeyValuePair<GameTag, int>> matched = null;
        foreach (var pair in player.NativeTags)
            if (pair.Value != 0 && IsPublicCounterTag(pair.Key))
                (matched ??= new List<KeyValuePair<GameTag, int>>()).Add(pair);
        return matched == null ? FairTags.Empty : new FairTags(matched, 0, 0, false);
    }
    // Shared empties: immutable, and most snapshots have no secrets, quests, locations or auras.
    private static readonly IReadOnlyList<FairCard> NoCards = Array.Empty<FairCard>();
    private static readonly IReadOnlyList<int> NoIds = Array.Empty<int>();
    private static readonly IReadOnlyDictionary<int, string> NoRewards = new ReadOnlyDictionary<int, string>(new Dictionary<int, string>());


    private static void AddPlayerEffects(List<Enchantment> enchantments, bool own, ref List<FairCard> effects)
    {
        if (enchantments == null) return;
        foreach (IPlayable e in enchantments)
            if (!(e is EngineUnknown) && !string.IsNullOrEmpty(e?.Card?.Id) && (own || !FairCard.IsHandBinding(e.Card.Id)))
                (effects ?? (effects = new List<FairCard>())).Add(FairCard.For(e));
    }

    private static bool IsPublicCounterTag(GameTag tag)
    {
#if ENGINE_SOURCE
        if (tag == SabberStoneCore.Actions.HeraldRules.Progress
            || tag == SabberStoneCore.Actions.HeraldRules.Profile
            || tag == GameTag.IMBUE
            || tag == GameTag.CORPSES_SPENT_THIS_GAME
            || tag == (GameTag)4806
            || tag == SabberStoneCore.Actions.PayloadRules.CoinReplacement)
            return true;
#endif
        // 代理号取决于暗牌的实体分配。保留 switch 派生词表中的旧槽位，避免重排模型输入。
        if (tag == GameTag.PROXY_CTHUN) return false;
        if ((int)tag >= 1000) return false;
        switch (tag) {
            case GameTag.ENTITY_ID:
            case GameTag.PLAYER_ID:
            case GameTag.TEAM_ID:
            case GameTag.CONTROLLER:
            case GameTag.ZONE:
            case GameTag.CARDTYPE:
            case GameTag.PLAYSTATE:
            case GameTag.MULLIGAN_STATE:
            case GameTag.HERO_ENTITY:
            case GameTag.HERO_POWER:
            case GameTag.FIRST_PLAYER:
            case GameTag.CURRENT_PLAYER:
            case GameTag.STARTHANDSIZE:
            case GameTag.MAXHANDSIZE:
            case GameTag.TIMEOUT:
            case GameTag.TURN:
            case GameTag.STEP:
            case GameTag.NEXT_STEP:
            case GameTag.RESOURCES:
            case GameTag.RESOURCES_USED:
            case GameTag.TEMP_RESOURCES:
            case GameTag.MAXRESOURCES:
            case GameTag.OVERLOAD_OWED:
            case GameTag.OVERLOAD_LOCKED:
            case GameTag.FATIGUE:
            case GameTag.CORPSES:
            case GameTag.NUM_TURNS_LEFT:
            case GameTag.NUM_TURNS_IN_PLAY:
            case GameTag.NUM_CARDS_DRAWN_THIS_TURN:
            case GameTag.NUM_CARDS_PLAYED_THIS_TURN:
            case GameTag.NUM_MINIONS_PLAYED_THIS_TURN:
            case GameTag.NUM_OPTIONS_PLAYED_THIS_TURN:
            case GameTag.COMBO_ACTIVE:
            case GameTag.COMBO:
            case GameTag.LAST_CARD_PLAYED:
            case GameTag.LAST_AFFECTED_BY:
            case GameTag.CANT_DRAW:
            case GameTag.CANT_PLAY:
            case GameTag.JUST_PLAYED:
            case GameTag.REVEALED:
            case GameTag.TAG_LAST_KNOWN_COST_IN_HAND:
                return false;
            default:
                return true;
        }
    }

    private static IReadOnlyList<FairCard> Snapshot<T>(SabberStoneCore.Model.Zones.Zone<T> zone) where T : IPlayable
    {
        int count = zone.Count;
        if (count == 0) return NoCards;
#if ENGINE_SOURCE
        var previous = zone.ObservationSnapshot as ReadOnlyCollection<FairCard>;
        FairCard[] cards = previous?.Count == count ? null : new FairCard[count];
#else
        var cards = new FairCard[count];
#endif
        for (int i = 0; i < count; i++)
        {
#if ENGINE_SOURCE
            var card = FairCard.For(zone is SabberStoneCore.Model.Zones.HandZone hand
                ? hand.ReadObservationSlot(i) : zone.ReadSlot(i));
            if (cards == null)
            {
                if (ReferenceEquals(card, previous[i])) continue;
                cards = new FairCard[count];
                for (int j = 0; j < i; j++) cards[j] = previous[j];
            }
            cards[i] = card;
#else
            cards[i] = FairCard.For(zone[i]);
#endif
        }
#if ENGINE_SOURCE
        if (cards == null) return previous;
        var snapshot = Array.AsReadOnly(cards);
        zone.ObservationSnapshot = snapshot;
        return snapshot;
#else
        return cards;
#endif
    }
    private static IReadOnlyList<FairCard> SnapshotList<T>(IReadOnlyList<T> source) where T : IPlayable
    {
        if (source.Count == 0) return NoCards;
        var cards = new FairCard[source.Count];
        for (int i = 0; i < cards.Length; i++) cards[i] = FairCard.For(source[i]);
        return cards;
    }

    public readonly int OverloadOwed, OverloadLocked;
    public readonly int SecretCount;
    public readonly IReadOnlyList<FairCard> Secrets;
    public readonly IReadOnlyList<int> SecretEntityIds;
}

// Sorted arrays in place of SortedDictionary + ReadOnlyDictionary: same order and lookups, far fewer objects per snapshot card, no enum boxing on Mono.
internal sealed class FairTags : IReadOnlyDictionary<GameTag, int>
{
    internal long EndpointInternStamp;
    private readonly int[] keys, values;
    internal static readonly FairTags Empty = new FairTags(Array.Empty<KeyValuePair<GameTag, int>>(), 0, 0, false);
    internal int[] RawKeys => keys;
    internal int[] RawValues => values;
    public int Count { get; }
#if ENGINE_SOURCE
    internal static FairTags FromPublicTags(ReadOnlySpan<KeyValuePair<GameTag, int>> tags)
    {
        var keys = new int[tags.Length];
        var values = new int[tags.Length];
        for (int i = 0; i < tags.Length; i++)
        {
            keys[i] = (int)tags[i].Key;
            values[i] = tags[i].Value;
        }
        Array.Sort(keys, values);
        return new FairTags(keys, values);
    }

    private FairTags(int[] keys, int[] values)
    {
        this.keys = keys;
        this.values = values;
        Count = keys.Length;
    }
#endif
    internal static FairTags For(IPlayable card)
    {
        var tags = card.NativeTags;
        if (tags.Count == 0) return Empty;
#if ENGINE_SOURCE
        if (tags is EntityData data)
        {
            if (data.CachedFairTags is FairTags cached) return cached;
            var created = new FairTags(tags, 0, 0, false);
            data.CachedFairTags = created;
            return created;
        }
#endif
        return new FairTags(tags, 0, 0, false);
    }
    internal FairTags(IEnumerable<KeyValuePair<GameTag, int>> native, int progress, int total, bool quest)
    {
#if ENGINE_SOURCE
        if (!quest && native is EntityData cached)
        {
            Count = cached.GetSortedTagPairs(out keys, out values);
            return;
        }
#endif
        int extra = quest ? 2 : 0;
        int size = native is ICollection<KeyValuePair<GameTag, int>> collection ? collection.Count + extra : 8;
        var k = size == 0 ? Array.Empty<int>() : new int[size];
        var v = size == 0 ? Array.Empty<int>() : new int[size];
        int n = 0;
#if ENGINE_SOURCE
        if (native is EntityData data) n = data.CopyTagPairs(k, v);
        else
#endif
            foreach (var pair in native) {
                if (n + extra >= k.Length) { Array.Resize(ref k, Math.Max(8, k.Length * 2)); Array.Resize(ref v, k.Length); }
                k[n] = (int)pair.Key; v[n++] = pair.Value;
            }
        if (quest) {
            SetQuestTag(GameTag.QUEST_PROGRESS, progress);
            SetQuestTag(GameTag.QUEST_PROGRESS_TOTAL, total);
        }
        Array.Sort(k, v, 0, n);
        keys = k; values = v; Count = n;

        void SetQuestTag(GameTag tag, int value)
        {
            int at = Array.IndexOf(k, (int)tag, 0, n);
            if (at >= 0) v[at] = value;
            else { k[n] = (int)tag; v[n++] = value; }
        }
    }
    public bool TryGetValue(GameTag key, out int value)
    {
        int at = Array.BinarySearch(keys, 0, Count, (int)key);
        value = at >= 0 ? values[at] : 0; return at >= 0;
    }
    public bool ContainsKey(GameTag key) => Array.BinarySearch(keys, 0, Count, (int)key) >= 0;
    public int this[GameTag key] => TryGetValue(key, out int value) ? value : throw new KeyNotFoundException();
    public IEnumerable<GameTag> Keys { get { for (int i = 0; i < Count; i++) yield return (GameTag)keys[i]; } }
    public IEnumerable<int> Values { get { for (int i = 0; i < Count; i++) yield return values[i]; } }
    public IEnumerator<KeyValuePair<GameTag, int>> GetEnumerator() { for (int i = 0; i < Count; i++) yield return new KeyValuePair<GameTag, int>((GameTag)keys[i], values[i]); }
    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}
public sealed class FairFacts
{
    public readonly int Turn, CurrentPlayerId, DistinctFriendlyCharactersDamagedThisTurn, OpponentSecretCount;
    public readonly bool HealingDoesDamage;
    public readonly FairPlayer Own, Opponent;
    public readonly IReadOnlyDictionary<string, int> OwnDeckKnowledge;
    private readonly List<FairCard> boundHand;
    internal bool IsBoundHand(FairCard card) => boundHand?.Contains(card) == true;
    // Derived public bounds belong to this immutable snapshot, including the reversed reply perspective.
    internal long? OwnThreatBound, OpponentThreatBound;
    internal FairFacts(EngineGame game, EngineController owner, int opponentSecrets, IReadOnlyDictionary<string, int> ownDeck,
        IReadOnlyDictionary<int, string> opaqueRewards = null, Dictionary<int, HashSet<int>> deckRoots = null,
        int hiddenOpponentSecrets = 0, bool hideOpponentHand = false)
    {
        Turn = game.Turn; CurrentPlayerId = game.CurrentPlayer.PlayerId;
        HashSet<int> ownRoot = null, opponentRoot = null;
        if (deckRoots != null) { deckRoots.TryGetValue(owner.PlayerId, out ownRoot); deckRoots.TryGetValue(owner.Opponent.PlayerId, out opponentRoot); }
        Own = new FairPlayer(owner, true, opaqueRewards, ownRoot);
        Opponent = new FairPlayer(owner.Opponent, false, opaqueRewards, opponentRoot, hiddenOpponentSecrets, hideOpponentHand);
        OpponentSecretCount = opponentSecrets; OwnDeckKnowledge = ownDeck;
        HealingDoesDamage = owner.ControllerAuraEffects[GameTag.HEALING_DOES_DAMAGE] != 0;
#if ENGINE_SOURCE
        if (owner.AppliedEnchantments is { } effects)
            for (int i = 0; i < effects.Count; i++)
            {
                var effect = effects[i];
                string id = effect.Card.Id;
                if (id == "CATA_301e") HealingDoesDamage = true;
                // 这些联动记在玩家身上，手牌自身的数值和标签仍可完全相同。
                int first, second = 0;
                if (FairCard.IsHandBinding(id))
                {
                    first = effect.ScriptTag1;
                    if (id == "BE_EVENT_103e") second = effect.ScriptTag2;
                }
                else if ((id == "TLC_515e" || id == "TLC_464e") && effect[DiscoverRealRules.Pending] == 0
                    && effect[DiscoverRealRules.WatchedTurn] == Turn && effect[DiscoverRealRules.WatchedDefinition] != 0)
                    first = effect[DiscoverRealRules.WatchedEntity];
                else if (id == "TLC_824e")
                    first = PayloadRules.Entries(effect, 1).SingleOrDefault()?[PayloadRules.Value] ?? 0;
                else continue;
                for (int j = 0; j < Own.Hand.Count; j++)
                {
                    var card = Own.Hand[j];
                    if (card.EntityId != 0 && (card.EntityId == first || card.EntityId == second))
                        (boundHand ??= new List<FairCard>()).Add(card);
                }
            }
        DistinctFriendlyCharactersDamagedThisTurn = game.HistoryFacts.DistinctCharactersDamagedThisTurn(owner.Id);
#endif
    }
}

public sealed class BotAction : IEquatable<BotAction>
{
    public readonly PlayerTaskType Type;
    public readonly int Source, Target, ChooseOne, Position;
    private readonly string choices;
    internal string ChoicesText => choices;
    private BotAction(PlayerTask task)
    {
        Type = task.PlayerTaskType;
        Source = TaskSource(task);
        Target = TaskTarget(task);
        ChooseOne = task.ChooseOne;
        Position = (task as PlayCardTask)?.ZonePosition ?? -1;
        choices = task is ChooseTask pick ? string.Join(",", pick.Choices) : "";
    }
    internal static int TaskSource(PlayerTask task) => task.Source?.Id ??
        (task.PlayerTaskType == PlayerTaskType.HERO_POWER ? task.Controller.Hero.HeroPower.Id
            : task.PlayerTaskType == PlayerTaskType.HERO_ATTACK ? task.Controller.Hero.Id : 0);
    internal static int TaskTarget(PlayerTask task) =>
#if ENGINE_SOURCE
        task.ActionTarget?.Id ?? 0;
#else
        task.Target?.Id ?? 0;
#endif
    public static BotAction From(PlayerTask task) => new BotAction(task);
    internal static string TaskText(PlayerTask task) =>
        $"{task.PlayerTaskType}:{TaskSource(task)}:{TaskTarget(task)}:{task.ChooseOne}:{(task as PlayCardTask)?.ZonePosition ?? -1}:{(task is ChooseTask pick ? string.Join(",", pick.Choices) : "")}";
    public PlayerTask Resolve(IEnumerable<PlayerTask> legal) => legal.Single(Matches);
    internal bool Matches(PlayerTask task) => Type == task.PlayerTaskType && Source == TaskSource(task)
        && Target == TaskTarget(task) && ChooseOne == task.ChooseOne
        && Position == ((task as PlayCardTask)?.ZonePosition ?? -1)
        && choices == (task is ChooseTask pick ? string.Join(",", pick.Choices) : "");
    public bool Equals(BotAction other) => other != null && Type == other.Type && Source == other.Source
        && Target == other.Target && ChooseOne == other.ChooseOne && Position == other.Position && choices == other.choices;
    public override bool Equals(object obj) => Equals(obj as BotAction);
    public string WithoutPosition => $"{Type}:{Source}:{Target}:{ChooseOne}:{choices}";
    internal int FamilyHash()
    {
        unchecked {
            int hash = (int)Type;
            hash = hash * 397 ^ Source;
            hash = hash * 397 ^ Target;
            hash = hash * 397 ^ ChooseOne;
            return hash * 397 ^ choices.GetHashCode();
        }
    }
    public override int GetHashCode() { unchecked { return FamilyHash() * 397 ^ Position; } }
    public override string ToString() => $"{Type}:{Source}:{Target}:{ChooseOne}:{Position}:{choices}";
}

// A fair view fails closed on hidden history. Debug engines wrap task failures in TaskException, so search
// boundaries must recognise the private-history cause anywhere in the chain (live 2026-10-26: EDR_251).
internal static class FairHistory
{
    internal static bool IsPrivate(Exception error)
    {
        for (var e = error; e != null; e = e.InnerException)
            if (e is NotSupportedException && e.Message.StartsWith("Private historical ", StringComparison.Ordinal)) return true;
        return false;
    }
    internal static string PrivateCause(Exception error)
    {
        for (var e = error; e != null; e = e.InnerException)
            if (e is NotSupportedException && e.Message.StartsWith("Private historical ", StringComparison.Ordinal)) return e.Message;
        return error.Message;
    }
}
internal sealed class PrivateDiscardTally
{
    private int applied, discarded; private string first;
    internal int Applied => Volatile.Read(ref applied);
    internal int Discarded => Volatile.Read(ref discarded);
    internal string First => first;
    private int reported;
    internal bool TryReport() => Interlocked.Exchange(ref reported, 1) == 0;
    internal void Apply() => Interlocked.Increment(ref applied);
    internal void Discard(Exception error)
    {
        if (Interlocked.Increment(ref discarded) == 1) first = FairHistory.PrivateCause(error);
    }
}
// The planner gets this sealed view, never an authoritative EngineGame or a foreign PlayerTask.
public sealed class FairBotState
{
    // Only effects created by this player's known cards can add their identity to a fair search key.
    // 旧版 carried-reuse 仅覆盖本方手牌和场面，沿用同一可见性判断。
    internal string OwnCarriedKey()
    {
#if ENGINE_SOURCE
        var bot = Bot;
        var b = new System.Text.StringBuilder();
        foreach (var host in bot.HandZone.Cast<IPlayable>().Concat(bot.BoardZone.Slots)) {
            var payload = FairCard.SharedComponent(game, host, owner);
            if (payload != null) b.Append(host.Id).Append('=').Append(payload.Card.Id).Append(',');
        }
        return b.ToString();
#else
        return "";
#endif
    }
    internal string OwnVisibleEffectsKey()
    {
#if ENGINE_SOURCE
        var bot = Bot;
        List<string> effects = null;
        AddPlayer(bot);
        AddPlayer(bot.Opponent);
        AddZone(bot.HandZone, components: true);
        AddZone(bot.SecretZone);
        foreach (var aura in bot.SecretZone.Auras) AddComponent(aura);
        AddComponent(bot.Hero.Weapon);
        if (effects == null) return "";
        effects.Sort(StringComparer.Ordinal);
        return string.Join(",", effects);

        void AddPlayer(EngineController player)
        {
            Add(player);
            Add(player.Hero);
            Add(player.Hero.ReadHeroPower());
            Add(player.Hero.Weapon);
            if (player.BoardZone.HasLocations) {
                var slots = player.BoardZone.Slots;
                for (int i = 0; i < slots.Count; i++) { Add(slots[i]); AddComponent(slots[i]); }
            } else AddZone(player.BoardZone, components: true);
            AddZone(player.GraveyardZone);
        }
        void AddZone<T>(SabberStoneCore.Model.Zones.Zone<T> zone, bool components = false) where T : IPlayable
        {
            for (int i = 0; i < zone.Count; i++) {
                var card = zone.ReadSlot(i);
                if (components) AddComponent(card);
                if (card.AppliedEnchantments?.Count > 0) Add(zone[i]);
            }
        }
        void AddComponent(IPlayable host)
        {
            var stored = FairCard.SharedComponent(game, host, owner);
            if (stored != null) (effects ??= new List<string>()).Add(host.Id + "=" + stored.Card.Id);
        }
        void Add(IEntity host)
        {
            var enchantments = host?.AppliedEnchantments;
            if (enchantments == null || enchantments.Count == 0 || host is EngineUnknown) return;
            for (int i = 0; i < enchantments.Count; i++) {
                var effect = enchantments[i];
                if (host == bot && FairCard.IsHandBinding(effect.Card.Id)) {
                    var slots = FairCard.For(effect).HandBindingSlots(Facts.Own.Hand);
                    (effects ??= new List<string>()).Add(effect.Card.Id + "@" + slots.First + ":" + slots.Second);
                }
                var creator = effect.Creator;
                if (creator == null || creator is EngineUnknown || creator.Controller.PlayerId != owner) continue;
                var zone = creator.Zone?.Type;
                if (zone != EngineZone.PLAY && zone != EngineZone.GRAVEYARD && zone != EngineZone.HAND) continue;
                (effects ?? (effects = new List<string>())).Add(host.Id + ":" + effect.Card.Id + ":" + creator.Id);
            }
        }
#else
        return "";
#endif
    }
    internal Action<string> FaultReporter;
    // Shared by every state of one decision: how many simulated actions applied, and how many a fair view discarded as private history.
    private PrivateDiscardTally discards;
    // A decision whose every simulated action was discarded as private history has not been searched at all; say so (#81).
    internal void ReportAllDiscarded()
    {
        if (discards != null && discards.Discarded > 0 && discards.Applied == 0 && discards.TryReport())
            FaultReporter?.Invoke("private-history-all-discarded discarded=" + discards.Discarded + " error=" + discards.First);
    }
    // Card.HistoryDisplay targets that render a stored card's identity in its host's text.
    private static readonly GameTag[] DisplayTags = { GameTag.TAG_SCRIPT_DATA_NUM_1, GameTag.TAG_SCRIPT_DATA_NUM_2, (GameTag)2921 }; // 2921 = TAG_SCRIPT_DATA_NUM_6 (absent from the vendor engine DLL)
    internal void ReportFault(SimulationFailureException error) =>
        FaultReporter?.Invoke("simulation-fault action=" + error.Action + " error=" + error.InnerException);
    private FairBotState InheritReporter(FairBotState state)
    {
        state.FaultReporter = FaultReporter;
        state.discards = discards;
        state.fallbackEvaluator = fallbackEvaluator;
        state.deckRoots = deckRoots;
#if ENGINE_SOURCE
        if (retry != null && state.RewindKeep != null)
        {
            var prior = retry.Before?.ForkForSearch(FaultReporter);
            state.retry = new Retry { Action = retry.Action, Attempt = retry.Attempt, Before = prior };
        }
#endif
        if (opaqueQuestRewards.Count != 0)
            state.opaqueQuestRewards = opaqueQuestRewards.Where(p => state.game.IdEntityDic.TryGetValue(p.Key, out var card)
                && card.Zone?.Type == EngineZone.HAND).ToDictionary(p => p.Key, p => p.Value);
        return state;
    }
    private static readonly IReadOnlyDictionary<int, string> emptyQuestRewards = new Dictionary<int, string>();
    private IReadOnlyDictionary<int, string> opaqueQuestRewards = emptyQuestRewards;
    // own-deck-value: each player's deck slots, by PlayerId, when the root view was built. Reply views keep them across the owner flip.
    private Dictionary<int, HashSet<int>> deckRoots;
    private IStateEvaluator fallbackEvaluator;
    // The search-free policies (BoundedFallbackJob, FastFinish) value a state here, so a clock cut plays by the same rules as the search.
    internal bool FallbackUsesEvaluator => fallbackEvaluator != null;
    internal double FallbackValue(bool zeroDoomed = false) => fallbackEvaluator != null ? fallbackEvaluator.Evaluate(Facts) : Evaluate(zeroDoomed);
    private EngineGame game;
    internal EngineGame FingerprintGame => game;
#if ENGINE_SOURCE
    internal HistoryFacts SharedHistoryPrefix { get; private set; }
#endif
    internal int CurrentPlayerId => game.CurrentPlayer.PlayerId;
    internal PlayState OwnPlayState => Bot.PlayState;
    private readonly int owner;
    private readonly DeckStyle style;
    private readonly int opponentSecretCount;
    private readonly int[] opponentSecretSlots;
    private readonly IReadOnlyDictionary<string, int> ownDeckKnowledge;
#if ENGINE_SOURCE
    // 仅在同一次决策重采时保留。走子、交接座位后不能沿用旧的可选目标。
    private Dictionary<int, int[]> shownTaughtTargets;
#endif
    internal bool OwnDeckKnowledgeIsSorted => ownDeckKnowledge.Count <= 1 || ownDeckKnowledge is SortedOwnDeckKnowledge;

    private sealed class SortedOwnDeckKnowledge : IReadOnlyDictionary<string, int>
    {
        private readonly KeyValuePair<string, int>[] entries;
        private volatile SortedOwnDeckKnowledge lastDeparture;
        private readonly string departedCard;
#if ENGINE_SOURCE
        internal readonly int[] Encoding;
#endif
        internal SortedOwnDeckKnowledge(IEnumerable<KeyValuePair<string, int>> deck)
            : this(deck.OrderBy(pair => pair.Key, StringComparer.Ordinal).ToArray()) { }

        private SortedOwnDeckKnowledge(KeyValuePair<string, int>[] entries, int[] encoding = null, string departedCard = null)
        {
            this.entries = entries;
            this.departedCard = departedCard;
#if ENGINE_SOURCE
            Encoding = encoding ?? new int[entries.Length * 2];
            if (encoding != null) return;
            int i = 0;
            foreach (var pair in entries)
            {
                Encoding[i++] = Card.InternCardId(pair.Key);
                Encoding[i++] = pair.Value;
            }
#endif
        }

        public int Count => entries.Length;
        public IEnumerable<string> Keys => entries.Select(pair => pair.Key);
        public IEnumerable<int> Values => entries.Select(pair => pair.Value);
        public int this[string key] => TryGetValue(key, out int value) ? value : throw new KeyNotFoundException();
        public bool ContainsKey(string key) => Find(key) >= 0;
        public bool TryGetValue(string key, out int value)
        {
            int index = Find(key);
            value = index >= 0 ? entries[index].Value : 0;
            return index >= 0;
        }
        public IEnumerator<KeyValuePair<string, int>> GetEnumerator() =>
            ((IEnumerable<KeyValuePair<string, int>>)entries).GetEnumerator();
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();

        private int Find(string key)
        {
            int low = 0, high = entries.Length - 1;
            while (low <= high)
            {
                int middle = (low + high) >> 1;
                int order = string.CompareOrdinal(entries[middle].Key, key);
                if (order == 0) return middle;
                if (order < 0) low = middle + 1;
                else high = middle - 1;
            }
            return -1;
        }

        internal SortedOwnDeckKnowledge Departed(string definition)
        {
            var cached = lastDeparture;
            if (cached != null && cached.departedCard == definition) return cached;
            int index = Find(definition);
            if (index < 0) return this;
            int count = entries[index].Value;
            bool remove = count == 1;
            var updated = new KeyValuePair<string, int>[entries.Length - (remove ? 1 : 0)];
            Array.Copy(entries, updated, index);
            int suffix = index;
            if (!remove) updated[suffix++] = new KeyValuePair<string, int>(entries[index].Key, count - 1);
            Array.Copy(entries, index + 1, updated, suffix, entries.Length - index - 1);
#if ENGINE_SOURCE
            var encoding = new int[updated.Length * 2];
            if (!remove)
            {
                Encoding.CopyTo(encoding, 0);
                encoding[index * 2 + 1] = count - 1;
            }
            else
            {
                Array.Copy(Encoding, encoding, index * 2);
                Array.Copy(Encoding, (index + 1) * 2, encoding, index * 2, (updated.Length - index) * 2);
            }
            return lastDeparture = new SortedOwnDeckKnowledge(updated, encoding, definition);
#else
            return lastDeparture = new SortedOwnDeckKnowledge(updated, departedCard: definition);
#endif
        }

        internal void AppendTo(System.Text.StringBuilder builder)
        {
            foreach (var pair in entries) builder.Append('|').Append(pair.Key).Append('=').Append(pair.Value);
        }
    }

#if ENGINE_SOURCE
    internal int[] OwnDeckEncoding => (ownDeckKnowledge as SortedOwnDeckKnowledge)?.Encoding;
#endif

    internal void AppendOwnDeckKnowledge(System.Text.StringBuilder builder)
    {
        if (ownDeckKnowledge is SortedOwnDeckKnowledge sorted) sorted.AppendTo(builder);
        else
            foreach (var pair in OwnDeckKnowledgeIsSorted ? ownDeckKnowledge :
                (IEnumerable<KeyValuePair<string, int>>)ownDeckKnowledge.OrderBy(pair => pair.Key, StringComparer.Ordinal))
                builder.Append('|').Append(pair.Key).Append('=').Append(pair.Value);
    }
    private readonly bool materializeOwnDeckTriggers;
    internal BotAction RewindKeep { get; }
#if ENGINE_SOURCE
    private sealed class Retry
    {
        internal BotAction Action;
        internal RewindTransaction Attempt;
        internal FairBotState Before;
    }
    private Retry retry;
    private bool waitingForRewind;
#endif
    private EngineController Bot => game.Player1.PlayerId == owner ? game.Player1 : game.Player2;
    private FairBotState(EngineGame game, int owner, DeckStyle style, BotAction rewindKeep = null,
        int opponentSecretCount = 0, IReadOnlyDictionary<string, int> ownDeckKnowledge = null, bool materializeOwnDeckTriggers = false,
        int[] opponentSecretSlots = null)
    {
        this.game = game; this.owner = owner; this.style = style; RewindKeep = rewindKeep;
        this.opponentSecretCount = opponentSecretCount;
        this.opponentSecretSlots = opponentSecretSlots ?? Array.Empty<int>();
        this.materializeOwnDeckTriggers = materializeOwnDeckTriggers;
        this.ownDeckKnowledge = ownDeckKnowledge ?? new ReadOnlyDictionary<string, int>(new Dictionary<string, int>(StringComparer.Ordinal));
    }
    public static FairBotState Create(EngineGame source, int owner, int artificialSeed, DeckStyle style, FairOptions options = null)
    {
        var state = CreateCore(source, owner, artificialSeed, style, options, false);
#if ENGINE_SOURCE
        if (state.RewindKeep != null)
        {
            var offer = source.Rewind;
            var answer = ChooseTask.Pick(source.ControllerById(offer.ControllerId), offer.RewindEntityId);
            var attempt = offer.Clone();
            attempt.Baseline = null;
            // 两个分支各用自己的公开状态。搜索树不能保留实局、快照字节或实局随机数。
            FairBotState before = null;
            if (!attempt.KeepBoth)
            {
                var baseline = EngineGame.LoadRewindBaseline(offer.Baseline, source.OfflinePools, strictEvidence: false);
                before = CreateCore(baseline, owner, artificialSeed, style, options?.BeforeRewind(), false);
            }
            state.retry = new Retry { Action = BotAction.From(answer), Attempt = attempt, Before = before };
        }
        else if (source.Rewind?.Stage == RewindStage.Offered) state.waitingForRewind = true;
#endif
        return state;
    }
    // The caller has already projected and sampled this game. Keep that hypothesis fixed for lethal search.
    internal static FairBotState FromSampledWorld(EngineGame game, int owner, DeckStyle style) =>
        new FairBotState(game, owner, style);
    // Bound the optional public-hand reconstruction, never the ability to make a move.
    // These are work bounds for the root-state scans, not a deadline. Past 8,192 history facts or 65,536 packet entries
    // the opponent-hand reconstruction is skipped (the hand stays unknown); past 8,192 facts the Secret-coverage check
    // also reports "incomplete" instead of certifying anything. The bot keeps searching and moving either way.
    internal const int RootHistoryLimit = 8192;
    internal const int RootPacketHistoryLimit = 65536;
#if ENGINE_SOURCE
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<EngineGame, object> historyLimitLogged
        = new System.Runtime.CompilerServices.ConditionalWeakTable<EngineGame, object>();
    internal static Action<string> HistoryLimitLog = message => Console.Error.WriteLine(message);
#endif
    internal sealed class FairWorldTemplate
    {
        private readonly Func<int, FairBotState> instantiate;
        internal FairWorldTemplate(Func<int, FairBotState> instantiate) { this.instantiate = instantiate; }
        internal FairBotState Instantiate(int artificialSeed)
        {
            using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.Instantiate);
            return instantiate(artificialSeed);
        }
#if ENGINE_SOURCE
        // 先按原种子完成牌库和代理绑定。同一决策的各候选仍共享同一条效果随机序列。
        internal FairWorldTemplate AfterChoices(int answered) => new(seed =>
        {
            var root = instantiate(seed);
            root.game.SetRandomSeed(((long)answered << 32) | unchecked((uint)seed));
            return root;
        });
#endif
    }

    internal static FairWorldTemplate CreateTemplate(EngineGame source, int owner, DeckStyle style, FairOptions options)
    {
        using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.CreateTemplate);
        var chooser = source.Player1.PlayerId == owner ? source.Player1 : source.Player2;
#if ENGINE_SOURCE
        if (chooser.Choice?.ChoiceAction != ChoiceAction.REWIND && source.Rewind?.Stage != SabberStoneCore.Model.Rewind.RewindStage.Offered)
        {
            bool illusion = false;
            for (int id = 0; id < source.IdEntityDic.Capacity; id++)
                if (source.IdEntityDic.At(id) is IPlayable actor && SabberStoneCore.Actions.PayloadRules.IsStored(actor)
                    && actor[SabberStoneCore.Actions.PayloadRules.Key] == SabberStoneCore.Actions.NativeTailRules.IllusionKey)
                { illusion = true; break; }
            if (!illusion) return new FairWorldTemplate(PrepareWorld(source, owner, 0, style, options, exact: false, template: true));
        }
#endif
        return new FairWorldTemplate(seed => Create(source, owner, seed, style, options));
    }

    private static FairBotState CreateCore(EngineGame source, int owner, int artificialSeed, DeckStyle style, FairOptions options, bool exact)
        => PrepareWorld(source, owner, artificialSeed, style, options, exact, template: false)(artificialSeed);

    private static Func<int, FairBotState> PrepareWorld(EngineGame source, int owner, int artificialSeed, DeckStyle style,
        FairOptions options, bool exact, bool template)
    {
#if ENGINE_SOURCE
        bool reconstructHand = source.HistoryFacts.RecordCount <= RootHistoryLimit
            && (source.PowerHistory?.Full.Count ?? 0) <= RootPacketHistoryLimit;
        if (!exact && !reconstructHand) lock (historyLimitLogged) {
            if (!historyLimitLogged.TryGetValue(source, out _)) {
                historyLimitLogged.Add(source, new object());
                HistoryLimitLog?.Invoke("fair-hand-knowledge-limit facts=" + source.HistoryFacts.RecordCount
                    + " packets=" + (source.PowerHistory?.Full.Count ?? 0) + "; opponent hand reconstruction skipped");
            }
        }
#endif
        BotAction keep = null;
        var chooser = source.Player1.PlayerId == owner ? source.Player1 : source.Player2;
        if (chooser.PlayerId != owner) throw new ArgumentOutOfRangeException(nameof(owner));
        // Controller.Opponent initializes a serialized cache; do not touch it on the authoritative game.
        var opponent = chooser == source.Player1 ? source.Player2 : source.Player1;
        int secretCount = opponent.SecretZone.Count(card => card.IsSecret) + (options?.AdditionalOpponentSecretSlots ?? 0);
#if ENGINE_SOURCE
        OwnDeckLedger samplingLedger = null;
        if (!exact && options?.ExplicitOwnDeck == null && options != null && (options.TrackOwnDeck || options.MaterializeOwnDeckTriggers))
        {
            options.Observations = OwnDeckLedger.Observe(source, chooser, options.Observations);
            samplingLedger = options.Observations;
        }
        if (chooser.Choice?.ChoiceAction == ChoiceAction.REWIND)
            keep = BotAction.From(ChooseTask.Pick(chooser, source.Rewind.KeepEntityId));
        // Own Secrets are the bot's own knowledge: the golden path (TrackOwnDeck) keeps them live in the clone so they
        // trigger in simulated replies. Opponent Secrets are always removed and only counted. Legacy views still reject.
        if (keep == null && (chooser.SecretZone.Any(card => card.IsSecret) && options?.TrackOwnDeck != true
            || secretCount != 0 && options?.RemoveOpponentSecrets != true && options?.KeepOpponentSecrets != true))
            throw new NotSupportedException("Fair search does not model secrets.");
        var copy = exact ? source.CloneExact() : source.CloneForSimulation(artificialSeed);
        var copyChooser = copy.Player1.PlayerId == owner ? copy.Player1 : copy.Player2;
        List<(int Id, bool Retained)> ownDeckOffers = null;
        bool directDeckChoice = false;
        // 直接展示的赠礼牌保留选择编号。展示代理只能证明牌面，不能锁定同名牌中的某张实牌。
        var choices = copyChooser.Choice?.Choices;
        var visibleChoices = !exact && choices != null ? FairChoiceOrder.For(copyChooser) ?? choices : choices;
        var offered = new HashSet<int>();
        // 模拟副本已移除回溯事务和 Choice。仅答题方仍能看到两个选项。
        if (keep != null)
        {
            offered.Add(source.Rewind.RewindEntityId);
            offered.Add(source.Rewind.KeepEntityId);
        }
        int choiceSource = copyChooser.Choice?.SourceId ?? 0;
        if (choiceSource > 0) offered.Add(choiceSource);
        if (choices != null)
        {
            foreach (int id in visibleChoices)
            {
                offered.Add(id);
                var offer = copy.IdEntityDic[id];
                if (offer.Zone == copyChooser.DeckZone) directDeckChoice = true;
                int bound = offer[DiscoverRealRules.BoundEntity];
                if (bound != 0 && !exact && options?.MaterializeOwnDeckTriggers == true
                    && copy.IdEntityDic.TryGetValue(bound, out var target) && target.Zone == copyChooser.DeckZone)
                {
                    offer.NativeTags.Remove(DiscoverRealRules.BoundEntity);
                    (ownDeckOffers ??= new List<(int, bool)>()).Add((id, false));
                }
                else if (bound != 0) offered.Add(bound);
                // 实牌会保留旧赠礼的编号。只有本次待选执行者的配对仍属于展示项。
                int gift = offer[GameTag.DARK_GIFT_ENTITY];
                if (gift != 0 && copy.IdEntityDic.TryGetValue(choiceSource, out var executor) && executor.Card.Id == "EDR_102t"
                    && copy.IdEntityDic.TryGetValue(gift, out var grant) && grant[GameTag.CREATOR] == choiceSource)
                    offered.Add(gift);
            }
        }
        // The summary and simulated delivery must use the same public promise, never a queued private ID.
        foreach (var player in new[] { copy.Player1, copy.Player2 }) {
            if (player.PendingQuestRewards.Count == 0) continue;
            var recipes = player.SecretZone.Cast<IPlayable>().Concat(player.GraveyardZone)
                .Where(c => c.Card.IsQuest).ToDictionary(c => c.Id, c => QuestValue.For(c.Card.Id));
            var pending = player.PendingQuestRewards.ToArray(); player.PendingQuestRewards.Clear();
            foreach (var reward in pending)
                if (recipes.TryGetValue(reward.CreatorId, out var recipe) && recipe != null)
                    player.PendingQuestRewards.Enqueue((recipe.Reward, reward.CreatorId));
        }
        var handProjection = exact || !reconstructHand || options?.MaskOpponentHand == true ? null :
            copy.HistoryFacts.ProjectForFairView(copy, owner);
        var publicHand = handProjection == null ? null :
            PublicHandKnowledge.Read(source, opponent, handProjection, options?.ShowPublicCaptures == true);
        // Retain the public quest as the prior's source, not the privately crafted reward identity.
        var opaqueRewards = publicHand?.Where(p => p.Value.OpaqueQuest != null).ToDictionary(p => p.Key, p => p.Value.OpaqueQuest)
            ?? new Dictionary<int, string>();
        foreach (int id in opaqueRewards.Keys) publicHand.Remove(id);
        // Promoted offers can leave duplicate Setaside references; clone creates a separate actor for each residence.
        bool removedStale = false;
        foreach (var player in new[] { copy.Player1, copy.Player2 })
            foreach (var stale in player.SetasideZone.Where(c => !ReferenceEquals(c, copy.IdEntityDic[c.Id])).ToArray())
            {
                player.SetasideZone.Remove(stale);
                removedStale = true;
            }
        copy.RedactSetupDecksForFairView();
        // Rebuild remembered slots before history projection too: current hidden transforms/tags are not observations.
        if (publicHand != null)
            foreach (var pair in publicHand) {
                var actor = copy.IdEntityDic[pair.Key]; var player = actor.Controller;
                Mask(copy, player, actor);
                ReplaceUnknown(copy, player, copy.IdEntityDic[pair.Key], pair.Value.Id);
                copy.IdEntityDic[pair.Key][GameTag.COST] = pair.Value.Cost;
            }
        // 对手手牌和牌库只展示代理，复制效果不能继承底牌的私有附魔。
        List<IPlayable> handOffers = null;
        List<int> enemyDeckOffers = null;
        if (!exact && choices != null)
            foreach (int id in visibleChoices)
            {
                var offer = copy.IdEntityDic[id];
                int bound = offer[DiscoverRealRules.BoundEntity];
                if (bound != 0)
                {
                    if (!copy.IdEntityDic.TryGetValue(bound, out var target)) continue;
                    if (target.Zone == copyChooser.Opponent.HandZone && offered.Remove(bound))
                        (handOffers ??= new List<IPlayable>()).Add(offer);
                    else if (target.Zone == copyChooser.Opponent.DeckZone && offered.Remove(bound))
                        (enemyDeckOffers ??= new List<int>()).Add(id);
                    else continue;
                    offer.NativeTags.Remove(DiscoverRealRules.BoundEntity);
                }
                // 这两种手牌展示通过暂存副本结算，没有 BoundEntity。直接按定义发现的费用本身可见。
                else if (copy.Resolution.SuspendedEffect is not { RecipeKey: RoyalInformantRecipe or DejaVuRecipe } preview ||
                    preview.ControllerId != copyChooser.Id) continue;
                // 对手代理已记录展示费用。复制后洗回只按公开卡表重置，不能借此辨认 Watfin 减费。
                if (offer.Card.Id == DiscoverRealRules.WatfinAnswer && DiscoverRealRules.VisibleBase(offer.Card) is { } printed)
                {
                    var display = offer.Card.Clone();
                    display.SetPrintedCost(printed.Cost);
                    offer.Card = display;
                }
            }
        // 投影前已切断代理到暗牌的链接，采样后再建立模拟驻留。
        if (!removedStale && choices == null && publicHand?.Count == 0) copy.UseFairHistoryProjection(handProjection);
        else
        {
            if (choices != null) copyChooser.Choice.Choices = offered.ToList();
            try { copy.ProjectHistoryForFairView(owner, publicHand?.Keys); }
            finally { if (choices != null) copyChooser.Choice.Choices = choices; }
        }
#else
        const int choiceSource = 0;
        var offered = new HashSet<int>();
        if (options != null && (options.TrackOwnDeck || options.MaterializeOwnDeckTriggers))
            throw new NotSupportedException("Own-deck knowledge requires the source engine history API.");
        if (chooser.SecretZone.Any(card => card.IsSecret) || secretCount != 0 && options?.RemoveOpponentSecrets != true)
            throw new NotSupportedException("Fair search does not model secrets.");
        int cloneIndex = source.NextCloneIndex;
        EngineGame copy;
        try { copy = source.Clone(logging:false, resetRandomSeed:true, history:false); }
        finally { source.NextCloneIndex = cloneIndex; }
#endif
        // Resolve dependents before replacing parents: some Choose One options have no privacy tag.
        var privateActors = new HashSet<int>(new[] { copy.Player1, copy.Player2 }.SelectMany(player =>
            player.DeckZone.Where(card => !offered.Contains(card.Id)
                && !(exact && options?.MaterializeOwnDeckTriggers == true && !(card is EngineUnknown)))
                .Concat(player.PlayerId == owner ? Enumerable.Empty<IPlayable>() : player.HandZone.Where(card => !offered.Contains(card.Id)))
                .Select(card => card.Id)));
#if ENGINE_SOURCE
        var observations = exact ? null : options?.Observations ?? OwnDeckLedger.Observe(source, chooser, null);
        var visibleOffboard = new HashSet<int>(copy.HistoryFacts.Query.Events<HistoryCardFact>()
            .Where(f => f.DefinitionKnown).Select(f => f.EntityId));
        if (observations != null)
            for (int id = 0; id < copy.IdEntityDic.Capacity; id++)
                if (copy.IdEntityDic.At(id) is IPlayable actor && actor.Controller.PlayerId == owner && observations.Observed(id))
                    visibleOffboard.Add(id);
        // A known definition does not identify the actor after a hidden deck departure.
        var publicAppearances = new Dictionary<int, long>();
        foreach (var fact in copy.HistoryFacts.Records)
            if (fact is HistoryCardFact appearance && appearance.DefinitionKnown) publicAppearances[appearance.EntityId] = fact.Sequence;
        var lastResidence = new Dictionary<int, ResidenceChangedFact>();
        foreach (var fact in source.HistoryFacts.Records)
            if (fact is ResidenceChangedFact residence) lastResidence[residence.EntityId] = residence;
        foreach (var residence in lastResidence.Values)
            if (residence.Zone == EngineZone.DECK && !residence.Entered
                && (!publicAppearances.TryGetValue(residence.EntityId, out long appearance) || appearance <= residence.Sequence))
                visibleOffboard.Remove(residence.EntityId);
        foreach (var actor in copyChooser.HandZone.Concat(copyChooser.BoardZone.Slots)
            .Concat(offered.Where(copy.IdEntityDic.ContainsKey).Select(id => copy.IdEntityDic[id])))
            foreach (var branch in actor.ChooseOnePlayables ?? Array.Empty<IPlayable>())
                if (branch != null) visibleOffboard.Add(branch.Id);
        // The chooser saw and kept its own Discover selection. A suspended recipe can still hold it offboard
        // (Qonzu's second choice); it stays known until it next enters or leaves a hand or deck.
        foreach (var discovery in source.HistoryFacts.Query.Discoveries().Where(d => d.ControllerId == chooser.Id && d.EntityIdsKnown))
            foreach (int id in discovery.SelectedEntityIds)
                if (copy.IdEntityDic.TryGetValue(id, out var kept) && kept.Controller.PlayerId == owner && kept.Zone?.Type == EngineZone.SETASIDE
                    && (!lastResidence.TryGetValue(id, out var residence) || residence.Sequence <= discovery.Sequence))
                {
                    visibleOffboard.Add(id);
                    foreach (var branch in kept.ChooseOnePlayables ?? Array.Empty<IPlayable>())
                        if (branch != null) visibleOffboard.Add(branch.Id);
                }
        // 探底属于本人选择，不产生发现事实。只用展示代理解释对应的匿名离库，不回查原件。
        Dictionary<long, string> dredged = null;
        int knownTop = 0;
        if (!exact)
            foreach (var offer in copyChooser.SetasideZone)
            {
                if (!offer.NativeTags.TryGetValue(DredgeRules.PickedAt, out int at)) continue;
                offer.NativeTags.Remove(DredgeRules.PickedAt);
                offer.NativeTags.Remove(DiscoverRealRules.BoundEntity);
                if (at == 0 || options?.MaterializeOwnDeckTriggers != true ||
                    offer[SabberStoneCore.Actions.Generic.PrivateDecisionOfferTag] != owner ||
                    DiscoverRealRules.VisibleBase(offer.Card) is not { } shown) continue;
                (dredged ??= new Dictionary<long, string>())[Math.Abs(at)] = shown.Id;
                if (at < 0 || directDeckChoice || ownDeckOffers != null || copyChooser.DeckZone.DrawWithRandom) continue;
                var history = copy.HistoryFacts.Query;
                var last = history.Events<ResidenceChangedFact>(history.ThisTurn)
                    .LastOrDefault(m => m.ControllerId == copyChooser.Id && m.Zone == EngineZone.DECK);
                // 无出入记录的改序也可能由打出或施放触发，不能检查实物顶牌来猜是否还有效。
                if (last is not { Entered: true } || last.Sequence != at + 1L ||
                    history.Events<HistoryCardFact>(history.ThisTurn).Any(f => f.Sequence > last.Sequence && f is CardPlayedFact or SpellCastFact)) continue;
                knownTop = offer.Id;
                visibleOffboard.Add(knownTop);
                ownDeckOffers = new List<(int, bool)> { (knownTop, false) };
            }
        // 选图时本人已经看过另外两张，打出所选手牌后仍要用原候选结算。
        if (copyChooser.AppliedEnchantments != null)
            foreach (var effect in copyChooser.AppliedEnchantments)
            {
                if (FairCard.IsMapBinding(effect.Card.Id))
                    foreach (int id in new[] { effect.ScriptTag2, effect[GameTag.TAG_SCRIPT_DATA_ENT_1] })
                        if (id != 0 && copy.IdEntityDic.TryGetValue(id, out var offer) && offer.Zone == copyChooser.SetasideZone &&
                            offer[GameTag.DISPLAYED_CREATOR] == effect.Creator.Id) visibleOffboard.Add(id);
                if (exact || effect.Card.Id is not ("TLC_515e" or "TLC_464e")) continue;
                // 只同步本人手里仍被地图追踪的变体。离手、换定义及失效记录仍交给原驻留检查。
                if (copyChooser.HandZone.FirstOrDefault(c => c.Id == effect[DiscoverRealRules.WatchedEntity])
                        is { Card.Id: DiscoverRealRules.WatfinAnswer } selected &&
                    effect[DiscoverRealRules.WatchedDefinition] == selected.Card.AssetId &&
                    DiscoverRealRules.VisibleBase(selected.Card) is { } visible)
                    effect[DiscoverRealRules.WatchedDefinition] = visible.AssetId;
                var rejected = new[] { effect[DiscoverRealRules.RetainedFirst], effect[DiscoverRealRules.RetainedSecond] };
                if (effect.Card.Id == "TLC_515e" && rejected.All(id => id > 0 && copy.IdEntityDic.TryGetValue(id, out var saved)
                    && saved.Zone == copyChooser.SetasideZone && saved[GameTag.DISPLAYED_CREATOR] == effect.Creator.Id))
                {
                    // 只整理模拟槽的分配顺序，保留地图效果记录的原始拒选顺序。
                    rejected = FairChoiceOrder.Order(copy, rejected).ToArray();
                }
                foreach (int id in rejected)
                {
                    if (id == 0 || !copy.IdEntityDic.TryGetValue(id, out var offer) || offer.Zone != copyChooser.SetasideZone
                        || offer[GameTag.DISPLAYED_CREATOR] != effect.Creator.Id) continue;
                    visibleOffboard.Add(id);
                    // 山岳地图的候选是生成的随从，只有教徒地图需要重绑模拟牌库。
                    if (effect.Card.Id == "TLC_464e") continue;
                    offer.NativeTags.Remove(DiscoverRealRules.BoundEntity);
                    offer.NativeTags.Remove(DiscoverRealRules.Residence);
                    offer.NativeTags.Remove(DiscoverRealRules.WatchedDefinition);
                    if (options?.MaterializeOwnDeckTriggers == true && StillInDeck(copyChooser, effect, offer, dredged))
                        (ownDeckOffers ??= new List<(int, bool)>()).Add((id, true));
                }
            }
        // C'Thun's set-aside proxy (RitualTask) carries the buffs from rituals both players saw played; masked, the next ritual
        // found no ongoing effect on it and the search copy failed.
        foreach (var player in new[] { copy.Player1, copy.Player2 })
            if (player.SeenCthun && copy.IdEntityDic.ContainsKey(player.ProxyCthun)) visibleOffboard.Add(player.ProxyCthun);
        // Nellie's chooser knows its selected crew; a later controller does not inherit that knowledge.
        var knownCrew = new HashSet<int>();
        var crew = copyChooser.SetasideZone.Where(c => c[SabberStoneCore.Actions.PayloadRules.Key] == 74894).ToArray();
        if (crew.Length != 0)
        {
            var crewSources = new HashSet<int>(copy.HistoryFacts.Query.Discoveries().Where(d => d.ControllerId == copyChooser.Id && d.EntityIdsKnown)
                .SelectMany(d => d.SelectedEntityIds).Where(copy.IdEntityDic.ContainsKey)
                .Select(id => copy.IdEntityDic[id][GameTag.DISPLAYED_CREATOR]));
            foreach (var card in crew)
                if (copy.IdEntityDic.TryGetValue(card[SabberStoneCore.Actions.PayloadRules.Owner], out var ship)
                    && ship.Card.Id == "TSC_660t" && crewSources.Contains(ship[GameTag.CREATOR])) knownCrew.Add(card.Id);
        }
        // 本人可读的储存牌要保留给模拟结算。公开龙蛋只在场上展示龙，退手或洗回后须重新遮罩。
        bool showCarried = !exact && options?.ShowOwnCarriedCards == true;
        bool showPublic = exact || options?.ShowPublicCaptures == true;
        Dictionary<int, int[]> taughtTargets = null;
        var displayedPayloads = new HashSet<int>();
        SabberStoneCore.Actions.Generic.ProjectDecisionPlay(copy.Player1);
        SabberStoneCore.Actions.Generic.ProjectDecisionPlay(copy.Player2);
        if (copyChooser.Choice != null && SabberStoneCore.Actions.Generic.HasDecisionPlay(copyChooser))
            foreach (var pending in PayloadRules.Entries(copyChooser, PayloadRules.GeneratedDecision))
                if (pending.Card.Id == "CATA_470t1") displayedPayloads.Add(pending.Id);
        if (showCarried || showPublic)
            for (int id = 0; id < copy.IdEntityDic.Capacity; id++)
            {
                var card = copy.IdEntityDic.At(id);
                if (card == null || !PayloadRules.IsStored(card)) continue;
                // 本人提交的备牌挂在控制器上，不能按普通随从的展示标签查找。
                if (showCarried && card.Controller == copyChooser && IsUnderbellySlot(card))
                    displayedPayloads.Add(id);
                if (!copy.IdEntityDic.TryGetValue(card[PayloadRules.Owner], out var host)) continue;
                bool own = showCarried && card.Controller.PlayerId == owner && host.Controller.PlayerId == owner;
                if (!(host is Enchantment) && (card[PayloadRules.Policy] & (int)PayloadPolicy.ShowAll) != 0)
                {
                    if ((own || showPublic) && host.Zone?.Type == EngineZone.PLAY && PayloadRules.SharedWith(card, owner)
                        && FairCard.UsesEntityNumber(host.Card) && host[GameTag.TAG_SCRIPT_DATA_NUM_1] == id)
                        displayedPayloads.Add(id);
                    continue;
                }
                // 复制对手的学徒或树人后，持牌人能看见当前合法目标，不能看见原法术。
                if (showCarried && !own && host.Zone == copyChooser.HandZone && card[PayloadRules.Key] == 1 &&
                    host.Card.Id is "MEND_046t" or "TIME_704t" && chooser == source.CurrentPlayer &&
                    chooser.Choice == null && opponent.Choice == null)
                {
                    var targets = copyChooser.OptionsForAction(PlayerTaskType.PLAY_CARD, host.Id)
                        .Select(BotAction.TaskTarget).Where(target => target != 0).Distinct().ToArray();
                    if (targets.Length != 0) (taughtTargets ??= new Dictionary<int, int[]>())[host.Id] = targets;
                }
                if (!own || card.Card.AssetId == 0) continue;
                // 奇数地图用一个槽记录所选手牌，另两个槽记录本人见过的拒选项。
                if (host is Enchantment map && map.Card.Id == "TLC_824e" && card[PayloadRules.Key] is 1 or 2
                    && copyChooser.AppliedEnchantments?.Contains(map) == true)
                    displayedPayloads.Add(id);
                if ((host.Zone?.Type == EngineZone.HAND || host.Zone?.Type == EngineZone.PLAY
                    || host is Spell aura && SabberStoneCore.Actions.AuraSpellRules.IsActive(aura) && PayloadRules.SharedWith(card, owner)
                    || host is EngineWeapon && ReferenceEquals(host.Controller.Hero.Weapon, host))
                    && (DisplayTags.Any(tag => host[tag] == card.Card.AssetId)
                    // Entity-reference hosts display the stored entity's id instead of its dbfId.
                    || SabberStoneCore.Actions.PayloadRules.ReferencesEntity(host.Card, GameTag.TAG_SCRIPT_DATA_NUM_1)
                        && host[GameTag.TAG_SCRIPT_DATA_NUM_1] == id))
                    displayedPayloads.Add(id);
            }
        for (int id = 0; id < copy.IdEntityDic.Capacity; id++)
        {
            var actor = copy.IdEntityDic.RawAt(id);
            if (actor != null && !(actor is Enchantment)
                && (actor.Zone?.Type == EngineZone.SETASIDE || actor[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME)
                && (!exact || actor.Controller.PlayerId != owner && (actor[PayloadRules.Key] == PayloadRules.WeaponSpell
                    || IsUnderbellySlot(actor)
                    || (actor[PayloadRules.Policy] & (int)(PayloadPolicy.ShowOwner | PayloadPolicy.ShowAll)) != 0
                        && !PayloadRules.SharedWith(actor, owner)))
                && !offered.Contains(id) && !knownCrew.Contains(id) && !displayedPayloads.Contains(id)
                && (SabberStoneCore.Actions.PayloadRules.IsStored(actor) || !visibleOffboard.Contains(id)))
                privateActors.Add(id);
        }
        static bool IsUnderbellySlot(IPlayable card) => card[PayloadRules.Owner] == card.Controller.Id
            && card[PayloadRules.Key] == Cards.FromId(SabberStoneCore.Actions.DeckbuildingRules.Underbelly).AssetId;
        // Retain only the public queue membership, never original links or queue order.
        var retainedSlots = copyChooser.SetasideZone.Where(c => privateActors.Contains(c.Id)
            && copy.IdEntityDic.TryGetValue(c[SabberStoneCore.Actions.PayloadRules.Owner], out var host)
            && (host.Card.Id == "JAIL_719e2" || host.Card.Id == "JAIL_509e"))
            .OrderBy(c => c.Id).Select(c => new { c.Id, Host = c[SabberStoneCore.Actions.PayloadRules.Owner],
                Key = c[SabberStoneCore.Actions.PayloadRules.Key],
                Backlog = copy.IdEntityDic[c[PayloadRules.Owner]].Card.Id == "JAIL_509e" }).ToArray();
        bool separateBacklog = retainedSlots.Any(s => s.Backlog) && retainedSlots.Any(s => !s.Backlog);
#endif
        int privateCount;
        do
        {
            privateCount = privateActors.Count;
            for (int id = 0; id < copy.IdEntityDic.Capacity; id++)
            {
                var actor = copy.IdEntityDic.At(id);
                if (actor == null) continue;
                if (privateActors.Contains(actor.Id) && actor.ChooseOnePlayables != null)
                    foreach (var branch in actor.ChooseOnePlayables.Where(branch => branch != null)) privateActors.Add(branch.Id);
                // 创建者洗回后会单独清除链接，本座打出并正在等待选择的来源仍须结算。
                if ((actor.Zone?.Type == EngineZone.SETASIDE || actor[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME)
                    && (privateActors.Contains(actor[GameTag.PARENT_CARD]) || privateActors.Contains(actor[GameTag.CREATOR])
                        && !(id == choiceSource && actor.Controller.PlayerId == owner)))
                    privateActors.Add(actor.Id);
            }
        } while (privateCount != privateActors.Count);
#if ENGINE_SOURCE
        // The engine's projector discovers hidden roots through deck membership. Extend that read-only
        // projection input to offboard roots too, without moving actors or recording artificial events.
        var offboard = copy.IdEntityDic.Values.Where(c => privateActors.Contains(c.Id)
            && (c.Zone?.Type == EngineZone.SETASIDE || c[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME)).ToArray();
        if (offboard.Length != 0)
        {
            var firstDeck = copy.Player1.DeckZone; var secondDeck = copy.Player2.DeckZone;
            try
            {
                copy.Player1.DeckZone = new PrivacyDeck(copy.Player1, firstDeck.Concat(offboard.Where(c => c.Controller == copy.Player1)));
                copy.Player2.DeckZone = new PrivacyDeck(copy.Player2, secondDeck.Concat(offboard.Where(c => c.Controller == copy.Player2)));
                if (choices != null) copyChooser.Choice.Choices = offered.ToList();
                copy.ProjectHistoryForFairView(owner, publicHand?.Keys);
            }
            finally
            {
                copy.Player1.DeckZone = firstDeck; copy.Player2.DeckZone = secondDeck;
                if (choices != null) copyChooser.Choice.Choices = choices;
            }
        }
#endif
#if ENGINE_SOURCE
        // Silence every actor about to be masked BEFORE any zone ChangeEntity: HandZone.ChangeEntity refreshes hand
        // auras (HandAdjacencyCostAura, e.g. Stickybomb Saboteur's Sabotage), and a still-live aura owned by a hidden
        // card would re-attach its presentation to a neighbour mid-mask (CATA_186te leak).
#if ENGINE_SOURCE
        var maskBatch = new MaskBatch(copy);
#endif
        foreach (var player in new[] { copy.Player1, copy.Player2 })
            foreach (var card in player.DeckZone.Where(c => !offered.Contains(c.Id)
                    && !(exact && options?.MaterializeOwnDeckTriggers == true && !(c is EngineUnknown)))
                .Concat(player.PlayerId == owner ? Enumerable.Empty<IPlayable>() : player.HandZone.Where(c => !offered.Contains(c.Id))).ToArray())
            {
                card.ActivatedTrigger?.Remove();
                card.OngoingEffect?.Remove();
            }
#endif
        foreach (var player in new[] { copy.Player1, copy.Player2 })
        {
            foreach (var card in player.DeckZone.ToArray())
                // Exact reply inputs are already masked; retain the parent's canonical from-deck actors.
                if (!offered.Contains(card.Id) && !(exact && options?.MaterializeOwnDeckTriggers == true && !(card is EngineUnknown)))
                    MaskInBatch(player, card);
#if ENGINE_SOURCE
            if (!(exact && options?.KeepDeckOrder == true)) player.DeckZone.MaskOrderForFairView();
#else
            var deck = player.DeckZone.OrderBy(c => c.Id).ToArray();
            foreach (var card in player.DeckZone.ToArray()) player.DeckZone.Remove(card);
            foreach (var card in deck) player.DeckZone.Add(card);
#endif
            if (player.PlayerId != owner)
            {
                if (options?.RemoveOpponentSecrets == true)
                    foreach (var secret in player.SecretZone.Where(card => card.IsSecret).ToArray())
                    {
                        secret.ActivatedTrigger?.Remove();
                        secret.OngoingEffect?.Remove();
                        player.SecretZone.Remove(secret);
                        player.SetasideZone.Add(secret);
                        MaskInBatch(player, secret);
                    }
#if ENGINE_SOURCE
                SabberStoneCore.Actions.TurnQueueRules.RedactOpening(player);
                player.NativeTags.Remove(SabberStoneCore.Actions.CthunRules.LiveStartingDeck);
                player.NativeTags.Remove(PayloadRules.CoinReplacement);
#endif
                foreach (var card in player.HandZone.ToArray()) if (!offered.Contains(card.Id)) MaskInBatch(player, card);
#if ENGINE_SOURCE
                foreach (var card in copy.IdEntityDic.Values.Where(c => c.Controller == player && !(c is Enchantment)
                    && (c.Zone?.Type == EngineZone.SETASIDE || c[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME)
                    && (SabberStoneCore.Actions.CardStateBoundary.HasPrivateAttachments(c) && !displayedPayloads.Contains(c.Id)
                        || c[SabberStoneCore.Actions.Generic.PrivateDecisionOfferTag] == player.PlayerId)).ToArray()) MaskInBatch(player, card);
#endif
            }
#if ENGINE_SOURCE
            // 本人知道提交的构筑。未洗牌的对局中列表顺序等于初始牌序，副本只保留多重集。
            if (!exact && player.PlayerId == owner)
            {
                player.DeckCards.Sort(static (a, b) => a.AssetId.CompareTo(b.AssetId));
                continue;
            }
#endif
            int count = player.DeckCards.Count;
            player.DeckCards.Clear();
            player.DeckCards.AddRange(Enumerable.Repeat(EngineUnknown.UnknownCard, count));
        }
        foreach (int id in privateActors.OrderBy(id => id))
            if (copy.IdEntityDic.TryGetValue(id, out var actor) && !(actor is EngineUnknown)
                && (actor.Zone?.Type == EngineZone.SETASIDE || actor[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME))
                MaskInBatch(actor.Controller, actor);
#if ENGINE_SOURCE
        var projectedChooser = copy.Player1.PlayerId == owner ? copy.Player1 : copy.Player2;
        for (var next = projectedChooser.Choice?.NextChoice; next != null; next = next.NextChoice)
            foreach (int id in next.Choices.Where(id => !offered.Contains(id)))
                MaskInBatch(copy.IdEntityDic[id].Controller, copy.IdEntityDic[id]);
        // The owner cannot know the designation either; both viewpoints use anonymous pair records.
        foreach (var entry in copy.IdEntityDic.Values.Where(e => !(e is EngineUnknown)
            && SabberStoneCore.Actions.PayloadRules.IsStored(e)
            && e[SabberStoneCore.Actions.PayloadRules.Key] == SabberStoneCore.Actions.NativeTailRules.IllusionKey).ToArray())
            MaskInBatch(entry.Controller, entry);
        maskBatch.RebindBranches();
        SabberStoneCore.Actions.NativeTailRules.RedactIllusions(copy);
        // 换边回复保留现有编号，不经过下方的 CanonicalizePrivateActors。
        var creatorTags = exact ? new[] { GameTag.CREATOR, GameTag.DISPLAYED_CREATOR } : null;
        for (int id = 0; id < copy.IdEntityDic.Capacity; id++)
        {
            var actor = copy.IdEntityDic.At(id);
            if (actor == null) continue;
            if (exact)
                foreach (var tag in creatorTags)
                    if (actor.NativeTags.TryGetValue(tag, out int creator) &&
                        copy.IdEntityDic.TryGetValue(creator, out var sourceCard) && sourceCard is EngineUnknown)
                        actor.NativeTags.Remove(tag);
            if (actor is Enchantment && actor.Card.Id == "TLC_603e" && actor.Controller.PlayerId != owner)
                actor.NativeTags.Remove(GameTag.TAG_SCRIPT_DATA_NUM_1);
            // 隐藏的存储项随后会重新编号，原宿主不能继续指向该号码。
            if (actor.NativeTags.TryGetValue(GameTag.TAG_SCRIPT_DATA_NUM_1, out int reference) && reference != 0 &&
                FairCard.UsesEntityNumber(actor.Card) && (!copy.IdEntityDic.TryGetValue(reference, out var stored) ||
                    stored is EngineUnknown || stored[PayloadRules.Owner] != actor.Id))
                actor.NativeTags.Remove(GameTag.TAG_SCRIPT_DATA_NUM_1);
            // Tome forms are sampled from the artificial RNG. Guesses in a fair view count as misses.
            actor.NativeTags.Remove(SabberStoneCore.Actions.TurnQueueRules.TomeSelection);
            actor.NativeTags.Remove(SabberStoneCore.Actions.DiscoverRealRules.CorrectAnswer);
        }
        SabberStoneCore.Actions.DiscoverRealRules.RedactSuspiciousOffers(copy);
        foreach (var actor in copy.IdEntityDic.Values.Where(e => e.Controller.PlayerId != owner))
            foreach (var tag in actor.NativeTags.Keys.Where(tag => SabberStoneCore.Actions.DiscoverRealRules.IsInternalTag(tag) || SabberStoneCore.Actions.StartOfGameRules.IsInternalTag(tag)).ToArray())
                actor.NativeTags.Remove(tag);
        RedactHiddenTargetEnchantments(copy, owner);
#endif
#if !ENGINE_SOURCE
        copy.SetRandomSeed(artificialSeed);
#endif
#if ENGINE_SOURCE
        if (publicHand != null)
            foreach (var pair in publicHand) {
                var actor = copy.IdEntityDic[pair.Key];
                ReplaceUnknown(copy, actor.Controller, actor, pair.Value.Id);
                copy.IdEntityDic[pair.Key][GameTag.COST] = pair.Value.Cost;
            }
        var canonicalIds = exact ? null : CanonicalizePrivateActors(copy, retainedSlots.Select(s => s.Id));
        if (handOffers != null)
        {
            // 公开位保持不动，未展示位置的选项只能占用重新编号后的匿名槽。
            var enemy = copyChooser.Opponent;
            publicHand ??= new Dictionary<int, PublicHandKnowledge.Card>();
            BindObservedHandOffers(enemy, handOffers, publicHand);
            foreach (var offer in handOffers)
            {
                if (offer is EngineUnknown) continue;
                var slot = copy.IdEntityDic[offer[DiscoverRealRules.BoundEntity]];
                if (slot is EngineUnknown) ReplaceUnknown(copy, enemy, slot, offer.Card);
                else if (slot.Card.Id != offer.Card.Id)
                {
                    // 所有匿名位已用完，旧观察与新展示冲突，不能沿用旧牌的附件。
                    publicHand.Remove(slot.Id);
                    ReplaceUnknown(copy, enemy, slot, offer.Card);
                }
                DiscoverRealRules.CopyDisplay(copy.IdEntityDic[slot.Id], offer);
            }
        }
        if (!exact)
        {
            if (choices != null) copyChooser.Choice.Choices = offered.ToList();
            try { copy.ProjectHistoryForFairView(owner, publicHand?.Keys); }
            finally { if (choices != null) copyChooser.Choice.Choices = choices; }
            SabberStoneCore.CardSets.Client.Sets.AncientAugur.Project(copyChooser);
        }
        var projectedRewards = opaqueRewards.Count == 0 ? emptyQuestRewards :
            opaqueRewards.ToDictionary(p => canonicalIds != null && canonicalIds.TryGetValue(p.Key, out int id) ? id : p.Key, p => p.Value);
        if (!exact && choices != null) FairChoiceOrder.RestoreStoneQueue(chooser, copyChooser);
#endif
        var rootDeckSlots = !exact && options?.TrackOwnDeck == true
            ? new[] { copy.Player1, copy.Player2 }.ToDictionary(p => p.PlayerId, p => new HashSet<int>(p.DeckZone.Select(c => c.Id)))
            : null;
#if ENGINE_SOURCE
        var preparedSample = samplingLedger?.Prepare(source, chooser);
        Dictionary<string, int> fixedKnown = null, fixedOriginals = null;
        List<string> fixedRetained = null, fixedBacklog = null;
        if (template && preparedSample != null)
        {
            fixedOriginals = new Dictionary<string, int>(StringComparer.Ordinal);
            fixedRetained = new List<string>();
            if (separateBacklog) fixedBacklog = new List<string>();
            var candidate = preparedSample.Replay(artificialSeed, fixedRetained, fixedOriginals, out bool randomized, out _, fixedBacklog);
            if (!randomized) fixedKnown = candidate;
        }
        var fixedKnowledge = fixedKnown == null ? null :
            new SortedOwnDeckKnowledge(fixedKnown);
        var originCandidates = template ? UnknownOriginEntities(copy) : null;
        if (template)
        {
            WarmVisibleTags(copy.Player1, rootDeckSlots);
            WarmVisibleTags(copy.Player2, rootDeckSlots);
        }
        return seed => MaterializeWorld(template ? copy.CloneForSimulation(seed, history: false, suppressPowerHistory: true, lazyDormant: true) : copy, seed);

        static void WarmVisibleTags(EngineController player, Dictionary<int, HashSet<int>> deckSlots)
        {
            HashSet<int> deckRoot = null;
            deckSlots?.TryGetValue(player.PlayerId, out deckRoot);
            _ = new FairPlayer(player, own: player.Game.CurrentPlayer == player, deckRoot: deckRoot);
            foreach (var card in player.SecretZone) Warm(card);
            if (player.AppliedEnchantments != null)
                foreach (var effect in player.AppliedEnchantments) Warm(effect);

            static void Warm(IPlayable card)
            {
                if (card == null) return;
                if (card.Card.IsQuest) FairTags.For(card);
                else FairCard.For(card);
                if (card.AppliedEnchantments != null)
                    foreach (var effect in card.AppliedEnchantments) FairTags.For(effect);
            }
        }
#else
        return seed => MaterializeWorld(template ? copy.CloneForSimulation(seed) : copy, seed);
#endif

        void MaskInBatch(EngineController player, IPlayable actor)
        {
#if ENGINE_SOURCE
            Mask(copy, player, actor, maskBatch);
#else
            Mask(copy, player, actor);
#endif
        }

        FairBotState MaterializeWorld(EngineGame world, int seed)
        {
#if ENGINE_SOURCE
            var known = fixedKnown ?? new Dictionary<string, int>(StringComparer.Ordinal);
            var sampled = known;
            var originals = fixedKnown == null ? new Dictionary<string, int>(StringComparer.Ordinal) : fixedOriginals;
            var retained = fixedKnown == null ? new List<string>() : fixedRetained;
            var backlog = fixedKnown == null && separateBacklog ? new List<string>() : fixedBacklog;
            if (!exact && options?.ExplicitOwnDeck != null)
                foreach (var pair in options.ExplicitOwnDeck) known.Add(pair.Key, pair.Value);
            else if (fixedKnown == null && preparedSample != null)
                sampled = preparedSample.Replay(seed, retained, originals, out _, out known, backlog);
            bool sharedOriginals = fixedKnown != null;
            var worldChooser = world.Player1.PlayerId == owner ? world.Player1 : world.Player2;
            if (!exact && worldChooser.Choice != null && world.Resolution.SuspendedEffect is { NextStep: 2 } frame
                && frame.ControllerId == worldChooser.Id && frame.RecipeKey.StartsWith("assemble/", StringComparison.Ordinal)
                && world.IdEntityDic[frame.Restore(world).Number] is EngineUnknown body && body.Zone == worldChooser.SetasideZone)
            {
                var sample = SabberStoneCore.Actions.AssembleRules.SampleBody(world, worldChooser, frame.RecipeKey.Split('/')[1], seed);
                ReplaceUnknown(world, worldChooser, body, sample.Id);
                world.IdEntityDic[body.Id][SabberStoneCore.Actions.Generic.PrivateDecisionOfferTag] = owner;
            }
            // Sampled own-deck slots carry the bot's belief of their origin.
            var sampledOrigins = new Dictionary<int, bool>();
            if (enemyDeckOffers != null)
            {
                // 编号重排后按模拟种子无放回分配，不从实局绑定推断卡序。
                var enemy = worldChooser.Opponent;
                var deck = enemy.DeckZone;
                var slots = Enumerable.Range(0, deck.Count).Where(i => deck.ReadSlot(i) is EngineUnknown).ToList();
                var random = new Random(seed);
                foreach (int id in enemyDeckOffers)
                {
                    var offer = world.IdEntityDic[id];
                    int pick = random.Next(slots.Count);
                    var slot = deck[slots[pick]];
                    slots.RemoveAt(pick);
                    offer[DiscoverRealRules.BoundEntity] = slot.Id;
                    if (offer is EngineUnknown) continue;
                    var shown = CreateReplacement(world, enemy, slot, offer.Card);
                    deck.ChangeEntity(slot, shown);
                    DiscoverRealRules.CopyDisplay(shown, offer);
                    shown.Power?.Trigger?.Activate(shown, TriggerActivation.DECK);
                }
            }
#else
            var known = new Dictionary<string, int>(StringComparer.Ordinal);
            var sampled = known;
            var originals = new Dictionary<string, int>(StringComparer.Ordinal);
#endif
            // The ledger's slot origins apply whenever it ran; only MaterializeOwnDeckTriggers turns samples into cards.
            bool materialize = options?.MaterializeOwnDeckTriggers == true;
            if (!exact && options != null && (options.TrackOwnDeck || materialize))
            {
                var bot = world.Player1.PlayerId == owner ? world.Player1 : world.Player2;
                // Assign a sampled multiset to canonical slots, never a live card's identity or deck position.
                var remaining = new SortedDictionary<string, int>(sampled, StringComparer.Ordinal);
                var deck = bot.DeckZone;
                var slots = new List<(int Id, int Position)>(deck.Count);
                for (int position = 0; position < deck.Count; position++)
                {
#if ENGINE_SOURCE
                    var visible = deck.ReadSlot(position);
#else
                    var visible = deck[position];
#endif
                    if (visible is EngineUnknown)
                    {
                        slots.Add((visible.Id, position));
                        continue;
                    }
                    if (remaining.TryGetValue(visible.Card.Id, out int count))
                    {
                        remaining[visible.Card.Id] = count - 1;
#if ENGINE_SOURCE
                        int left;
                        if (world.HistoryFacts.Origin(visible.Id, bot.Id) == true
                            && originals.TryGetValue(visible.Card.Id, out left) && left > 0)
                        {
                            if (sharedOriginals)
                            {
                                originals = new Dictionary<string, int>(originals, StringComparer.Ordinal);
                                sharedOriginals = false;
                            }
                            originals[visible.Card.Id] = left - 1;
                        }
#endif
                    }
                }
                slots.Sort((left, right) => left.Id.CompareTo(right.Id));
                var samples = new List<(string Definition, bool Original)>(slots.Count);
                // Equal definitions are interchangeable: the flags never change the sampled definition order.
                foreach (var pair in remaining)
                {
                    originals.TryGetValue(pair.Key, out int original);
                    for (int i = 0; i < pair.Value; i++) samples.Add((pair.Key, i < original));
                }
                var random = new Random(seed);
#if ENGINE_SOURCE
                if (ownDeckOffers != null)
                    BindDeckOffers(bot, ownDeckOffers, slots, samples, sampledOrigins, random, knownTop);
#endif
                while (samples.Count < slots.Count) samples.Add(default);
                for (int i = samples.Count - 1; i > 0; i--) {
                    int j = random.Next(i + 1); var card = samples[i]; samples[i] = samples[j]; samples[j] = card;
                }
                for (int i = 0; i < slots.Count; i++)
                {
                    var sample = samples[i];
                    var slot = slots[i];
                    if (materialize && sample.Definition != null)
                        ReplaceUnknown(world, bot,
#if ENGINE_SOURCE
                            deck.ReadSlot(slot.Position),
#else
                            deck[slot.Position],
#endif
                            sample.Definition, slot.Position);
#if ENGINE_SOURCE
                    // An unsampled slot is an unobserved addition, so it did not start in this deck.
                    sampledOrigins[slot.Id] = sample.Definition != null && sample.Original;
#endif
                }
#if ENGINE_SOURCE
                if (materialize && directDeckChoice)
                {
                    // 展示牌按选项次序，匿名样本按模拟编号。保留选择和赠礼，不让展示牌的实体号决定抽序。
                    var order = deck.OrderBy(c => visibleChoices.IndexOf(c.Id)).ThenBy(c => c.Id).ToArray();
                    for (int i = order.Length - 1; i > 0; i--)
                    {
                        int j = random.Next(i + 1);
                        (order[i], order[j]) = (order[j], order[i]);
                    }
                    for (int i = 0; i < order.Length; i++) deck.SetEntity(i, order[i]);
                }
#endif
            }
#if ENGINE_SOURCE
            if (options?.MaterializeOwnDeckTriggers == true && !exact && retainedSlots.Length != 0)
            {
                var random = new Random(seed);
                List<string> ShuffleQueue(List<string> cards)
                {
                    if (fixedKnown != null) cards = new List<string>(cards);
                    cards.Sort(StringComparer.Ordinal);
                    for (int i = cards.Count - 1; i > 0; i--) {
                        int j = random.Next(i + 1); var card = cards[i]; cards[i] = cards[j]; cards[j] = card;
                    }
                    return cards;
                }
                retained = ShuffleQueue(retained);
                if (separateBacklog) backlog = ShuffleQueue(backlog);
                int nextRetained = 0, nextBacklog = 0;
                for (int i = 0; i < retainedSlots.Length; i++)
                {
                    var slot = retainedSlots[i];
                    int id = canonicalIds[slot.Id];
                    bool fromBacklog = separateBacklog && slot.Backlog;
                    var cards = fromBacklog ? backlog : retained;
                    int index = fromBacklog ? nextBacklog++ : nextRetained++;
                    if (index < cards.Count && cards[index] != null) ReplaceUnknown(world, worldChooser, world.IdEntityDic[id], cards[index]);
                    var sample = world.IdEntityDic[id];
                    sample[SabberStoneCore.Actions.PayloadRules.Owner] = slot.Host;
                    sample[SabberStoneCore.Actions.PayloadRules.Key] = slot.Key;
                    sample[SabberStoneCore.Actions.PayloadRules.Stored] = 1;
                }
            }
#endif
            var secretSlots = options?.RemoveOpponentSecrets == true && secretCount > 0 ? new int[secretCount] : Array.Empty<int>();
#if ENGINE_SOURCE
            // Reserve from the public count after canonicalization, never the hidden actors' allocation history.
            for (int i = 0; i < secretSlots.Length; i++) {
                int id = world.NextId;
                secretSlots[i] = id;
                world.IdEntityDic[id] = new EngineUnknown(worldChooser.Opponent, new Dictionary<GameTag, int> {
                    [GameTag.CONTROLLER] = worldChooser.Opponent.PlayerId, [GameTag.ZONE] = (int)EngineZone.REMOVEDFROMGAME }, id);
            }
            AssumeFairOrigins(exact ? source : null, world, sampledOrigins, originCandidates, secretSlots);
            // Masking removed the holder's attachments; restore only the public minions, after every id is final.
            if (publicHand != null)
                foreach (var pair in publicHand.Where(p => p.Value.Captured != null)) {
                    int held = canonicalIds != null && canonicalIds.TryGetValue(pair.Key, out int mapped) ? mapped : pair.Key;
                    var holder = world.IdEntityDic[held]; var controller = holder.Controller;
                    foreach (string captured in pair.Value.Captured)
                        Enchantment.GetInstance(controller, controller.Hero, holder, Cards.FromId(pair.Value.CaptureEffect)).CapturedCard = Cards.FromId(captured);
                }
            if (!exact && worldChooser.Choice != null) RestoreHandPreviews(worldChooser);
#endif
            var result = new FairBotState(world, owner, style, keep, secretCount,
#if ENGINE_SOURCE
                fixedKnowledge ??
#endif
                new SortedOwnDeckKnowledge(known),
                options?.MaterializeOwnDeckTriggers == true, secretSlots);
            result.fallbackEvaluator = options?.FallbackEvaluator;
            result.discards = new PrivateDiscardTally();
            result.deckRoots = rootDeckSlots;
#if ENGINE_SOURCE
            result.opaqueQuestRewards = projectedRewards;
            result.shownTaughtTargets = taughtTargets;
            if (template) result.SharedHistoryPrefix = copy.HistoryFacts;
#endif
            return result;
        }
    }
#if ENGINE_SOURCE
    private static bool StillInDeck(EngineController player, Enchantment map, IPlayable offer, Dictionary<long, string> dredged)
    {
        // 只看选择后已投影的离库记录。匿名离库或同名抽取后无法保证原候选还在。
        var history = player.Game.HistoryFacts.Query;
        foreach (var move in history.Events<ResidenceChangedFact>(history.ThisTurn))
        {
            if (move.ControllerId != player.Id || move.Zone != EngineZone.DECK || move.Entered ||
                move.Sequence <= map[DiscoverRealRules.Residence]) continue;
            if (dredged != null && dredged.TryGetValue(move.Sequence, out string selected))
            {
                if (DiscoverRealRules.VisibleBase(offer.Card) is not { } displayed || selected == displayed.Id) return false;
                continue;
            }
            if (move.EntityId == 0 || !player.Game.IdEntityDic.TryGetValue(move.EntityId, out var shown) ||
                shown.Zone != player.HandZone && shown.Zone != player.GraveyardZone && shown.Zone != player.BoardZone ||
                shown.Card.Id == offer.Card.Id) return false;
        }
        return true;
    }

    internal static void BindDeckOffers(EngineController player, List<(int Id, bool Retained)> offers,
        List<(int Id, int Position)> slots, List<(string Definition, bool Original)> samples,
        Dictionary<int, bool> origins, Random random, int knownTop = 0)
    {
        var game = player.Game;
        var deck = player.DeckZone;
        bool dredge = FairChoiceOrder.IsDredge(player);
        for (int i = 0; i < offers.Count; i++)
        {
            var (id, retained) = offers[i];
            var offer = game.IdEntityDic[id];
            if (offer is EngineUnknown) continue;
            // 不同时刻重复展示同名牌不证明有两张。当前同一组中的每个选项必须独占一格。
            int bound = 0;
            if (retained && player.Choice != null)
                foreach (int pick in player.Choice.Choices)
                {
                    var shown = game.IdEntityDic[pick];
                    if (shown.Zone != deck || !SameDisplay(shown, offer)) continue;
                    bound = pick;
                    break;
                }
            if (retained && bound == 0)
                for (int j = 0; j < i; j++)
                {
                    var earlier = game.IdEntityDic[offers[j].Id];
                    if (!SameDisplay(earlier, offer)) continue;
                    bound = earlier[DiscoverRealRules.BoundEntity];
                    break;
                }
            if (bound == 0)
            {
                // 探底按展示次序对应底部三格，其余候选在模拟牌库中无放回分配。
                int index;
                if (id == knownTop || dredge && !retained)
                {
                    int position = id == knownTop ? deck.Count - 1 : i;
                    index = slots.FindIndex(s => s.Position == position);
                    if (index < 0)
                    {
                        // 已展示的牌不在匿名槽中，只能复用对应位置的同一牌面。
                        if (id != knownTop && position < deck.Count && SameDisplay(deck.ReadSlot(position), offer))
                            offer[DiscoverRealRules.BoundEntity] = deck.ReadSlot(position).Id;
                        continue;
                    }
                }
                else
                {
                    if (slots.Count == 0) continue;
                    index = random.Next(slots.Count);
                }
                var slot = slots[index];
                slots.RemoveAt(index);
                int sample = samples.FindIndex(s => s.Definition == offer.Card.Id);
                origins[slot.Id] = sample >= 0 && samples[sample].Original;
                if (sample >= 0) samples.RemoveAt(sample);
                ReplaceUnknown(game, player, deck.ReadSlot(slot.Position), offer.Card, slot.Position);
                bound = slot.Id;
                DiscoverRealRules.CopyDisplay(game.IdEntityDic[bound], offer);
            }
            if (id == knownTop) continue;
            offer[DiscoverRealRules.BoundEntity] = bound;
            if (!retained) continue;
            offer[DiscoverRealRules.WatchedDefinition] = offer.Card.AssetId;
            offer[DiscoverRealRules.Residence] = checked((int)game.HistoryFacts.Query.LatestResidence(bound, EngineZone.DECK).Sequence);
        }

        static bool SameDisplay(IPlayable a, IPlayable b) => a.Card.Id == b.Card.Id && a.Cost == b.Cost &&
            a.Card.Name == b.Card.Name && a.Card.Races.SequenceEqual(b.Card.Races) &&
            (a is not EngineMinion x || b is not EngineMinion y ||
                x.AttackDamage == y.AttackDamage && x.BaseHealth == y.BaseHealth && x.HasTaunt == y.HasTaunt);
    }

    private static void BindObservedHandOffers(EngineController enemy, List<IPlayable> offers,
        Dictionary<int, PublicHandKnowledge.Card> publicHand)
    {
        // 同名同费的展示不能证明还有第二张。只按公开观察匹配，不读取代理和原件的对应关系。
        var slots = enemy.HandZone.ToList();
        var pending = offers.ToList();
        int hidden = slots.Count - publicHand.Count;
        foreach (bool matchCost in new[] { true, false })
        {
            foreach (var slot in enemy.HandZone)
            {
                if (!matchCost && pending.Count <= hidden) break;
                if (!publicHand.TryGetValue(slot.Id, out var known) || !slots.Contains(slot)) continue;
                var offer = pending.FirstOrDefault(c => c.Card.Id == known.Id && (!matchCost || c.Cost == known.Cost));
                if (offer == null) continue;
                offer[DiscoverRealRules.BoundEntity] = slot.Id;
                slots.Remove(slot);
                pending.Remove(offer);
            }
        }
        foreach (var offer in pending)
        {
            var slot = slots.FirstOrDefault(c => c is EngineUnknown) ?? slots[0];
            offer[DiscoverRealRules.BoundEntity] = slot.Id;
            slots.Remove(slot);
        }
    }

    private const string RoyalInformantRecipe = "b14-h2/royal-informant/v1";
    private const string DejaVuRecipe = "b14-h2/deja-vu/v1";

    private static void RestoreHandPreviews(EngineController chooser)
    {
        var game = chooser.Game;
        var frame = game.Resolution.SuspendedEffect;
        if (frame == null || frame.ControllerId != chooser.Id) return;
        var enemy = chooser.Opponent;
        if (frame.RecipeKey == RoyalInformantRecipe)
        {
            // 密探只展示最右一张，第二项是加费。只绑定已遮罩、重新编号的模拟手牌。
            var offer = game.IdEntityDic[chooser.Choice.Choices[0]];
            if (offer is EngineUnknown) return;
            var slot = enemy.HandZone.Last();
            if (slot is EngineUnknown) ReplaceUnknown(game, enemy, slot, offer.Card);
            var original = game.IdEntityDic[slot.Id];
            DiscoverRealRules.CopyDisplay(original, offer);
            // 展示的是脱离手牌光环的副本。原位仍要受场上费用光环影响。
            foreach (var aura in enemy.HandZone.Auras)
            {
                aura.EntityAdded(original);
                aura.Update();
            }
            PayloadRules.Store(game.IdEntityDic[frame.SourceId], 1, original)[PayloadRules.Link] = original.Id;
        }
        else if (frame.RecipeKey == DejaVuRecipe)
        {
            // 没有展示槽位。只用展示内容重建对手控制的暂存副本。
            foreach (int id in chooser.Choice.Choices)
            {
                var offer = game.IdEntityDic[id];
                if (offer is EngineUnknown) continue;
                var saved = PayloadRules.PrepareCard(enemy, offer.Card);
                DiscoverRealRules.CopyDisplay(saved, offer);
                saved[PayloadRules.Link] = id; // 只关联展示项。投影后两种可见变体可能共用卡号。
                PayloadRules.Bind(game.IdEntityDic[frame.SourceId], 1, saved);
            }
        }
    }

    // Every erased origin gets a fair belief, so origin-reading cards resolve in search instead of failing closed:
    // the owner's sampled deck slots use the sample's origin; a reply view keeps its parent fair view's beliefs;
    // any other hidden actor (masked hand/deck card) is assumed to have started in its controller's deck.
    private static int[] UnknownOriginEntities(EngineGame game)
    {
        var ids = new List<int>();
        var query = game.HistoryFacts.Query;
        for (int id = 0; id < game.IdEntityDic.Capacity; id++)
            if (game.IdEntityDic.RawAt(id) is { } actor && query.KnownOrigin(actor.Id, actor.Controller.Id) == null)
                ids.Add(id);
        return ids.ToArray();
    }

    private static void AssumeFairOrigins(EngineGame parent, EngineGame copy, IReadOnlyDictionary<int, bool> sampled,
        int[] candidates, int[] extraIds)
    {
        var query = copy.HistoryFacts.Query;
        var initial = new List<KeyValuePair<int, int>>();
        var foreign = new List<int>();
        if (candidates == null)
        {
            for (int id = 0; id < copy.IdEntityDic.Capacity; id++) AddOrigin(id);
        }
        else
        {
            foreach (int id in candidates) AddOrigin(id);
            foreach (int id in extraIds) AddOrigin(id);
        }
        copy.HistoryFacts.AssumeOrigins(initial, foreign);

        void AddOrigin(int id)
        {
            var actor = copy.IdEntityDic.RawAt(id);
            if (actor == null || query.KnownOrigin(actor.Id, actor.Controller.Id) != null) return;
            bool started;
            int controller = actor.Controller.Id;
            if (sampled.TryGetValue(actor.Id, out started)) { }
            else if (parent != null && parent.HistoryFacts.Query.KnownOrigin(actor.Id, parent.Player1.Id) is bool first
                && parent.HistoryFacts.Query.KnownOrigin(actor.Id, parent.Player2.Id) is bool second)
            {
                started = first || second;
                controller = first ? copy.Player1.Id : copy.Player2.Id;
            }
            else started = true;
            if (started) initial.Add(new KeyValuePair<int, int>(actor.Id, controller));
            else foreign.Add(actor.Id);
        }
    }
    private static readonly FieldInfo entityCount = typeof(EntityList).GetField("_count", BindingFlags.Instance | BindingFlags.NonPublic);
    private static readonly FieldInfo zoneEntities = typeof(SabberStoneCore.Model.Zones.Zone<IPlayable>).GetField("_entities", BindingFlags.Instance | BindingFlags.NonPublic);
    private static readonly PropertyInfo enchantmentCreator = typeof(Enchantment).GetProperty(nameof(Enchantment.Creator));
    private static readonly PropertyInfo enchantmentTarget = typeof(Enchantment).GetProperty(nameof(Enchantment.Target));
    // A public aura can still refresh onto a neighbour while that neighbour is masked (the hidden card's id is reused),
    // leaving an enchantment whose Target is Unknown: its presence and counters describe a hidden card. Retire every
    // such enchantment the same way Mask retires attachments (structural Unknown, references redacted).
    private static readonly Dictionary<CardClass, string[]> secretPools = new Dictionary<CardClass, string[]>();
    internal static string[] SecretPool(CardClass cardClass)
    {
        lock (secretPools)
        {
            string[] pool;
            if (secretPools.TryGetValue(cardClass, out pool)) return pool;
            var policy = OfflinePoolPolicy.Load();
            pool = SabberStoneCore.CardSets.Client.StandardSets.CollectibleIds.Select(Cards.FromId)
                .Where(card => card != null && card.Implemented && card.IsSecret && card.Class == cardClass && policy.AllowsCard(card))
                .Select(card => card.Id).Distinct(StringComparer.Ordinal).OrderBy(id => id, StringComparer.Ordinal).ToArray();
            secretPools.Add(cardClass, pool);
            return pool;
        }
    }
    private IReadOnlyList<string[]> secretWorlds;
    private bool secretWorldsComplete;
    private double secretWorldPriorMass;
    // A certificate covers every ordered assignment. Overflow still supplies bounded hypotheses to heuristic replay.
    internal IReadOnlyList<string[]> OpponentSecretWorlds()
    {
        var worlds = PlausibleOpponentSecretWorlds(out bool complete, out _);
        return complete ? worlds : null;
    }
    internal IReadOnlyList<string[]> PlausibleOpponentSecretWorlds(out bool complete, out double priorMass)
    {
        if (secretWorlds != null) { complete = secretWorldsComplete; priorMass = secretWorldPriorMass; return secretWorlds; }
        complete = true;
        priorMass = 1;
        if (opponentSecretCount == 0 || Bot.Opponent.SecretZone.Any(c => c.IsSecret)) return Array.Empty<string[]>();
        var prior = CardFrequencies.ForOrEmpty(Bot.Opponent.BaseClass).Where(f => Cards.FromId(f.CardId).IsSecret)
            .ToDictionary(f => f.CardId, f => f.Weight, StringComparer.Ordinal);
        var pool = new HashSet<string>(SecretPool(Bot.Opponent.BaseClass), StringComparer.Ordinal);
        pool.UnionWith(prior.Keys);
        bool broad = game.HistoryFacts.RecordCount > RootHistoryLimit;
        if (broad) complete = false; // The work cap must not turn a partial history into a certificate.
        else {
            var history = game.HistoryFacts.Query;
            var publicCards = history.Events<HistoryCardFact>().Where(f => f.DefinitionKnown).ToArray();
            pool.UnionWith(publicCards.Where(f => f.ControllerId == Bot.Opponent.Id && Cards.FromAssetId(f.DbfId).IsSecret)
                .Select(f => Cards.FromAssetId(f.DbfId).Id));
            var knownNonSecrets = new HashSet<int>(publicCards.Where(f => f.EntityId != 0
                && !Cards.FromAssetId(f.DbfId).IsSecret).Select(f => f.EntityId));
            long firstTurn = history.Events<TurnStartedFact>().Select(f => f.Sequence).DefaultIfEmpty(0).First();
            var hiddenPlays = history.Plays().Where(f => f.ControllerId == Bot.Opponent.Id && !f.DefinitionKnown).ToArray();
            long lastSecretPlay = hiddenPlays.Length == opponentSecretCount ? hiddenPlays.Max(f => f.Sequence) : long.MaxValue;
            // Coin and ordinary hero powers do not create off-class Secrets. Unexplained installation,
            // generation, transfer or shuffle widens to every implemented Secret, including historical sets.
            broad = firstTurn == 0
                || hiddenPlays.Length != opponentSecretCount
                || history.HandEntries().Any(f => f.Sequence > firstTurn && f.Sequence <= lastSecretPlay && f.ControllerId == Bot.Opponent.Id
                    && f.EntryKind == HistoryHandEntryKind.Generated && !knownNonSecrets.Contains(f.EntityId))
                || history.Events<ShuffleOperationFact>().Any(f => f.Sequence > firstTurn && f.Sequence <= lastSecretPlay && f.DestinationControllerId == Bot.Opponent.Id)
                || history.Events<CardTransferredFact>().Any(f => f.ControllerId == Bot.Opponent.Id)
                || publicCards.Any(f => Cards.FromAssetId(f.DbfId).Id == "TIME_860");
        }
        if (broad || pool.Count < opponentSecretCount) pool.UnionWith(AllImplementedSecrets.Value);
        // Priors order work only: even tiny-prior blockers remain in exhaustive certification.
        var ordered = pool.OrderByDescending(id => prior.TryGetValue(id, out double weight) ? weight : 0)
            .ThenBy(id => id, StringComparer.Ordinal).ToArray();
        // Include omitted assignments in the denominator without enumerating them (ordered, distinct weighted draws).
        var mass = new double[opponentSecretCount + 1]; mass[0] = 1;
        foreach (string id in ordered) {
            double weight = prior.TryGetValue(id, out double frequency) ? frequency : .001;
            for (int n = opponentSecretCount; n > 0; n--) mass[n] += mass[n - 1] * weight;
        }
        priorMass = mass[opponentSecretCount];
        for (int n = 2; n <= opponentSecretCount; n++) priorMass *= n;
        var worlds = new List<string[]>();
        var selected = new string[opponentSecretCount];
        bool Visit(int depth)
        {
            if (depth == selected.Length) {
                if (worlds.Count == 128) return false;
                worlds.Add((string[])selected.Clone()); return true;
            }
            foreach (string id in ordered) {
                bool used = false;
                for (int j = 0; j < depth; j++) if (selected[j] == id) used = true;
                if (used) continue;
                selected[depth] = id;
                if (!Visit(depth + 1)) return false;
            }
            return true;
        }
        complete &= Visit(0) && worlds.Count != 0;
        secretWorldsComplete = complete;
        secretWorldPriorMass = priorMass;
        return secretWorlds = worlds;
    }
    private static readonly Lazy<string[]> AllImplementedSecrets = new Lazy<string[]>(() => Cards.All
        .Where(c => c.Implemented && c.IsSecret).Select(c => c.Id).Distinct(StringComparer.Ordinal).ToArray());
    internal FairBotState WithOpponentSecrets(IReadOnlyList<string> secrets, int sample)
    {
        if (secrets.Count != opponentSecretSlots.Length) throw new ArgumentException("Sample must match the reserved Secret slots.", nameof(secrets));
        var state = WithArtificialSeed(sample);
        for (int i = 0; i < secrets.Count; i++) {
            // A null sample occupies a slot without a trigger when the class has too few modeled secrets.
            var actor = EngineEntity.FromCard(state.Bot.Opponent, Cards.FromId(secrets[i] ?? "EX1_287"),
                zone: state.Bot.Opponent.SecretZone, id: opponentSecretSlots[i]);
            if (secrets[i] != null) actor.Card.Power?.Trigger?.Activate(actor);
        }
        return state;
    }
    private static int StableHash(IEnumerable<string> ids, int seed)
    {
        unchecked
        {
            uint hash = 2166136261u ^ (uint)seed;
            foreach (string id in ids) { foreach (char c in id) hash = (hash ^ c) * 16777619u; hash = (hash ^ '|') * 16777619u; }
            return (int)hash;
        }
    }
    private static void SampleOwnSecrets(EngineGame game, int botId, int seed)
    {
        var bot = game.Player1.PlayerId == botId ? game.Player1 : game.Player2;
        var own = bot.SecretZone.Where(card => card.IsSecret).OrderBy(card => card.Id).ToArray();
        if (own.Length == 0) return;
        var pool = SecretPool(bot.BaseClass).ToList();
        var random = new Random(seed);
        foreach (var old in own)
        {
            old.ActivatedTrigger?.Remove(); old.OngoingEffect?.Remove();
            bot.SecretZone.Remove(old);
            var free = pool.Where(id => !bot.SecretZone.Any(c => c.Card.Id == id)).ToList();
            if (free.Count == 0) { bot.SetasideZone.Add(old); Mask(game, bot, old); continue; }
            var fresh = EngineEntity.FromCard(bot, Cards.FromId(free[random.Next(free.Count)]), zone: bot.SecretZone, id: old.Id);
            fresh.Card.Power?.Trigger?.Activate(fresh);
        }
    }
    private static void RedactHiddenTargetEnchantments(EngineGame game, int owner)
    {
        // 对手的手牌会重新编号，留在控制者上的旧绑定会错误命中采样牌。
        var orphans = game.IdEntityDic.Values.OfType<Enchantment>().Where(e => e.Target is EngineUnknown
            || e.Controller.PlayerId != owner && FairCard.IsHandBinding(e.Card.Id)
            || e.Target is IPlayable target && game.IdEntityDic.TryGetValue(target.Id, out var live) && !ReferenceEquals(live, target))
            .ToArray();
        if (orphans.Length == 0) return;
        var replacements = new List<IPlayable>();
        foreach (var actor in orphans)
        {
            actor.ActivatedTrigger?.Remove(); actor.OngoingEffect?.Remove();
            actor.Target.AppliedEnchantments?.Remove(actor);
            if (actor.IsOneTurnActive) game.OneTurnEffectEnchantments.Remove(actor);
            var redacted = new EngineUnknown(actor.Controller, new Dictionary<GameTag, int> {
                [GameTag.CONTROLLER] = actor.Controller.PlayerId, [GameTag.ZONE] = (int)EngineZone.REMOVEDFROMGAME
            }, actor.Id);
            game.IdEntityDic[actor.Id] = redacted;
            replacements.Add(redacted);
        }
        foreach (var actor in game.IdEntityDic.Values.OfType<Enchantment>())
            foreach (var replacement in replacements) actor.RedactReferencesForFairView(replacement);
    }
    private static readonly PropertyInfo effectFrames = typeof(SabberStoneCore.Model.Events.ResolutionScheduler).GetProperty("EffectFrames", BindingFlags.Instance | BindingFlags.NonPublic);
    private static readonly FieldInfo[] assembleBodyFields = new[] { "_number", "_number1" }
        .Select(name => typeof(SabberStoneCore.Model.Effects.EffectFrame).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)).ToArray();
    private static Dictionary<int, int> CanonicalizePrivateActors(EngineGame game, IEnumerable<int> retained)
    {
        var hidden = new List<EngineUnknown>(game.Player1.DeckZone.Count + game.Player2.DeckZone.Count);
        var privateIds = new HashSet<int>();
        var visible = new List<IPlayable>(game.IdEntityDic.Count);
        int maxVisibleId = 3;
        for (int id = 0; id < game.IdEntityDic.Capacity; id++)
        {
            var actor = game.IdEntityDic.RawAt(id);
            if (actor is EngineUnknown unknown) { hidden.Add(unknown); privateIds.Add(id); }
            else if (actor != null) { visible.Add(actor); maxVisibleId = id; }
        }
        var kept = new HashSet<int>(retained);
        var assembleFrames = ((IEnumerable<SabberStoneCore.Model.Effects.EffectFrame>)effectFrames.GetValue(game.Resolution, null))
            .Where(frame => frame.RecipeKey.StartsWith("assemble/", StringComparison.Ordinal)).ToArray();
        foreach (var frame in assembleFrames)
            foreach (var field in assembleBodyFields)
            {
                int id = (int)field.GetValue(frame);
                if (id != 0) kept.Add(id);
            }
        // Public parents may retain anonymous options after leaving play; their clone links must still resolve.
        foreach (var actor in visible)
            if (actor.ChooseOnePlayables is { } branches)
                foreach (var branch in branches)
                    if (branch != null) kept.Add(branch.Id);
        var queuedChoices = new List<Choice>();
        foreach (var player in new[] { game.Player1, game.Player2 })
            for (var choice = player.Choice?.NextChoice; choice != null; choice = choice.NextChoice)
            {
                queuedChoices.Add(choice);
                kept.UnionWith(choice.Choices);
            }
        // Keep only public memberships; private parents' option topology and retired attachments disappear.
        var slots = hidden.Where(c => c.Zone == c.Controller.HandZone || c.Zone == c.Controller.DeckZone
            || kept.Contains(c.Id) || SabberStoneCore.Actions.PayloadRules.IsStored(c)
            || c[SabberStoneCore.Actions.Generic.RetainedSupplier] != 0)
            .OrderBy(c => c.Controller.PlayerId).ThenBy(c => (int)c.Zone.Type).ThenBy(c => c.ZonePosition).ThenBy(c => c.Id).ToArray();
        kept.UnionWith(slots.Select(c => c.Id));
        foreach (var actor in visible.Cast<IEntity>().Concat(new IEntity[] { game, game.Player1, game.Player2 }))
            foreach (var tag in new[] { GameTag.CREATOR, GameTag.DISPLAYED_CREATOR, GameTag.PARENT_CARD,
                GameTag.DARK_GIFT_ENTITY, GameTag.LAST_CARD_PLAYED, GameTag.LAST_CARD_DRAWN })
                if (privateIds.Contains(actor[tag])) actor.NativeTags.Remove(tag);
        foreach (var enchantment in visible.OfType<Enchantment>())
            if (privateIds.Contains(enchantment.Creator.Id)) enchantmentCreator.SetValue(enchantment, enchantment.Controller.Hero, null);
        foreach (var actor in hidden)
        {
            if (!kept.Contains(actor.Id) && actor.Controller.SetasideZone.Contains(actor)) actor.Controller.SetasideZone.Remove(actor);
            game.IdEntityDic.Remove(actor.Id);
        }
        // A trigger registered apart from its owner's ActivatedTrigger (an enchantment's hand trigger: Shifting Scroll,
        // Shadow Reflection) outlived its masked owner; cloning the view then failed to find the owner.
        foreach (var stale in game.Triggers.Where(t => !game.IdEntityDic.ContainsKey(t.SourceId)).ToList()) stale.Remove();
        // EntityList.Remove deliberately leaves its count unchanged; repair the clone's registry before reuse.
        entityCount.SetValue(game.IdEntityDic, visible.Count);
        int next = maxVisibleId + 1;
        var free = new Queue<int>();
        for (int id = 4; id < next; id++)
            if (!game.IdEntityDic.ContainsKey(id)) free.Enqueue(id);
        var ids = new Dictionary<int, int>(slots.Length);
        foreach (var old in slots)
        {
            var tags = old.NativeTags is EntityData data ? new EntityData(data) : new EntityData(old.NativeTags);
            tags.Remove(GameTag.ENTITY_ID);
            var slot = new EngineUnknown(old.Controller, tags, free.Count == 0 ? next++ : free.Dequeue());
            ids.Add(old.Id, slot.Id);
            var members = (IPlayable[])zoneEntities.GetValue(old.Zone);
            int position = Array.IndexOf(members, old);
            if (position >= 0) members[position] = slot;
            slot.Zone = old.Zone;
            slot.ZonePosition = old.ZonePosition;
            game.IdEntityDic[slot.Id] = slot;
        }
        // 遮罩已清空突袭标记。回响仍须在回合末移除对应的匿名手牌。
        if (game.RushMinions.Count != 0) game.RushMinions.RemoveAll(privateIds.Contains);
        for (int i = game.GhostlyCards.Count - 1; i >= 0; i--)
        {
            int id = game.GhostlyCards[i];
            if (ids.TryGetValue(id, out int mapped)) game.GhostlyCards[i] = mapped;
            else if (privateIds.Contains(id)) game.GhostlyCards.RemoveAt(i);
        }
        foreach (var choice in queuedChoices)
            choice.Choices = choice.Choices.Select(id => ids.TryGetValue(id, out int mapped) ? mapped : id).ToList();
        foreach (var frame in assembleFrames)
            foreach (var field in assembleBodyFields)
                if (ids.TryGetValue((int)field.GetValue(frame), out int mapped)) field.SetValue(frame, mapped);
        // Ido's retained-card tag points back to the spell's canonical slot.
        foreach (var actor in visible)
            if (ids.TryGetValue(actor[(GameTag)32120], out int mapped)) actor[(GameTag)32120] = mapped;
        foreach (var actor in visible.Where(c => c.ChooseOnePlayables != null))
            for (int i = 0; i < actor.ChooseOnePlayables.Length; i++)
                if (actor.ChooseOnePlayables[i] != null && ids.TryGetValue(actor.ChooseOnePlayables[i].Id, out int mapped))
                    actor.ChooseOnePlayables[i] = game.IdEntityDic[mapped];
        // Engine spans assume dense ids. Fill only gaps implied by public ids, never private allocation history.
        foreach (int id in free) game.IdEntityDic[id] = new EngineUnknown(game.Player1,
            new Dictionary<GameTag, int> { [GameTag.CONTROLLER] = game.Player1.PlayerId,
                [GameTag.ZONE] = (int)EngineZone.REMOVEDFROMGAME }, id);
        game.SetIndexer(next, game.NextOop);
        return ids;
    }
    private static readonly FieldInfo auraApplied = typeof(SabberStoneCore.Auras.Aura)
        .GetField("AppliedEntityIdCollection", BindingFlags.Instance | BindingFlags.NonPublic);
    // A public aura (the opponent's Sorcerer's Apprentice, Runeforge Haunter) lists the ids it buffed. The masked stand-in
    // carries no aura effects, and canonicalisation later renumbers or drops its id, so the entry would name nothing or
    // another stand-in, and removing the aura threw. The stand-in holds no buff, so the masked id leaves every aura.
    private static void ForgetAuraTarget(EngineGame game, int id)
    {
        for (int i = game.Auras.Count - 1; i >= 0; i--)
        {
            var aura = game.Auras[i];
            // MultiAura.Remove 将容器留到下次更新，模板克隆会先按旧编号重新激活它。
            if (aura is SabberStoneCore.Auras.MultiAura { On: false } && aura.Owner.Id == id)
                game.RemoveAuraAt(i);
            else ForgetAuraTarget(aura, id);
        }
    }

    private static void ForgetAuraTarget(SabberStoneCore.Auras.IAura aura, int id)
    {
        if (aura is SabberStoneCore.Auras.MultiAura multi)
        {
            foreach (var part in multi) ForgetAuraTarget(part, id);
        }
        else if (aura is SabberStoneCore.Auras.Aura)
            ((ICollection<int>)auraApplied.GetValue(aura)).Remove(id);
    }
    private sealed class PrivacyDeck : SabberStoneCore.Model.Zones.DeckZone
    {
        internal PrivacyDeck(EngineController player, IEnumerable<IPlayable> roots) : base(player)
        { _entities = roots.ToArray(); _count = _entities.Length; }
    }
#endif
    internal static void ReplaceUnknown(EngineGame game, EngineController player, IPlayable old, string cardId, int deckPosition = -1)
    {
        var card = Cards.FromId(cardId);
        if (card == null || card.Type == CardType.INVALID) throw new ArgumentException("Unknown sampled card: " + cardId);
        ReplaceUnknown(game, player, old, card, deckPosition);
    }
    private static IPlayable CreateReplacement(EngineGame game, EngineController player, IPlayable old, Card card)
    {
#if ENGINE_SOURCE
        var tags = new EntityData(4);
#else
        var tags = new Dictionary<GameTag, int>();
#endif
        tags[GameTag.CONTROLLER] = player.PlayerId;
        tags[GameTag.ZONE] = (int)old.Zone.Type;
        tags[GameTag.ZONE_POSITION] = old.ZonePosition + 1;
        var replacement = EngineEntity.FromCard(player, card, tags, id: old.Id);
        if (replacement.ChooseOnePlayables != null)
        {
            // Fixed-id construction expects existing branches. Let the engine resolve fresh options, then bind them to the retained id.
            var fresh = EngineEntity.FromCard(player, card);
            replacement.ChooseOnePlayables = fresh.ChooseOnePlayables;
            foreach (var option in replacement.ChooseOnePlayables)
            {
                option[GameTag.CREATOR] = replacement.Id;
                option[GameTag.PARENT_CARD] = replacement.Id;
            }
            // EntityList.Remove leaves a counted hole; keep an inert placeholder for subsequent clones.
            game.IdEntityDic[fresh.Id] = new EngineUnknown(player, new Dictionary<GameTag, int> {
                [GameTag.CONTROLLER] = player.PlayerId, [GameTag.ZONE] = (int)EngineZone.REMOVEDFROMGAME }, fresh.Id);
        }
        return replacement;
    }
    private static void ReplaceUnknown(EngineGame game, EngineController player, IPlayable old, Card card, int deckPosition = -1)
    {
        var replacement = CreateReplacement(game, player, old, card);
        if (old.Zone == player.HandZone) player.HandZone.ChangeEntity(old, replacement);
        else if (old.Zone == player.SetasideZone) player.SetasideZone.ChangeEntity(old, replacement);
        else
        {
            // Projected hidden cards have no residence identity; a real deck actor needs a fresh one before it can leave.
            for (int i = 0; deckPosition < 0 && i < player.DeckZone.Count; i++)
                if (ReferenceEquals(
#if ENGINE_SOURCE
                    player.DeckZone.ReadSlot(i),
#else
                    player.DeckZone[i],
#endif
                    old)) deckPosition = i;
#if ENGINE_SOURCE
            player.DeckZone.ReplaceSampledCard(deckPosition, old, replacement);
#else
            player.DeckZone.Remove(old);
            player.DeckZone.Add(replacement, deckPosition);
#endif
        }
        replacement.ZonePosition = old.ZonePosition;
    }
    private FairFacts facts;
    public FairFacts Facts => facts ?? (facts = new FairFacts(game, Bot, opponentSecretCount, ownDeckKnowledge,
        opaqueQuestRewards, deckRoots, CountMaskedOpponentSecrets()));

    private int CountMaskedOpponentSecrets()
    {
#if ENGINE_SOURCE
        // A sampled slot becomes a real entity. FairPlayer counts it only while it is in the Secret zone.
        int count = 0;
        foreach (int id in opponentSecretSlots)
            if (game.IdEntityDic.TryGetValue(id, out var card) && card is EngineUnknown) count++;
        return count;
#else
        return opponentSecretSlots.Length;
#endif
    }
    public double Evaluate(IStateEvaluator evaluator) => evaluator == null ? Evaluate() : evaluator.Evaluate(Facts);
    private FairBotState CloneForSameDecision(EngineGame clone)
    {
        var state = new FairBotState(clone, owner, style, RewindKeep, opponentSecretCount,
            ownDeckKnowledge, materializeOwnDeckTriggers, opponentSecretSlots);
#if ENGINE_SOURCE
        state.shownTaughtTargets = shownTaughtTargets;
        state.waitingForRewind = waitingForRewind;
#endif
        return InheritReporter(state);
    }
    // Each worker owns its lazy facts/options, game and RNG; callbacks drain on the pumping thread.
    // Fork on the thread that owns this state: tag arrays are shared copy-on-write, so a write during the fork would reach the fork.
    internal FairBotState ForkForSearch(Action<string> reporter)
    {
#if ENGINE_SOURCE
        var copy = CloneForSameDecision(game.CloneExact());
        copy.FaultReporter = reporter;
        return copy;
#else
        throw new NotSupportedException("Independent search workers require the source engine.");
#endif
    }
    // Sample indices derive distinct seeds from the fair simulation's artificial root seed, never live RNG.
    public FairBotState WithArtificialSeed(int sampleIndex)
    {
#if ENGINE_SOURCE
        var clone = game.CloneExact();
        clone.SetRandomSeed(unchecked((int)game.Seed + sampleIndex * (int)0x9E3779B9u));
        if (materializeOwnDeckTriggers) (clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2).DeckZone.Shuffle();
        return CloneForSameDecision(clone);
#else
        // The vendor clone retains the authoritative root Seed, so it cannot safely derive fair samples.
        throw new NotSupportedException("Artificial seed samples require the source engine.");
#endif
    }
    public FairBotState DeterminizeOwnDeck(int sampleIndex)
    {
#if ENGINE_SOURCE
        var clone = game.CloneExact();
        int seed = unchecked((int)game.Seed + (sampleIndex + 1) * (int)0x9E3779B9u);
        clone.SetRandomSeed(seed);
        var own = clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2;

        var remaining = new SortedDictionary<string, int>(StringComparer.Ordinal);
        if (ownDeckKnowledge != null)
            foreach (var pair in ownDeckKnowledge)
                remaining.Add(pair.Key, pair.Value);

        // The fair clone may already contain sampled or observer-known cards.
        // Reserve those copies so unknown slots can only use the remaining multiset.
        foreach (var card in own.DeckZone.Where(c => !(c is EngineUnknown)))
            if (remaining.TryGetValue(card.Card.Id, out int count) && count > 0)
                remaining[card.Card.Id] = count - 1;
        var deckCards = remaining.SelectMany(pair => Enumerable.Repeat(pair.Key, Math.Max(0, pair.Value))).ToList();
        var random = new System.Random(seed);
        for (int i = deckCards.Count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (deckCards[i], deckCards[j]) = (deckCards[j], deckCards[i]);
        }

        var unknownSlots = own.DeckZone.Where(c => c is EngineUnknown).ToArray();
        for (int i = 0; i < Math.Min(unknownSlots.Length, deckCards.Count); i++)
            ReplaceUnknown(clone, own, unknownSlots[i], deckCards[i]);
        own.DeckZone.Shuffle();
        return CloneForSameDecision(clone);
#else
        throw new NotSupportedException("Own-deck samples require the source engine.");
#endif
    }

    public FairBotState Determinize(IReadOnlyList<string> opponentHand, int seed)
    {
        if (opponentHand == null || opponentHand.Count != Bot.Opponent.HandZone.Count(c => c is EngineUnknown))
            throw new ArgumentException("Sample must match the masked opponent hand.", nameof(opponentHand));
#if ENGINE_SOURCE
        var clone = game.CloneExact();
#else
        var clone = game.Clone(logging:false, resetRandomSeed:false, history:false);
#endif
        clone.SetRandomSeed(seed);
        var enemy = (clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2).Opponent;
        var slots = enemy.HandZone.Where(c => c is EngineUnknown).ToArray();
        for (int i = 0; i < slots.Length; i++) ReplaceUnknown(clone, enemy, slots[i], opponentHand[i]);
        return CloneForSameDecision(clone);
    }
    internal CardClass ReplyClass => Bot.Opponent.BaseClass;
#if ENGINE_SOURCE
    internal TriggerEvidence OwnEvidence => TriggerEvidence.Of(game, Bot);
    internal TriggerEvidence OpponentEvidence => TriggerEvidence.Of(game, Bot.Opponent);
#else
    internal TriggerEvidence OwnEvidence => default(TriggerEvidence);
    internal TriggerEvidence OpponentEvidence => default(TriggerEvidence);
#endif
    internal IReadOnlyList<FairCard> ForReplyHand(FairFacts leaf)
    {
        var known = leaf.Own.Hand.Where(c => !c.Unknown).ToDictionary(c => c.EntityId);
        // Masked snapshots hide ids; join only inside the already-fair simulation.
        return Bot.Opponent.HandZone.Select(c => c is EngineUnknown && known.TryGetValue(c.Id, out var card)
            ? card : new FairCard(c)).ToArray();
    }
    internal bool HasOwnSecrets => Bot.SecretZone.Any(c => c.IsSecret);
    internal bool HasPendingChoice => RewindKeep != null || Bot.Choice != null;
    // 强制攻击或自动结束回合后的回溯可让非回合方作答。只交接决策权，不改变回合归属。
    internal bool OwnsDecision
    {
        get
        {
#if ENGINE_SOURCE
            if (RewindKeep != null) return true;
            if (waitingForRewind) return false;
            if (game.CurrentPlayer.Choice == null && game.CurrentOpponent.Choice?.ChoiceType is ChoiceType.GENERAL or ChoiceType.TARGET)
                return game.CurrentOpponent.PlayerId == owner;
#endif
            return game.CurrentPlayer.PlayerId == owner;
        }
    }

    internal bool TryGetDecisionTasks(out List<PlayerTask> tasks)
    {
        tasks = CanExpand ? DecisionTasks(Bot) : null;
        return tasks != null;
    }

    private List<PlayerTask> DecisionTasks(EngineController player)
    {
#if ENGINE_SOURCE
        if (retry != null)
            return new List<PlayerTask> { ChooseTask.Pick(player, retry.Attempt.RewindEntityId),
                ChooseTask.Pick(player, retry.Attempt.KeepEntityId) };
        if (player != player.Game.CurrentPlayer)
            return player.Choice.Choices.Select(id => (PlayerTask)ChooseTask.Pick(player, id)).ToList();
        return WithShownTargets(player.Options());
#else
        return player.Options();
#endif
    }

#if ENGINE_SOURCE
    private List<PlayerTask> WithShownTargets(List<PlayerTask> legal)
    {
        if (shownTaughtTargets == null) return legal;
        foreach (var pair in shownTaughtTargets)
        {
            // 隐去法术后的引擎仍负责费用、锁定和落位。沿用目标在外、落位在内的原顺序。
            bool Placement(PlayerTask t) => t is PlayCardTask { ActionTarget: null } && t.Source.Id == pair.Key;
            int index = legal.FindIndex(Placement);
            if (index < 0) continue;
            var slots = legal.FindAll(Placement);
            legal.RemoveAll(Placement);
            foreach (int target in pair.Value)
                foreach (PlayCardTask slot in slots)
                    legal.Insert(index++, PlayCardTask.Any(slot.Controller, slot.Source, slot.Game.IdEntityDic[target],
                        slot.ZonePosition, slot.ChooseOne, skipPrePhase: true));
        }
        return legal;
    }

    internal List<PlayerTask> OptionsForAction(EngineController player, BotAction action, bool narrow = false)
    {
        if (action.Type == PlayerTaskType.PLAY_CARD && shownTaughtTargets?.ContainsKey(action.Source) == true)
            return WithShownTargets(player.OptionsForAction(action.Type, action.Source));
        return narrow ? player.OptionsForAction(action.Type, action.Source, action.Target, action.ChooseOne, action.Position)
            : player.OptionsForAction(action.Type, action.Source);
    }
#endif

    internal bool IsTerminal => game.State == EngineState.COMPLETE;
    // Only inspect the already-redacted game. Unknown mechanisms/evaluators take the projection path.
    internal bool NeedsEndpointProjection(DeckPlanEvaluator evaluator, bool legacy = false)
    {
        if (HasPendingChoice || IsTerminal || !OwnsDecision) return false;
#if ENGINE_SOURCE
        if (!legacy && (evaluator == null || evaluator.BoundaryChangesValue(Facts))) return true;
        if (!game.TaskQueue.IsEmpty || game.Resolution.HasSuspendedEffect || game.OneTurnEffects.Count != 0 || game.OneTurnEffectEnchantments.Count != 0
            || game.GhostlyCards.Count != 0 || game.SummonedMinions.Count != 0 || game.DeadMinions.Count != 0 || game.DeadBoardObjects.Count != 0
            || game.Auras.Count != 0 || SabberStoneCore.Actions.TurnQueueRules.Active(game)
            || SabberStoneCore.Actions.CostRules.HasTurnExpiry(game, game.Turn)) return true;
        // Draw/zone listeners can fire on the opponent's ordinary unknown draw, too.
        foreach (var channel in BoundaryChannels)
            if (game.TriggerManager.Events.GetSubscriptions(channel).Count != 0) return true;
        foreach (var player in new[] { Bot, Bot.Opponent }) {
            if (player.OverloadOwed != 0 || player.OverloadLocked != 0 || player.TemporaryMana != 0
                || player.NumTurnsLeft > 1 || player.TemporusFlag || player.SecretZone.Count != 0
                || player.SecretZone.Auras.Count != 0 || player.BoardZone.HasLocations
                || player.Hero.IsFrozen || player.Hero.ToBeDestroyed || player.Hero.Health <= 0
                || HasBoundaryState(player) || HasBoundaryState(player.Hero) || HasBoundaryState(player.Hero.HeroPower)
                || player.Hero.Weapon != null && (player.Hero.Weapon.ToBeDestroyed || player.Hero.Weapon.Durability <= 0
                    || HasBoundaryState(player.Hero.Weapon))) return true;
            foreach (var minion in player.BoardZone)
                if (minion.IsFrozen || minion.IsDormant || minion.ToBeDestroyed || minion.Health <= 0
                    || HasBoundaryState(minion)) return true;
            foreach (var card in player.HandZone)
                if (HasBoundaryState(card) || card.Card.HandProgress != null || card.Card.Shatter != null
                    || card.Power?.Aura != null) return true;
        }
        // No identity peek: masked opponent deck cards have no effects. Empty deck means fatigue.
        if (Bot.Opponent.DeckZone.Count == 0 || Bot.Opponent.DeckZone.Any(c => !(c is EngineUnknown))) return true;
        return false;
#else
        return true;
#endif
    }
#if ENGINE_SOURCE
    private static readonly string[] BoundaryChannels = {
        nameof(TriggerManager.EndTurnTrigger), nameof(TriggerManager.TurnStartTrigger),
        nameof(TriggerManager.DrawTrigger), nameof(TriggerManager.ZoneTrigger), nameof(TriggerManager.DiscardTrigger)
    };
    private static bool HasBoundaryState(IEntity entity) =>
        (entity.AppliedEnchantments?.Count ?? 0) != 0
        // Custom rule state lives in tags; unfamiliar state is never certified quiet.
        || entity.NativeTags.Any(t => t.Value != 0 && (int)t.Key >= 30000)
        || entity[SabberStoneCore.Actions.TemporaryRules.Temporary] != 0;
#endif
    internal double EndpointFailureValue(double value, DeckPlanEvaluator evaluator)
    {
        // Uncertainty policy: retain current value unless expiry is demonstrable. Unknown triggers,
        // Deathrattles and learned-value interactions are not estimated by this fallback.
        double credit = 0;
#if ENGINE_SOURCE
        foreach (var minion in Bot.BoardZone) {
            var card = Facts.Own.Board.First(c => c.EntityId == minion.Id);
            bool dies = minion.ActivatedTrigger?.UnconditionallyDestroysAtTurnEnd(minion) == true
                || minion.AppliedEnchantments?.Any(e => e.ActivatedTrigger?.UnconditionallyDestroysAtTurnEnd(minion) == true) == true;
            if (dies) {
                credit += evaluator == null ? Math.Max(0, BoardValue(minion)) : evaluator.FriendlyBoardCredit(card);
                continue;
            }
            long attack = 0;
            foreach (var entry in game.OneTurnEffects) {
                if (entry.entityId != minion.Id || entry.effect.Tag != GameTag.ATK) continue;
                if (entry.effect.Operator == SabberStoneCore.Enchants.EffectOperator.ADD) attack += entry.effect.Value;
                else if (entry.effect.Operator == SabberStoneCore.Enchants.EffectOperator.SUB) attack -= entry.effect.Value;
            }
            // Only reversible additive Attack is proven here; retain value for unfamiliar effect operators.
            int expiring = (int)Math.Min(minion.AttackDamage, Math.Max(0, attack));
            credit += evaluator == null ? expiring * 2.2
                - (minion.IsFrozen ? Math.Min(6, minion.AttackDamage) - Math.Min(6, minion.AttackDamage - expiring) : 0)
                : evaluator.FriendlyAttackCredit(card, expiring);
        }
#endif
        return Math.Max(-998000, value - credit);
    }
    internal BotAction ReplyEndTurnAction => BotAction.From(EndTurnTask.Any(Bot));
#if ENGINE_SOURCE
    private static readonly PropertyInfo historyRecorder = typeof(EngineGame).GetProperty("Facts", BindingFlags.Instance | BindingFlags.NonPublic);
    private static readonly MethodInfo recordResidence = historyRecorder.PropertyType
        .GetMethod("Residence", BindingFlags.Instance | BindingFlags.NonPublic);
#endif
    internal FairBotState ForReplyEndTurn()
    {
        if (IsTerminal || game.CurrentPlayer.PlayerId != owner || !OwnsDecision) return this;
        // Unknown draws prohibit expansion, but ending the turn requires no private card identity.
        if (HasPendingChoice) throw new InvalidOperationException("Cannot end a pending choice.");
        return Apply(BotAction.From(EndTurnTask.Any(Bot)));
    }
    public FairBotState ForReply(bool sampleSecrets = false, bool keepDeckOrder = false)
    {
        if (game.CurrentPlayer.PlayerId == owner || game.State == EngineState.COMPLETE)
            throw new InvalidOperationException("Reply view requires the opponent turn after END_TURN.");
#if ENGINE_SOURCE
        var clone = game.CloneExact();
#else
        var clone = game.Clone(logging:false, resetRandomSeed:false, history:false);
#endif
        var enemy = (clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2).Opponent;
        var samples = enemy.HandZone.ToArray();
        if (samples.Any(c => c is EngineUnknown)) throw new InvalidOperationException("Reply hand must be determinized first.");
        // These are already fair samples. Keep their residence: Remove/Add runs quest and reward mechanics.
#if ENGINE_SOURCE
        // Close anonymous history, then give the new viewer fresh belief residences. No zone callbacks run.
        foreach (var card in samples) recordResidence.Invoke(historyRecorder.GetValue(clone, null), new object[] { card, EngineZone.HAND, false });
#endif
        bool ownSecrets = materializeOwnDeckTriggers
            && (clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2).SecretZone.Any(card => card.IsSecret);
        // The replier's opponent is the bot. Opponent (human) Secrets were removed when the root view was built, so any
        // Secret left on the bot's side is the bot's own: keep it when the root kept own Secrets (golden path).
        var reply = CreateCore(clone, enemy.PlayerId, 0, style,
            new FairOptions { RemoveOpponentSecrets = !ownSecrets, KeepOpponentSecrets = ownSecrets,
                MaterializeOwnDeckTriggers = materializeOwnDeckTriggers, KeepDeckOrder = keepDeckOrder }, true);
        InheritReporter(reply);
#if ENGINE_SOURCE
        foreach (var card in reply.Bot.HandZone) recordResidence.Invoke(historyRecorder.GetValue(reply.game, null), new object[] { card, EngineZone.HAND, true });
        // Policy gets a class belief; the separate outcome replay retains the bot's actual known Secret.
        // Both paths start from the same determinized hand and artificial seed.
        if (ownSecrets && sampleSecrets) SampleOwnSecrets(reply.game, owner, StableHash(samples.Select(c => c.Card.Id), unchecked((int)game.Seed)));
#endif
        return reply;
    }
    private SortedOwnDeckKnowledge AfterDepartures(EngineGame clone)
    {
        SortedOwnDeckKnowledge known = null;
        if (ownDeckKnowledge.Count != 0)
        {
            var next = clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2;
            var deck = Bot.DeckZone;
#if ENGINE_SOURCE
            if (deck.SharesSlots(next.DeckZone)) return null;
            for (int i = 0; i < deck.Count; i++)
                if (deck.ReadSlot(i) is { } card && card is not EngineUnknown)
                    RemoveDepartedCard(next, card.Id, card.Card.Id, ref known);
#else
            for (int i = 0; i < deck.Count; i++)
                if (!(deck[i] is EngineUnknown)) RemoveDepartedCard(next, deck[i].Id, deck[i].Card.Id, ref known);
#endif
        }
        return known;
    }

#if ENGINE_SOURCE
    private static Dictionary<int, string> VisibleReturns(EngineController player, PlayerTask task)
    {
        if (task is TradeCardTask) return new Dictionary<int, string> { [task.Source.Id] = task.Source.Card.Id };
        if (task is not ChooseTask || player.Choice == null) return null;
        Dictionary<int, string> offers = null;
        foreach (int id in player.Choice.Choices)
        {
            var offer = player.Game.IdEntityDic[id];
            if (offer is not EngineUnknown && offer.Controller == player &&
                offer.Zone?.Type is EngineZone.HAND or EngineZone.SETASIDE)
                (offers ??= new Dictionary<int, string>())[id] = offer.Card.Id;
        }
        return offers;
    }

    private SortedOwnDeckKnowledge AfterSpellCopies(EngineController player, int source, int dbf, int size,
        SortedOwnDeckKnowledge known)
    {
        var packets = player.Game.PowerHistory.Full;
        int added = 0;
        foreach (var packet in packets)
            if (packet is SabberStoneCore.Kettle.PowerHistoryBlockStart { BlockType: BlockType.POWER } power &&
                power.Source == source)
                added += OwnDeckLedger.GeneratedSlots(packets, power, player.PlayerId).Count();
        if (added == 0) return known;
        var copies = OwnDeckLedger.KnownCopies(ownDeckKnowledge.SelectMany(p => Enumerable.Repeat(p.Key, p.Value)),
            size, added, OwnDeckLedger.CopyKind(dbf));
        if (copies.Count == 0) return known;
        var updated = new Dictionary<string, int>(known ?? ownDeckKnowledge, StringComparer.Ordinal);
        foreach (string id in copies)
        {
            updated.TryGetValue(id, out int count);
            updated[id] = count + 1;
        }
        return new SortedOwnDeckKnowledge(updated);
    }

    private SortedOwnDeckKnowledge AfterReturns(EngineController player, long cursor, Dictionary<int, string> offers,
        int nab, SortedOwnDeckKnowledge known)
    {
        // JAIL_225 伤害触发可先洗入其他卡，只认由施法者公开展示的副本。
        if (nab != 0)
        {
            foreach (var show in player.Game.PowerHistory.Full.OfType<SabberStoneCore.Kettle.PowerHistoryShowEntity>())
            {
                var tags = show.Entity.Tags;
                if (tags.TryGetValue(GameTag.DISPLAYED_CREATOR, out int creator) && creator == nab &&
                    tags.TryGetValue(GameTag.CONTROLLER, out int seat) && seat == player.PlayerId &&
                    tags.TryGetValue(GameTag.ZONE, out int zone) && zone == (int)EngineZone.DECK &&
                    !string.IsNullOrEmpty(show.Entity.Name))
                    (offers ??= new Dictionary<int, string>())[show.Entity.Id] = show.Entity.Name;
            }
        }
        var history = player.Game.HistoryFacts;
        Dictionary<string, int> updated = null;
        for (long i = cursor + 1; i <= history.RecordCount; i++)
        {
            if (history.RecordAt(i) is not ResidenceChangedFact { Zone: EngineZone.DECK, Entered: true } move ||
                move.ControllerId != player.Id || move.EntityId == 0 ||
                !player.Game.IdEntityDic.TryGetValue(move.EntityId, out var entity) || entity.Zone != player.DeckZone) continue;
            if (history.BoardReturns?.TryGetValue(move.Sequence, out var definition) != true &&
                (offers == null || !offers.Remove(move.EntityId, out definition))) continue;
            if (history.Query.LatestResidence(move.EntityId, EngineZone.DECK) != move) continue;
            updated ??= new Dictionary<string, int>(known ?? ownDeckKnowledge, StringComparer.Ordinal);
            updated.TryGetValue(definition, out int count);
            updated[definition] = count + 1;
        }
        return updated == null ? known : new SortedOwnDeckKnowledge(updated);
    }
#endif

    private void RemoveDepartedCard(EngineController next, int id, string definition, ref SortedOwnDeckKnowledge known)
    {
#if ENGINE_SOURCE
        if ((uint)id < (uint)next.Game.IdEntityDic.Capacity && next.Game.IdEntityDic.RawAt(id) is { } actor &&
            actor.Zone?.Type == EngineZone.DECK && actor.Controller.Id == next.Id) return;
#endif
        if (!(known ?? ownDeckKnowledge).ContainsKey(definition)) return;
        for (int i = 0; i < next.DeckZone.Count; i++)
            if (
#if ENGINE_SOURCE
                next.DeckZone.ReadSlot(i).Id
#else
                next.DeckZone[i].Id
#endif
                == id) return;
        known = (known ?? ownDeckKnowledge as SortedOwnDeckKnowledge ?? new SortedOwnDeckKnowledge(ownDeckKnowledge))
            .Departed(definition);
    }

    private FairBotState WithDeckKnowledge(EngineGame clone, SortedOwnDeckKnowledge known)
    {
        return InheritReporter(new FairBotState(clone, owner, style, null, opponentSecretCount,
            known ?? ownDeckKnowledge, materializeOwnDeckTriggers, opponentSecretSlots));
    }
#if ENGINE_SOURCE
    private sealed class MaskBatch
    {
        private readonly EngineGame game;
        internal readonly Dictionary<int, List<IPlayable>> Children = new Dictionary<int, List<IPlayable>>();
        internal readonly List<Enchantment> Enchantments = new List<Enchantment>();
        internal MaskBatch(EngineGame game)
        {
            this.game = game;
            for (int id = 0; id < game.IdEntityDic.Capacity; id++)
            {
                var actor = game.IdEntityDic.At(id);
                if (actor == null) continue;
                if (actor is Enchantment enchantment) Enchantments.Add(enchantment);
                int parent = actor[GameTag.PARENT_CARD];
                if (parent == 0) continue;
                if (!Children.TryGetValue(parent, out var children)) Children[parent] = children = new List<IPlayable>();
                children.Add(actor);
            }
        }

        internal void RebindBranches()
        {
            for (int id = 0; id < game.IdEntityDic.Capacity; id++)
            {
                var branches = game.IdEntityDic.At(id)?.ChooseOnePlayables;
                if (branches == null) continue;
                for (int i = 0; i < branches.Length; i++) branches[i] = game.IdEntityDic[branches[i].Id];
            }
        }
    }
#endif
    private static void Mask(EngineGame game, EngineController player, IPlayable old
#if ENGINE_SOURCE
        , MaskBatch batch = null
#endif
        )
    {
#if ENGINE_SOURCE
        if (game.IdEntityDic[old.Id] is EngineUnknown) return;
        bool standalone = batch == null;
        batch = batch ?? new MaskBatch(game);
        batch.Children.TryGetValue(old.Id, out var children);
#endif
        old.ActivatedTrigger?.Remove();
#if ENGINE_SOURCE
        old.OngoingEffect?.Remove();
        // Include retired actors: their cached references still reveal the old definition and counters.
        List<Enchantment> attachments = null;
        if (batch.Enchantments.Count != 0)
        {
            int before;
            do
            {
                before = attachments?.Count ?? 0;
                foreach (var actor in batch.Enchantments)
                    if (ReferenceEquals(game.IdEntityDic.At(actor.Id), actor)
                        && (actor.Target.Id == old.Id || attachments?.Exists(a => a.Id == actor.Target.Id) == true)
                        && attachments?.Contains(actor) != true)
                        (attachments ?? (attachments = new List<Enchantment>())).Add(actor);
            } while ((attachments?.Count ?? 0) != before);
        }
        // Keep the public schedule, but never the opponent's private ignition target.
        var fires = old.Zone == player.HandZone
            ? old.AppliedEnchantments?.Where(a => a.Card.Id == "CATA_EVENT_001e").ToArray() ?? Array.Empty<Enchantment>()
            : Array.Empty<Enchantment>();
        if (fires.Length != 0) attachments?.RemoveAll(a => fires.Contains(a));
        if (attachments != null) foreach (var actor in attachments)
        {
            if (actor.Target.AppliedEnchantments?.Contains(actor) == true) actor.Remove();
            else { actor.ActivatedTrigger?.Remove(); actor.OngoingEffect?.Remove(); }
        }
#endif
#if ENGINE_SOURCE
        var tags = new EntityData(4) { [GameTag.CONTROLLER] = player.PlayerId,
#else
        var tags = new Dictionary<GameTag, int> { [GameTag.CONTROLLER] = player.PlayerId,
#endif
            [GameTag.ZONE] = old[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME
                ? (int)EngineZone.REMOVEDFROMGAME : (int)old.Zone.Type,
            [GameTag.ZONE_POSITION] = old.Zone == player.HandZone || old.Zone == player.DeckZone ? old.ZonePosition + 1 : 0 };
#if ENGINE_SOURCE
        // Retain only pair structure; RedactIllusions samples Value after all private identities are erased.
        if (SabberStoneCore.Actions.PayloadRules.IsStored(old)
            && old[SabberStoneCore.Actions.PayloadRules.Key] == SabberStoneCore.Actions.NativeTailRules.IllusionKey)
            foreach (var tag in new[] { SabberStoneCore.Actions.PayloadRules.Owner, SabberStoneCore.Actions.PayloadRules.Key,
                SabberStoneCore.Actions.PayloadRules.Policy, SabberStoneCore.Actions.PayloadRules.Link,
                SabberStoneCore.Actions.PayloadRules.Recipient, SabberStoneCore.Actions.PayloadRules.Stored })
                tags[tag] = old[tag];
        // Preserve anonymous return links and order, never the stored minion's identity or state.
        if (SabberStoneCore.Actions.PayloadRules.IsStored(old)
            && old[SabberStoneCore.Actions.PayloadRules.Key] == SabberStoneCore.Actions.HandTimelineRules.RuniKey)
            foreach (var tag in new[] { SabberStoneCore.Actions.PayloadRules.Owner, SabberStoneCore.Actions.PayloadRules.Key,
                SabberStoneCore.Actions.PayloadRules.Value, SabberStoneCore.Actions.PayloadRules.Stored })
                tags[tag] = old[tag];
#endif
        var hidden = new EngineUnknown(player, tags, old.Id);
#if ENGINE_SOURCE
        // Keep source-bound lifetime without retaining the hidden card's definition or effects.
        if (old[SabberStoneCore.Actions.Generic.RetainedSupplier] != 0)
            hidden[SabberStoneCore.Actions.Generic.RetainedSupplier] = old[SabberStoneCore.Actions.Generic.RetainedSupplier];
#endif
        if (old.Zone == player.DeckZone) player.DeckZone.ChangeEntity(old, hidden);
        else if (old.Zone == player.HandZone) player.HandZone.ChangeEntity(old, hidden);
        else if (player.SetasideZone.Contains(old)) player.SetasideZone.ChangeEntity(old, hidden);
        else hidden.Zone = old.Zone;
        game.IdEntityDic[old.Id] = hidden;
#if ENGINE_SOURCE
        ForgetAuraTarget(game, old.Id);
        // 遮罩已移除临时属性，回合末不能再按可能被复用的旧编号撤销。
        for (int i = game.OneTurnEffects.Count - 1; i >= 0; i--)
            if (game.OneTurnEffects[i].entityId == old.Id) game.OneTurnEffects.RemoveAt(i);
        if (fires.Length != 0)
        {
            if (player.AppliedEnchantments == null) player.AppliedEnchantments = new List<Enchantment>();
            foreach (var fire in fires)
            {
                old.AppliedEnchantments.Remove(fire);
                fire.RedactReferencesForFairView(hidden);
                enchantmentTarget.SetValue(fire, player, null);
                fire[GameTag.ATTACHED] = player.Id;
                player.AppliedEnchantments.Add(fire);
            }
        }
        if (attachments != null) foreach (var actor in attachments)
        {
            // Keep structural identities for any surviving creator links, without retaining an attachment.
            var redacted = new EngineUnknown(actor.Controller, new Dictionary<GameTag, int> {
                [GameTag.CONTROLLER] = actor.Controller.PlayerId, [GameTag.ZONE] = (int)EngineZone.REMOVEDFROMGAME
            }, actor.Id);
            game.IdEntityDic[actor.Id] = redacted;
        }
        foreach (var actor in batch.Enchantments)
        {
            if (!ReferenceEquals(game.IdEntityDic.At(actor.Id), actor)) continue;
            actor.RedactReferencesForFairView(hidden);
            if (attachments != null) foreach (var attachment in attachments)
                actor.RedactReferencesForFairView(game.IdEntityDic[attachment.Id]);
        }
        // A hidden definition must not survive in its Choose One/Either Side descendants.
        if (children != null) foreach (var child in children) Mask(game, child.Controller, child, batch);
        if (standalone) batch.RebindBranches();
#endif
    }
    // shortcut: stop on an unknown draw/choice; replan when revealed. Only the eight curated decks are supported.
    public bool CanExpand => !IsTerminal && OwnsDecision
        && !Bot.HandZone.Any(c => c is EngineUnknown)
#if ENGINE_SOURCE
        && !(Bot.Choice?.Choices.Any(id => game.IdEntityDic[id] is EngineUnknown hidden && hidden.Zone != Bot.DeckZone) ?? false)
#endif
        ;
#if ENGINE_SOURCE
    internal bool HasLocationHand => Bot.HandZone.Any(card => card is BoardObject);
    internal bool IsLocation(int id) => game.IdEntityDic.TryGetValue(id, out var entity) && entity is BoardObject;
#endif
    private BotAction[] RewindActions()
    {
#if ENGINE_SOURCE
        if (retry != null) return new[] { retry.Action, RewindKeep };
#endif
        return new[] { RewindKeep };
    }
    public BotAction[] Actions => RewindKeep != null ? RewindActions() : TryGetDecisionTasks(out var tasks)
        ? tasks.Select(BotAction.From).ToArray() : Array.Empty<BotAction>();
    public BotAction[] OrderedActions => RewindKeep != null ? RewindActions() : TryGetDecisionTasks(out var tasks)
        ? tasks.OrderByDescending(LocalBot.Score).ThenBy(t => BotAction.From(t).ToString(), StringComparer.Ordinal)
            .Select(BotAction.From).ToArray() : Array.Empty<BotAction>();
    public FairBotState Apply(BotAction action) => ApplyCore(action, legal: false, consume: false);
    internal FairBotState ApplyLegal(BotAction action) => ApplyCore(action, legal: true, consume: false);
    internal FairBotState ApplyConsumable(BotAction action, bool legal = false, bool allowEndTurn = false) =>
        ApplyCore(action, legal, consume: true, allowEndTurn: allowEndTurn);

#if ENGINE_SOURCE
    internal static bool TryResolveTaskDirect(EngineGame clone, EngineController player, BotAction action, out PlayerTask task)
    {
        task = null;
        if (player.Choice != null || clone.CurrentPlayer != player || clone.Step != Step.MAIN_ACTION) return false;
        clone.IdEntityDic.TryGetValue(action.Source, out var source);
        clone.IdEntityDic.TryGetValue(action.Target, out var target);
        if (action.Target != 0 && target == null) return false;
        switch (action.Type)
        {
            case PlayerTaskType.END_TURN:
                task = EndTurnTask.Any(player);
                break;
            case PlayerTaskType.PLAY_CARD when source != null && !source.ChooseOne
                && !SabberStoneCore.Actions.EitherSideRules.Supports(source.Card):
                task = PlayCardTask.Any(player, source, target, action.Position, action.ChooseOne, skipPrePhase: true);
                break;
            case PlayerTaskType.HERO_POWER when source == player.Hero.HeroPower && source != null && !source.ChooseOne:
                task = HeroPowerTask.Any(player, target as ICharacter, skipPrePhase: true);
                break;
            case PlayerTaskType.MINION_ATTACK when source is EngineMinion && target is ICharacter minionTarget:
                task = MinionAttackTask.Any(player, source, minionTarget, skipPrePhase: true);
                break;
            case PlayerTaskType.HERO_ATTACK when target is ICharacter heroTarget:
                task = HeroAttackTask.Any(player, heroTarget, skipPrePhase: true);
                break;
            case PlayerTaskType.TRADE_CARD when source != null:
                task = TradeCardTask.Any(player, source);
                break;
            case PlayerTaskType.PREPARE_CARD when source != null:
                task = PrepareCardTask.Any(player, source);
                break;
            case PlayerTaskType.ACTIVATE_LOCATION when source != null:
                task = new ActivateLocationTask(player, source, target);
                break;
            case PlayerTaskType.ACTIVATE_OLD_GOD when source is EngineMinion god:
                task = new ActivateOldGodTask(player, god);
                break;
        }
        return task != null && action.Matches(task);
    }
#endif

    private FairBotState ApplyCore(BotAction action, bool legal, bool consume, bool allowEndTurn = false)
    {
        using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.Apply);
#if ENGINE_SOURCE
        // CloneForSimulation already retained the candidate and removed its transaction/offer.
        if (RewindKeep != null && RewindKeep.Equals(action)) return WithDeckKnowledge(game.CloneExact(), null);
        if (RewindKeep != null)
        {
            if (retry == null || !retry.Action.Equals(action))
                throw new InvalidOperationException("Expected a legal rewind choice.");
            var start = retry.Before ?? this;
            var branch = start.game.CloneExact();
            var attempt = retry.Attempt.Clone();
            if (attempt.KeepBoth) RewindRules.RunKeepBoth(branch, attempt);
            else
            {
                // 与实局回溯一致，重置场面但沿用当前模拟世界的随机数进度。
                branch.Random = game.Random.Clone();
                RewindRules.ReplayAttempt(branch, attempt);
            }
            var remaining = start.AfterDepartures(branch);
            if (start.deckRoots != null && branch.HistoryFacts.BoardReturns != start.game.HistoryFacts.BoardReturns)
                remaining = start.AfterReturns(branch.ControllerById(attempt.ControllerId),
                    start.game.HistoryFacts.RecordCount, null, 0, remaining);
            return start.WithDeckKnowledge(branch, remaining);
        }
        if (!OwnsDecision) throw new InvalidOperationException("Waiting for the other player's decision.");
        int dbf = deckRoots != null && action.Type == PlayerTaskType.PLAY_CARD &&
            game.IdEntityDic.TryGetValue(action.Source, out var played) ? played.Card.AssetId : 0;
        int nab = dbf == 125571 ? action.Source : 0;
        bool observe = opaqueQuestRewards.Count != 0 || nab != 0 || dbf is 116495 or 119928 || OwnDeckLedger.IsSpellCopy(dbf);
        consume = consume && !game._hasLazyChildren && (allowEndTurn || action.Type != PlayerTaskType.END_TURN) && RewindKeep == null && !observe
            && (game.PowerHistory == null || !game.PowerHistory.CapturesPackets);
        var clone = consume ? game : observe ? game.CloneExact(history: true) :
            game.CloneExact(history: false, suppressPowerHistory: true, lazyDormant: true);
#else
        consume = false;
        var clone = game.Clone(logging:false, resetRandomSeed:false, history:false);
#endif
        var player = clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2;
        PlayerTask task;
#if ENGINE_SOURCE
        if (!legal || !TryResolveTaskDirect(clone, player, action, out task))
        {
            switch (action.Type)
            {
                case PlayerTaskType.END_TURN:
                case PlayerTaskType.PLAY_CARD:
                case PlayerTaskType.HERO_POWER:
                case PlayerTaskType.MINION_ATTACK:
                case PlayerTaskType.HERO_ATTACK:
                    task = action.Resolve(OptionsForAction(player, action));
                    break;
                default:
                    task = action.Resolve(DecisionTasks(player));
                    break;
            }
        }
        var offers = deckRoots == null ? null : VisibleReturns(player, task);
        long cursor = clone.HistoryFacts.RecordCount;
        var boardReturns = clone.HistoryFacts.BoardReturns;
#else
        task = action.Resolve(player.Options());
#endif
        (int Id, string Definition)[] beforeDeck = null;
        int beforeDeckCount = 0;
        if (consume)
        {
            if (ownDeckKnowledge.Count != 0)
            {
                var deck = player.DeckZone;
                for (int i = 0; i < deck.Count; i++)
                {
                    var card = deck.ReadSlot(i);
                    if (card is not EngineUnknown && ownDeckKnowledge.ContainsKey(card.Card.Id))
                    {
                        beforeDeck ??= System.Buffers.ArrayPool<(int, string)>.Shared.Rent(deck.Count);
                        beforeDeck[beforeDeckCount++] = (card.Id, card.Card.Id);
                    }
                }
            }
            // Ownership transfers even if the speculative action fails partway through resolution.
            facts = null;
            game = null;
        }
        SortedOwnDeckKnowledge known = null;
        try {
#if ENGINE_SOURCE
        if (task.PlayerTaskType == PlayerTaskType.END_TURN)
            foreach (var fire in player.AppliedEnchantments?.Where(e => e.Card.Id == "CATA_EVENT_001e") ?? Enumerable.Empty<Enchantment>())
            {
                if (fire[SabberStoneCore.Actions.PayloadRules.Generation] == clone.Turn) continue;
                // Resolve no fuel or cancellation from private knowledge; replan after the public result.
                if (fire[GameTag.TAG_SCRIPT_DATA_NUM_2] <= 1)
                    throw new NotSupportedException("Private historical Phoenix ignition target is unavailable in a fair view.");
                fire[SabberStoneCore.Actions.PayloadRules.Generation] = clone.Turn;
                fire[GameTag.TAG_SCRIPT_DATA_NUM_2]--;
            }
        if (task is ChooseTask choice)
        {
            // 多个拒选项可能被依次打出、摧毁或洗到库底。仅在模拟答复时按已展示的顺序结算。
            if (clone.HistoryFacts.IsProjected && player.Choice is { HistoryDiscoverId: not 0, Choices.Count: > 2 } &&
                FairChoiceOrder.For(player) is { } order)
                player.Choice.Choices = order;
            var decision = clone.GetPendingDecisions().Single(d => d.ControllerId == player.Id);
            if (!clone.TryAnswer(new SabberStoneCore.Model.Decisions.DecisionAnswer(decision.Id, decision.ControllerId, choice.Choices), out var error))
                throw new InvalidOperationException(error);
        }
        else
#endif
        if (!clone.Process(task)) throw new InvalidOperationException("Simulation action rejected.");
        for (int i = 0; i < beforeDeckCount; i++)
        {
            var card = beforeDeck[i];
            RemoveDepartedCard(player, card.Id, card.Definition, ref known);
        }
        }
        catch (Exception error) when (FairHistory.IsPrivate(error)) { discards?.Discard(error); throw; }
        catch (Exception error) when (!(error is OutOfMemoryException)) { throw new SimulationFailureException(action, error); }
        finally
        {
            if (beforeDeck != null)
                System.Buffers.ArrayPool<(int, string)>.Shared.Return(beforeDeck, clearArray: true);
        }
        discards?.Apply();
#if ENGINE_SOURCE
        SabberStoneCore.Actions.DiscoverRealRules.RedactSuspiciousOffers(clone);
#endif
        if (!consume) known = AfterDepartures(clone);
#if ENGINE_SOURCE
        if (offers != null || nab != 0 || (deckRoots != null && clone.HistoryFacts.BoardReturns != boardReturns))
            known = AfterReturns(player, cursor, offers, nab, known);
        if (OwnDeckLedger.IsSpellCopy(dbf)) known = AfterSpellCopies(player, action.Source, dbf, Bot.DeckZone.Count, known);
        if (dbf is 116495 or 119928 && clone.PowerHistory.Full.Any(entry =>
            entry is SabberStoneCore.Kettle.PowerHistoryBlockStart { BlockType: BlockType.POWER } power && power.Source == action.Source))
        {
            var remaining = known ?? ownDeckKnowledge;
            if (dbf == 116495)
                known = new SortedOwnDeckKnowledge(remaining.Where(pair => Cards.FromId(pair.Key).Class != CardClass.NEUTRAL)
                    .ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal));
            else
            {
                string location = OwnDeckLedger.EmpoweredLocation(OwnDeckLedger.AzsharaOption(action.ChooseOne));
                if (remaining.TryGetValue(location, out int count))
                {
                    var updated = new Dictionary<string, int>(remaining, StringComparer.Ordinal);
                    updated.Remove(location);
                    updated.TryGetValue(location + "t", out int prior);
                    updated[location + "t"] = prior + count;
                    known = new SortedOwnDeckKnowledge(updated);
                }
            }
        }
#endif
        var result = WithDeckKnowledge(clone, known);
#if ENGINE_SOURCE
        if (result.opaqueQuestRewards.Count != 0) {
            // A prior belongs to this hand residence, even if the actor returns or keeps its ID/definition.
            var retired = new HashSet<int>(clone.HistoryFacts.Query.Events<ResidenceChangedFact>()
                .Where(f => f.Sequence > game.HistoryFacts.RecordCount && f.Zone == EngineZone.HAND && !f.Entered)
                .Select(f => f.EntityId));
            foreach (var packet in clone.PowerHistory.Full) {
                if (packet is SabberStoneCore.Kettle.PowerHistoryChangeEntity changed) retired.Add(changed.Entity.Id);
                if (packet is SabberStoneCore.Kettle.PowerHistoryTagChange tag
                    && (tag.Tag == GameTag.CONTROLLER || tag.Tag == GameTag.ZONE && tag.Value != (int)EngineZone.HAND))
                    retired.Add(tag.EntityId);
            }
            result.opaqueQuestRewards = result.opaqueQuestRewards.Where(p => !retired.Contains(p.Key)).ToDictionary(p => p.Key, p => p.Value);
        }
        if (clone.PowerHistory?.CapturesPackets == true)
        {
            clone.PowerHistory.Full.Clear();
            clone.PowerHistory.Last.Clear();
        }
#endif
        return result;
    }
    public double Evaluate() => Evaluate(false);
    // zeroDoomed (AiFixes doomed-minions): the bot's own doomed minions earn no board credit. Enemy ones keep theirs here: this
    // legacy evaluator has no swing term, and zeroing them would make Nightmare on an enemy a free removal.
    internal double Evaluate(bool zeroDoomed)
    {
        var bot = Bot; var enemy = bot.Opponent;
        if (bot.PlayState == PlayState.WON) return 1000000;
        if (bot.PlayState == PlayState.LOST) return -1000000;
        if (bot.PlayState == PlayState.TIED) return -100;
        double hpWeight = style == DeckStyle.Control || style == DeckStyle.Frost ? 1.3 : 1.1;
        double score = hpWeight * Life(bot.Hero) - Life(enemy.Hero)
            + bot.BoardZone.Sum(m => zeroDoomed && DoomedMinions.Of(m) ? 0 : BoardValue(m)) - enemy.BoardZone.Sum(m => BoardValue(m))
            + bot.HandZone.Sum(c => c is EngineUnknown ? 5.5 : 2 + c.Cost * 1.8)
            + WeaponValue(bot.Hero.Weapon) - WeaponValue(enemy.Hero.Weapon);
#if ENGINE_SOURCE
        score += bot.BoardZone.GetLocations().Sum(location => location.Durability * 3.0)
            - enemy.BoardZone.GetLocations().Sum(location => location.Durability * 3.0);
#endif
        long incoming = enemy.BoardZone.Where(m => !m.IsFrozen).Sum(m => (long)m.AttackDamage);
        if (incoming >= (long)bot.Hero.Health + bot.Hero.Armor && !bot.BoardZone.Any(m => m.HasTaunt)) score -= 200;
        return score;
    }
    private static double Life(EngineHero hero) => (long)hero.Health + hero.Armor - Math.Max(0, 12L - hero.Health - hero.Armor) * 2;
    private static double WeaponValue(EngineWeapon weapon) => weapon == null ? 0 : (long)weapon.AttackDamage * weapon.Durability * 1.8;
    private static double BoardValue(EngineMinion minion) => 2 + minion.AttackDamage * 2.2 + minion.Health * 1.2
        + minion.Cost * .6 + (minion.HasTaunt ? 2 : 0) + (minion.HasDivineShield ? 4 : 0)
        - (minion.IsFrozen ? Math.Min(6, minion.AttackDamage) : 0);
    public string Describe() => string.Join("|", new[] { game.Player1, game.Player2 }.Select(p =>
        $"{p.PlayerId}:{p.Hero.Health}:{p.Hero.Armor}:{p.RemainingMana}:" +
#if ENGINE_SOURCE
        (p.BoardZone.HasLocations ? string.Join(",", p.BoardZone.Slots.Select(c => c is BoardObject location
            ? $"{c.Id}:{c.Card.Id}:location:{location.Durability}:{c[GameTag.EXHAUSTED]}:{c[GameTag.LOCATION_ACTION_COOLDOWN]}:{location.Location.UsesCompleted}:{location.Location.Stage}:{location.Location.ConditionLocked}"
            : $"{c.Id}:{c.Card.Id}:{((EngineMinion)c).AttackDamage}:{((EngineMinion)c).Health}")) :
#endif
        string.Join(",", p.BoardZone.Select(c => $"{c.Id}:{c.Card.Id}:{c.AttackDamage}:{c.Health}"))
#if ENGINE_SOURCE
        )
#endif
        + ":" +
        string.Join(",", p.HandZone.Select(c => $"{c.Id}:{(c is EngineUnknown ? "UNKNOWN" : c.Card.Id)}")) + ":" +
        string.Join(",", p.DeckZone.Select(c => $"{c.Id}:UNKNOWN"))));
}

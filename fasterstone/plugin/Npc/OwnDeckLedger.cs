#if ENGINE_SOURCE
using EngineGame = SabberStoneCore.Model.Game;
using EngineController = SabberStoneCore.Model.Entities.Controller;
using EngineZone = SabberStoneCore.Enums.Zone;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

// Observation memory contains definitions seen by this player, never a hidden-zone snapshot.
internal sealed class OwnDeckLedger
{
    // CloneExact shares immutable fact objects but intentionally drops presentation history.
    private static readonly ConditionalWeakTable<HistoryFact, Dictionary<int, OwnDeckLedger>> observations
        = new ConditionalWeakTable<HistoryFact, Dictionary<int, OwnDeckLedger>>();
    private readonly HistoryFact first, last;
    private readonly int owner;
    private readonly int powerHistoryCount;
    private readonly bool hadChoice;
    private readonly WeakReference<EngineGame> observedGame;
    private readonly Dictionary<int, string> definitions;
    private readonly Dictionary<long, string> moveDefinitions;
    private readonly Dictionary<long, DeckOperationKind> effects;
    internal bool Observed(int id) => definitions.ContainsKey(id);
    private OwnDeckLedger(EngineGame game, EngineController player, HistoryFact first, HistoryFact last,
        Dictionary<int, string> definitions, Dictionary<long, string> moveDefinitions, Dictionary<long, DeckOperationKind> effects)
    {
        this.first = first;
        this.last = last;
        owner = player.Id;
        powerHistoryCount = game.PowerHistory?.Full.Count ?? 0;
        hadChoice = player.Choice != null;
        observedGame = new WeakReference<EngineGame>(game);
        this.definitions = definitions;
        this.moveDefinitions = moveDefinitions;
        this.effects = effects;
    }

    internal static OwnDeckLedger Observe(EngineGame game, EngineController player, OwnDeckLedger previous)
    {
        var first = game.HistoryFacts.FirstRecord;
        var last = game.HistoryFacts.LastRecord;
        int packetCount = game.PowerHistory?.Full.Count ?? 0;
        // Forks can share facts while carrying different visible entities or presentation history.
        bool Matches(OwnDeckLedger ledger) => ledger != null && last != null && ledger.owner == player.Id
            && ReferenceEquals(ledger.first, first) && ReferenceEquals(ledger.last, last)
            && ledger.powerHistoryCount == packetCount && !ledger.hadChoice && player.Choice == null
            && ledger.observedGame.TryGetTarget(out var observed) && ReferenceEquals(game, observed);
        if (Matches(previous)) return previous;
        Dictionary<int, OwnDeckLedger> remembered = last == null ? null : observations.GetValue(last, _ => new Dictionary<int, OwnDeckLedger>());
        OwnDeckLedger inherited = null;
        if (remembered != null) lock (remembered) remembered.TryGetValue(player.Id, out inherited);
        if (Matches(inherited)) return inherited;
        var facts = game.HistoryFacts.Records;
        if (previous == null || !ReferenceEquals(previous.first, first) || previous.owner != player.Id
            || !facts.Contains(previous.last)) previous = inherited;
        bool same = previous != null && previous.owner == player.Id && ReferenceEquals(previous.first, first);
        var definitions = same ? new Dictionary<int, string>(previous.definitions) : new Dictionary<int, string>();
        if (inherited != null)
            foreach (var pair in inherited.definitions)
                definitions[pair.Key] = pair.Value;
        var frozen = same ? new Dictionary<long, string>(previous.moveDefinitions) : new Dictionary<long, string>();
        if (inherited != null) foreach (var pair in inherited.moveDefinitions) if (!frozen.ContainsKey(pair.Key)) frozen.Add(pair.Key, pair.Value);
        var effects = same ? new Dictionary<long, DeckOperationKind>(previous.effects) : new Dictionary<long, DeckOperationKind>();
        if (inherited != null) foreach (var pair in inherited.effects) effects[pair.Key] = pair.Value;
        long start = game.PowerHistory?.FirstFactSequence ?? 0;
        var plays = facts.OfType<CardPlayedFact>().Where(f => f.Sequence >= start && f.ControllerId == player.Id).ToLookup(f => f.EntityId);
        var playCounts = new Dictionary<int, int>();
        CardPlayedFact currentPlay = null;
        int playOption = 0;
        var deckMoves = facts.OfType<ResidenceChangedFact>().Where(f => f.Sequence >= start && f.ControllerId == player.Id && f.Zone == EngineZone.DECK).ToLookup(f => f.EntityId);
        var hand = facts.OfType<HandEnteredFact>().Where(f => f.Sequence >= start && f.ControllerId == player.Id).ToLookup(f => f.EntityId);
        void Remember(int id, string definition)
        {
            if (string.IsNullOrEmpty(definition)) return;
            definitions[id] = definition;
        }
        // SHOW precedes HAND for generated cards. Read the frozen definition only once admission makes it visible.
        var snapshots = new Dictionary<int, PowerHistoryEntity>();
        var visibleSnapshots = new HashSet<int>();
        var zones = new Dictionary<int, int>();
        var arrivals = new Dictionary<int, int>();
        var deckArrivals = new Dictionary<int, int>();
        var revealedArrivals = new Dictionary<int, long>();
        var tentativeArrivals = new HashSet<long>();
        long openingEnd = 0;
        void ObserveDeck(int id, bool entered, bool visible)
        {
            int index = deckArrivals.TryGetValue(id, out int count) ? count : 0;
            if (!entered) index = Math.Max(0, index - 1);
            var arrival = deckMoves[id].Where(f => f.Entered).Skip(index).FirstOrDefault();
            if (arrival != null && visible && snapshots.TryGetValue(id, out var snapshot) &&
                DiscoverRealRules.VisibleCardId(snapshot) is string name && name.Length != 0)
            {
                if (!entered) revealedArrivals[id] = arrival.Sequence;
                if (!frozen.ContainsKey(arrival.Sequence))
                {
                    frozen.Add(arrival.Sequence, name);
                    if (!entered) tentativeArrivals.Add(arrival.Sequence);
                }
                Remember(id, name);
            }
            if (entered) { deckArrivals[id] = index + 1; visibleSnapshots.Remove(id); }
        }
        // 一张牌可以多次回洗。用展示发生时的入库次数定位本次离库，不能取整局最后一次。
        ResidenceChangedFact CurrentDeparture(int id) => deckMoves[id].Where(f => !f.Entered)
            .Skip(Math.Max(0, (deckArrivals.TryGetValue(id, out int count) ? count : 0) - 1)).FirstOrDefault();
        void ObserveHand(int id, bool entered)
        {
            if (!snapshots.TryGetValue(id, out var snapshot)) return;
            int index = arrivals.TryGetValue(id, out int count) ? count : 0;
            if (!entered) index = Math.Max(0, index - 1);
            var arrival = hand[id].Skip(index).FirstOrDefault();
            if (arrival == null) return;
            string name = DiscoverRealRules.VisibleCardId(snapshot);
            Remember(id, name);
            visibleSnapshots.Add(id);
            if (entered)
            {
                if (arrival.EntryKind == HistoryHandEntryKind.Generated && !string.IsNullOrEmpty(name) &&
                    player.AppliedEnchantments?.Any(e => e.Id == arrival.SourceId && e.Card.Id == "JAIL_719e2") == true)
                    frozen[arrival.Sequence] = name;
                var departure = deckMoves[id].LastOrDefault(f => !f.Entered && f.Sequence < arrival.Sequence);
                if (departure != null && !string.IsNullOrEmpty(name) && !frozen.ContainsKey(departure.Sequence))
                    frozen.Add(departure.Sequence, name);
            }
            if (entered) arrivals[id] = index + 1;
        }
        foreach (var entry in game.PowerHistory?.Full ?? Enumerable.Empty<IPowerHistoryEntry>())
        {
            if (entry is PowerHistoryRetainedOverdraw shown && shown.Player == player.Id &&
                CurrentDeparture(shown.Entity.Id) is { } overdraw &&
                DiscoverRealRules.VisibleCardId(shown.Entity) is string label && label.Length > 0)
                frozen[overdraw.Sequence] = label;
            if (entry is PowerHistoryBlockStart block)
            {
                if (block.OpeningCardId is "TIME_875t" or "TIME_020" or "CATA_EVENT_110")
                {
                    if (openingEnd == 0)
                        openingEnd = facts.OfType<TurnStartedFact>().FirstOrDefault()?.Sequence ?? long.MaxValue;
                    var move = deckMoves[block.Source].LastOrDefault(f => f.Sequence < openingEnd);
                    if (move != null) frozen[move.Sequence] = block.OpeningCardId;
                    if (block.OpeningCardId == "CATA_EVENT_110")
                    {
                        int part = 2;
                        foreach (int id in GeneratedSlots(game.PowerHistory.Full, block, player.PlayerId))
                        {
                            var arrival = deckMoves[id].FirstOrDefault(m => m.Entered);
                            if (arrival != null) frozen[arrival.Sequence] = "CATA_EVENT_110t" + part++;
                        }
                    }
                }
                // An automatic play (Fyrakk's casts, autoplay) is not one of the deck's card plays.
                if (block.BlockType == BlockType.PLAY && !(block is PowerHistoryEffectPlayStart))
                {
                    int index = playCounts.TryGetValue(block.Source, out int count) ? count : 0;
                    currentPlay = plays[block.Source].Skip(index).FirstOrDefault();
                    playOption = block.Index + 1;
                    playCounts[block.Source] = index + 1;
                }
                // dbf 116495 is EDR_873, Envoy of the Glade: its Battlecry turns the Neutral cards in its player's deck
                // into Druid cards in place, without revealing which. The ledger can no longer track those entries by
                // identity, so it keeps a "?druid" slot and later matches a departing card only against the Druid pool
                // for this dbf.
                // Observe activation, not CHANGE_ENTITY targets/definitions or an unsuccessful play.
                if (block.BlockType == BlockType.POWER && currentPlay != null && block.Source == currentPlay.EntityId
                    && currentPlay.DefinitionKnown)
                {
                    // Watfin 变体共用占位号。只用打出时冻结的可见定义，不能从变形后的牌库反推。
                    int dbf = DiscoverRealRules.VisibleBase(currentPlay.Definition.ReadDefinition())?.AssetId ?? 0;
                    if (dbf == 116495) effects[currentPlay.Sequence] = DeckOperationKind.Transform;
                    if (dbf == 119928) effects[currentPlay.Sequence] = AzsharaOption(playOption);
                    if (dbf == 122833 && GeneratedSlots(game.PowerHistory.Full, block, player.PlayerId).Any())
                        effects[currentPlay.Sequence] = DeckOperationKind.ReplaceAll;
                    if (IsSpellCopy(dbf))
                        foreach (int id in GeneratedSlots(game.PowerHistory.Full, block, player.PlayerId))
                        {
                            var arrival = deckMoves[id].FirstOrDefault(m => m.Entered);
                            if (arrival != null) effects[arrival.Sequence] = CopyKind(dbf);
                        }
                }
            }
            var snapshot = (entry as PowerHistoryShowEntity)?.Entity ?? (entry as PowerHistoryFullEntity)?.Entity
                ?? (entry as PowerHistoryChangeEntity)?.Entity;
            if (entry is PowerHistoryChangeEntity transformed && snapshots.TryGetValue(transformed.Entity.Id, out var priorSnapshot))
            {
                snapshot = new PowerHistoryEntity { Id = transformed.Entity.Id, Name = transformed.CardId,
                    Tags = new Dictionary<GameTag, int>(priorSnapshot.Tags) };
                foreach (var tag in transformed.Entity.Tags) snapshot.Tags[tag.Key] = tag.Value;
                if (zones.TryGetValue(snapshot.Id, out int currentZone)) snapshot.Tags[GameTag.ZONE] = currentZone;
            }
            if (snapshot != null)
            {
                if (!snapshot.Tags.TryGetValue(GameTag.CONTROLLER, out int controller) || controller != player.PlayerId)
                { snapshots.Remove(snapshot.Id); zones.Remove(snapshot.Id); visibleSnapshots.Remove(snapshot.Id); continue; }
                snapshots[snapshot.Id] = snapshot;
                if (snapshot.Tags.TryGetValue(GameTag.ZONE, out int zone))
                {
                    if (zone == (int)EngineZone.HAND) ObserveHand(snapshot.Id, !zones.TryGetValue(snapshot.Id, out int old) || old != zone);
                    if (zone == (int)EngineZone.DECK)
                        ObserveDeck(snapshot.Id, !zones.TryGetValue(snapshot.Id, out int prior) || prior != zone,
                            entry is PowerHistoryShowEntity && (!snapshot.Tags.TryGetValue(SabberStoneCore.Actions.Generic.PrivateDecisionOfferTag, out int privateOwner) || privateOwner == 0)
                            && (!snapshot.Tags.TryGetValue(SabberStoneCore.Actions.PayloadRules.Stored, out int stored) || stored == 0));
                    zones[snapshot.Id] = zone;
                }
            }
            else if (entry is PowerHistoryTagChange change)
            {
                if (change.Tag == GameTag.CONTROLLER && change.Value != player.PlayerId)
                { snapshots.Remove(change.EntityId); zones.Remove(change.EntityId); visibleSnapshots.Remove(change.EntityId); }
                if (change.Tag == GameTag.ZONE && snapshots.ContainsKey(change.EntityId))
                {
                    if (zones.TryGetValue(change.EntityId, out int origin) && origin == (int)EngineZone.DECK
                        && (change.Value == (int)EngineZone.GRAVEYARD || change.Value == (int)EngineZone.REMOVEDFROMGAME))
                    {
                        var departure = CurrentDeparture(change.EntityId);
                        // The public SHOW immediately before this exit describes the burn, not its old insertion.
                        if (departure != null && revealedArrivals.TryGetValue(change.EntityId, out long arrival))
                        {
                            if (tentativeArrivals.Remove(arrival)) frozen.Remove(arrival);
                            if (!frozen.ContainsKey(departure.Sequence) &&
                                DiscoverRealRules.VisibleCardId(snapshots[change.EntityId]) is string name)
                                frozen.Add(departure.Sequence, name);
                        }
                    }
                    if (change.Value == (int)EngineZone.HAND && (!zones.TryGetValue(change.EntityId, out int old) || old != change.Value))
                        ObserveHand(change.EntityId, true);
                    if (change.Value == (int)EngineZone.DECK && (!zones.TryGetValue(change.EntityId, out int prior) || prior != change.Value))
                        ObserveDeck(change.EntityId, true, visibleSnapshots.Contains(change.EntityId));
                    zones[change.EntityId] = change.Value;
                }
            }
        }
        foreach (var fact in facts.OfType<HistoryCardFact>().Where(f => f.ControllerId == player.Id && f.DefinitionKnown))
            Remember(fact.EntityId, DiscoverRealRules.VisibleBase(Cards.FromAssetId(fact.DbfId))?.Id);
        // Snapshot-only callers can recover visible cards; absent observations stay unknown.
        foreach (var actor in player.HandZone.Concat(player.BoardZone.Slots).Concat(player.GraveyardZone))
            Remember(actor.Id, DiscoverRealRules.VisibleBase(actor.Card)?.Id);
        foreach (int id in player.Choice?.Choices ?? new List<int>())
        {
            var offer = game.IdEntityDic[id];
            string name = DiscoverRealRules.VisibleBase(offer.Card)?.Id;
            Remember(id, name);
            int bound = offer[DiscoverRealRules.BoundEntity];
            if (bound != 0) Remember(bound, name);
        }
        // Offers can be shuffled without a HAND packet. Freeze the last observation before that move,
        // so a later draw/transform cannot rewrite the insertion either.
        if (same && previous.last != null)
        {
            var residences = facts.OfType<ResidenceChangedFact>().ToLookup(f => f.EntityId);
            foreach (var move in deckMoves.SelectMany(group => group).Where(f => f.Entered && f.Sequence > previous.last.Sequence))
            {
                var origin = residences[move.EntityId].LastOrDefault(f => f.Sequence < move.Sequence);
                if (!frozen.ContainsKey(move.Sequence) && (origin == null || origin.ControllerId == player.Id)
                    && previous.definitions.TryGetValue(move.EntityId, out string definition)) frozen.Add(move.Sequence, definition);
            }
        }
        var result = new OwnDeckLedger(game, player, first, last, definitions, frozen, effects);
        if (remembered != null) lock (remembered) remembered[player.Id] = result;
        return result;
    }

    // originals (optional) receives, per sampled definition, how many sampled copies are bag slots that started
    // in this deck: decklist slots, and observed returns of the owner's own original cards. Flags ride along with
    // definitions, so the sampled multiset and its RNG draws are unchanged.
    internal Dictionary<string, int> Sample(EngineGame game, EngineController player, int seed, List<string> retained = null,
        Dictionary<string, int> originals = null)
        => Prepare(game, player).Replay(seed, retained, originals, out _, out _);

    internal Dictionary<string, int> Known(EngineGame game, EngineController player)
        => Prepare(game, player).Known();

    internal PreparedDeckSample Prepare(EngineGame game, EngineController player)
    {
        var initialBag = player.DeckCards.Select(c => new Slot(string.IsNullOrEmpty(c.Id) ? null : c.Id, true)).ToArray();
        var facts = game.HistoryFacts.Records;
        var operations = new List<HistoryFact>();
        var moved = new HashSet<int>();
        long openingEnd = long.MaxValue;
        int initial = player.DeckCards.Count;
        foreach (var fact in facts)
        {
            if (fact is ResidenceChangedFact move && move.ControllerId == player.Id && move.Zone == EngineZone.DECK)
            {
                if (move.Entered && move.Turn == 0 && initial > 0) { initial--; continue; }
                // 同一实体立即回到原牌库只是置顶或置底，不能再随机扣掉一张牌。
                if (move.Entered && move.EntityId != 0 && operations.Count > 0 &&
                    operations[operations.Count - 1] is ResidenceChangedFact prior && !prior.Entered &&
                    prior.EntityId == move.EntityId && prior.Sequence + 1 == move.Sequence)
                {
                    operations.RemoveAt(operations.Count - 1);
                    continue;
                }
                operations.Add(move);
                moved.Add(move.EntityId);
            }
            else if (fact is CardPlayedFact && effects.ContainsKey(fact.Sequence)) operations.Add(fact);
            else if (fact is TurnStartedFact && openingEnd == long.MaxValue) openingEnd = fact.Sequence;
        }
        const int beatrixCount = 10;
        SabberStoneCore.Model.Card beatrixSelection = null;
        if (initial == 0 && operations.Count >= beatrixCount && operations[0] is ResidenceChangedFact { Turn: 1, Entered: true }
            && player.Id == owner && !game.HistoryFacts.IsProjected && player.DeckCards.Any(c => c.Id == DeckbuildingRules.Beatrix)
            && DeckbuildingRules.Remaining(player, DeckbuildingRules.Beatrix).SingleOrDefault() is { } selected
            && selected[PayloadRules.Value] == 1)
        {
            // 两座发牌前先复制阿扎莉娜，再各自加入十张本人选定的备牌。只替换这批匿名入库，不绑定实体。
            long deal = facts.OfType<ResidenceChangedFact>()
                .FirstOrDefault(f => f.Zone == EngineZone.DECK && !f.Entered)?.Sequence ?? openingEnd;
            int added = operations.TakeWhile(f => f.Sequence < deal && f is ResidenceChangedFact { Turn: 1, Entered: true }).Count();
            if (added >= beatrixCount)
            {
                beatrixSelection = selected.Card;
                operations.RemoveRange(added - beatrixCount, beatrixCount);
                initialBag = initialBag.Concat(Enumerable.Repeat(new Slot(beatrixSelection.Id, false), beatrixCount)).ToArray();
            }
        }
        var residences = moved.Count == 0 ? null : facts.OfType<ResidenceChangedFact>().Where(f => moved.Contains(f.EntityId)).ToLookup(f => f.EntityId);
        var publicCards = moved.Count == 0 ? null : facts.OfType<HistoryCardFact>()
            .Where(f => f.ControllerId == player.Id && f.DefinitionKnown && moved.Contains(f.EntityId)).ToLookup(f => f.EntityId);
        string[] copies = null;
        HashSet<long> startCopies = null;
        if (player.DeckCards.Any(c => c.Id == "JAIL_384"))
        {
            // 霍格最后触发，计入对面移来的莱恩和碎裂后的精华。满库只复制一部分时不猜顺序。
            var arrivals = operations.OfType<ResidenceChangedFact>().Where(f => f.Entered && f.Sequence < openingEnd);
            var eligible = player.DeckCards.Where(c => c.Id is not ("JAIL_384" or "TIME_020" or "TIME_875t" or "CATA_EVENT_110")).ToList();
            if (beatrixSelection != null) eligible.AddRange(Enumerable.Repeat(beatrixSelection, beatrixCount));
            startCopies = new HashSet<long>();
            foreach (var arrival in arrivals)
                if (moveDefinitions.TryGetValue(arrival.Sequence, out string id) &&
                    (id == "TIME_875t" || id.StartsWith("CATA_EVENT_110t", StringComparison.Ordinal)))
                    eligible.Add(Cards.FromId(id));
                else if (residences[arrival.EntityId].First() == arrival) startCopies.Add(arrival.Sequence);
            copies = eligible.Where(c => c[GameTag.ELITE] == 1).Select(c => c.Id).OrderBy(id => id, StringComparer.Ordinal).ToArray();
            if (startCopies.Count != copies.Length) startCopies.Clear();
        }
        int copy = 0;
        var prepared = new List<DeckOperation>(operations.Count);
        List<int> voidExits = null;
        // The owner sees whether its own observed cards were created; unobserved cards never read an origin.
        bool Original(int entity) => game.HistoryFacts.Query.KnownOrigin(entity, player.Id) == true;
        foreach (var operation in operations)
        {
            if (operation is CardPlayedFact)
            {
                prepared.Add(new DeckOperation(effects[operation.Sequence], default));
                continue;
            }
            var move = (ResidenceChangedFact)operation;
            if (move.Entered)
            {
                if (effects.TryGetValue(move.Sequence, out var kind))
                {
                    prepared.Add(new DeckOperation(kind, default));
                    continue;
                }
                Slot slot;
                // 公开随从可先变形再被洗入另一侧的牌库，早先召唤的卡号已过期。
                if (game.HistoryFacts.BoardReturns?.TryGetValue(move.Sequence, out var returned) == true)
                    slot = new Slot(returned, Original(move.EntityId));
                else if (startCopies?.Contains(move.Sequence) == true) slot = new Slot(copies[copy++], Original(move.EntityId));
                else
                {
                    var previousResidence = residences[move.EntityId].LastOrDefault(f => f.Sequence < move.Sequence);
                    var previousAppearance = publicCards[move.EntityId].LastOrDefault(f => f.Sequence < move.Sequence);
                    bool hiddenSource = previousResidence != null && previousResidence.ControllerId != player.Id
                        && (previousAppearance == null || previousAppearance.Sequence < previousResidence.Sequence);
                    string definition = moveDefinitions.TryGetValue(move.Sequence, out string addition) ? addition
                        : !hiddenSource && previousAppearance != null ? DiscoverRealRules.VisibleBase(Cards.FromAssetId(previousAppearance.DbfId))?.Id : null;
                    slot = new Slot(definition, definition != null && Original(move.EntityId));
                }
                prepared.Add(new DeckOperation(DeckOperationKind.Add, slot));
                continue;
            }
            var destination = residences[move.EntityId].FirstOrDefault(f => f.Sequence > move.Sequence);
            var appearance = publicCards[move.EntityId].FirstOrDefault(f => f.Sequence > move.Sequence);
            // A later return from an opponent's private zone cannot identify an earlier secret removal.
            bool observed = destination != null && destination.Entered && destination.Zone == EngineZone.HAND && destination.ControllerId == player.Id
                || appearance != null && (destination == null || appearance.Sequence < destination.Sequence)
                || destination == null && player.GraveyardZone.Any(c => c.Id == move.EntityId);
            string departure = moveDefinitions.TryGetValue(move.Sequence, out string frozenDeparture) ? frozenDeparture
                : appearance != null && (destination == null || appearance.Sequence < destination.Sequence) ? DiscoverRealRules.VisibleBase(Cards.FromAssetId(appearance.DbfId))?.Id : null;
            bool departed = departure != null && Original(move.EntityId);
            bool known = (observed || moveDefinitions.ContainsKey(move.Sequence)) && departure != null;
            // 暂存只对应最后一次离库，不能靠当前实体反推它曾被换回或洗回。
            var departureKind = DeckOperationKind.Remove;
            if (destination == null && game.IdEntityDic.TryGetValue(move.EntityId, out var actor)
                && actor.Zone == player.SetasideZone && PayloadRules.IsStored(actor))
            {
                if (actor[PayloadRules.Owner] == 0)
                {
                    departureKind = DeckOperationKind.Void;
                    (voidExits ??= new List<int>()).Add(prepared.Count);
                }
                else if (game.IdEntityDic.TryGetValue(actor[PayloadRules.Owner], out var host) && host.Card.Id == "JAIL_509e")
                    departureKind = DeckOperationKind.Backlog;
            }
            prepared.Add(new DeckOperation(departureKind, new Slot(known ? departure : null, departed)));
        }
        if (voidExits != null)
        {
            // 虚空领回的是复制品。原件的存储标记永久保留，不能据此判定还有几张待领。
            var hosts = player.AppliedEnchantments?.Where(e => e.Card.Id == "JAIL_719e2").ToArray() ?? Array.Empty<Enchantment>();
            int delivered = voidExits.Count - hosts.Sum(e => PayloadRules.Entries(e).Length);
            int firstExit = voidExits[0], after = voidExits[voidExits.Count - 1] + 1;
            // 只在同一次连续离库中按本人见过的牌面扣除。满手损失及来源不明的牌仍匿名。
            bool single = hosts.Length == 1 && after - firstExit == voidExits.Count;
            var received = single ? facts.OfType<HandEnteredFact>()
                .Where(f => f.ControllerId == player.Id && f.SourceId == hosts[0].Id && moveDefinitions.ContainsKey(f.Sequence))
                .Select(f => moveDefinitions[f.Sequence]).ToArray() : Array.Empty<string>();
            for (int i = 0; i < delivered; i++)
            {
                var slot = prepared[voidExits[i]].Slot;
                if (i < received.Length && slot.Definition == null) slot = new Slot(received[i], false);
                prepared[voidExits[i]] = new DeckOperation(DeckOperationKind.Remove, slot);
            }
            // 若紧接着抽到了唯一幸存牌，先从同一袋中扣掉它，避免虚空再次采到这张牌。
            if (single && after < prepared.Count && prepared[after].Kind is DeckOperationKind.Remove or DeckOperationKind.Backlog &&
                prepared[after].Slot.Definition != null)
            {
                var survivor = prepared[after];
                prepared.RemoveAt(after);
                prepared.Insert(firstExit, survivor);
            }
        }
        var druidPool = !effects.ContainsValue(DeckOperationKind.Transform) ? null : OfflineCardPools.Candidates(game, player.BaseClass,
            new OfflinePoolFilter(classMode: PoolClassMode.Exact, exactClass: CardClass.DRUID), 116495);
        return new PreparedDeckSample(initialBag, prepared.ToArray(), player.DeckZone.Count, druidPool);
    }

    internal enum DeckOperationKind { Add, Remove, Transform, ReplaceAll, CopySpells, CopyHoly, EmpowerCity, EmpowerWell, Void, Backlog }
    internal static DeckOperationKind AzsharaOption(int option) =>
        option == 1 ? DeckOperationKind.EmpowerCity : DeckOperationKind.EmpowerWell;
    internal static string EmpoweredLocation(DeckOperationKind kind) =>
        kind == DeckOperationKind.EmpowerCity ? "TIME_211t2" : "TIME_211t1";
    internal static bool IsSpellCopy(int dbf) => dbf is 126425 or 130327; // JAIL_882、BE_143
    internal static DeckOperationKind CopyKind(int dbf) =>
        dbf == 130327 ? DeckOperationKind.CopyHoly : DeckOperationKind.CopySpells;

    // 只数当前效果直接生成的己方匿名槽，不读取卡号、位置或嵌套触发产生的卡。
    internal static IEnumerable<int> GeneratedSlots(List<IPowerHistoryEntry> packets, PowerHistoryBlockStart power, int seat)
    {
        int depth = 0;
        for (int i = packets.IndexOf(power) + 1; i < packets.Count; i++)
        {
            if (packets[i] is PowerHistoryBlockStart) depth++;
            if (packets[i] is PowerHistoryBlockEnd && --depth < 0) yield break;
            if (depth == 0 && packets[i] is PowerHistoryFullEntity full &&
                full.Entity.Tags.TryGetValue(GameTag.ZONE, out int zone) && zone == (int)EngineZone.DECK &&
                full.Entity.Tags.TryGetValue(GameTag.CONTROLLER, out int controller) && controller == seat)
                yield return full.Entity.Id;
        }
    }

    internal static List<string> KnownCopies(IEnumerable<string> known, int size, int added, DeckOperationKind kind)
    {
        var spells = new List<string>();
        int unknown = size;
        foreach (string id in known)
        {
            unknown--;
            var card = Cards.FromId(id);
            if (card.Type == CardType.SPELL && (kind == DeckOperationKind.CopySpells || card[GameTag.SPELL_SCHOOL] == 5))
                spells.Add(id);
        }
        var result = new List<string>();
        // 连续触发会再次复制上轮的副本。满库时不猜测哪一张排在前面。
        while (spells.Count > 0 && added >= spells.Count &&
            (size + added < SabberStoneCore.Model.Zones.DeckZone.DeckMaximumCapcity || added >= spells.Count + unknown))
        {
            result.AddRange(spells);
            if (unknown > 0) return result;
            added -= spells.Count;
            size += spells.Count;
            if (added > 0) spells.AddRange(spells);
        }
        // 每种牌至多漏掉未容纳的槽数，即使不知道隐藏部分和原始顺序也能确定下界。
        if (added > 0 && size + added == SabberStoneCore.Model.Zones.DeckZone.DeckMaximumCapcity)
            foreach (var group in spells.GroupBy(id => id))
                result.AddRange(group.Skip(Math.Max(0, spells.Count + unknown - added)));
        return result;
    }
    internal readonly struct DeckOperation
    {
        internal readonly DeckOperationKind Kind;
        internal readonly Slot Slot;
        internal DeckOperation(DeckOperationKind kind, Slot slot)
        { Kind = kind; Slot = slot; }
    }

    internal sealed class PreparedDeckSample
    {
        private const string DruidSlot = "?druid";
        private readonly Slot[] initialBag;
        private readonly DeckOperation[] operations;
        private readonly int deckCount;
        private readonly IReadOnlyList<SabberStoneCore.Model.Card> druidPool;

        internal PreparedDeckSample(Slot[] initialBag, DeckOperation[] operations, int deckCount,
            IReadOnlyList<SabberStoneCore.Model.Card> druidPool)
        {
            this.initialBag = initialBag;
            this.operations = operations;
            this.deckCount = deckCount;
            this.druidPool = druidPool;
        }

        internal Dictionary<string, int> Replay(int seed, List<string> retained, Dictionary<string, int> originals,
            out bool randomized, out Dictionary<string, int> known, List<string> backlog = null)
        {
            var sampled = Replay(seed, retained, originals, false, out randomized, backlog);
            known = randomized ? Known() : sampled;
            return sampled;
        }

        internal Dictionary<string, int> Known() => Replay(0, null, null, true, out _);

        private Dictionary<string, int> Replay(int seed, List<string> retained, Dictionary<string, int> originals,
            bool knownOnly, out bool randomized, List<string> backlog = null)
        {
            var bag = new List<Slot>(initialBag);
            Random random = null;
            string SampleDruid() => knownOnly || druidPool == null || druidPool.Count == 0 ? null
                : druidPool[(random ??= new Random(seed)).Next(druidPool.Count)].Id;
            bool Remove(string definition, bool original)
            {
                int fallback = -1;
                for (int i = 0; i < bag.Count; i++)
                {
                    if (bag[i].Definition != definition) continue;
                    if (fallback < 0) fallback = i;
                    if (bag[i].Original != original) continue;
                    fallback = i;
                    break;
                }
                if (fallback < 0) return false;
                bag.RemoveAt(fallback);
                return true;
            }
            string RemoveUnknown()
            {
                if (bag.Count == 0) return null;
                if (knownOnly)
                {
                    // 任何一种牌都可能少一张。保留每种牌的确定下界，其余槽位保持未知。
                    var seen = new HashSet<string>(StringComparer.Ordinal);
                    for (int i = 0; i < bag.Count; i++)
                        if (seen.Add(bag[i].Definition)) bag[i] = default;
                    Remove(null, false);
                    return null;
                }
                bag.Sort(Slot.Order);
                int index = (random ??= new Random(seed)).Next(bag.Count);
                string definition = bag[index].Definition;
                bag.RemoveAt(index);
                return definition == DruidSlot ? SampleDruid() : definition;
            }
            for (int index = 0; index < operations.Length; index++)
            {
                var operation = operations[index];
                switch (operation.Kind)
                {
                    case DeckOperationKind.CopySpells:
                    case DeckOperationKind.CopyHoly:
                        int start = index;
                        while (index + 1 < operations.Length && operations[index + 1].Kind == operation.Kind) index++;
                        int added = index - start + 1;
                        var copies = KnownCopies(bag.Select(s => s.Definition).Where(id => id != null && id != DruidSlot),
                            bag.Count, added, operation.Kind);
                        foreach (string id in copies) bag.Add(new Slot(id, false));
                        for (int i = copies.Count; i < added; i++) bag.Add(default);
                        break;
                    case DeckOperationKind.ReplaceAll:
                        // TIME_707 逐张交替移出和洗入。先抹去所有旧身份，避免随机移出刚加入的匿名槽后保留旧牌。
                        for (int i = 0; i < bag.Count; i++) bag[i] = default;
                        break;
                    case DeckOperationKind.Transform:
                        for (int i = 0; i < bag.Count; i++)
                            if (bag[i].Definition != null && bag[i].Definition != DruidSlot && Cards.FromId(bag[i].Definition).Class == CardClass.NEUTRAL)
                                bag[i] = new Slot(DruidSlot, bag[i].Original);
                        break;
                    case DeckOperationKind.EmpowerCity:
                    case DeckOperationKind.EmpowerWell:
                        string location = EmpoweredLocation(operation.Kind);
                        for (int i = 0; i < bag.Count; i++)
                            if (bag[i].Definition == location) bag[i] = new Slot(location + "t", bag[i].Original);
                        break;
                    case DeckOperationKind.Add:
                        bag.Add(operation.Slot);
                        break;
                    case DeckOperationKind.Backlog:
                    case DeckOperationKind.Void:
                    case DeckOperationKind.Remove:
                        var queue = operation.Kind == DeckOperationKind.Backlog ? backlog ?? retained :
                            operation.Kind == DeckOperationKind.Void ? retained : null;
                        string definition = operation.Slot.Definition;
                        bool original = operation.Slot.Original;
                        if (definition != null && (Remove(definition, original)
                            || druidPool != null && druidPool.Any(c => c.Id == definition) && Remove(DruidSlot, original)
                            || Remove(null, original)))
                        {
                            queue?.Add(definition);
                            break;
                        }
                        var removed = RemoveUnknown();
                        queue?.Add(removed);
                        break;
                }
            }
            // Counts remain observable even when a restored snapshot has no definition witness.
            while (bag.Count > deckCount) RemoveUnknown();
            var sampled = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var slot in bag)
            {
                string definition = slot.Definition == DruidSlot ? SampleDruid() : slot.Definition;
                if (definition == null) continue;
                sampled.TryGetValue(definition, out int count);
                sampled[definition] = count + 1;
                if (slot.Original && originals != null)
                {
                    originals.TryGetValue(definition, out int originalCount);
                    originals[definition] = originalCount + 1;
                }
            }
            randomized = random != null;
            return sampled;
        }
    }
    internal readonly struct Slot
    {
        internal readonly string Definition; internal readonly bool Original;
        internal Slot(string definition, bool original) { Definition = definition; Original = original; }
        // Definitions keep the former ordinal order; the origin flag only orders equal definitions.
        internal static readonly Comparison<Slot> Order = (a, b) => {
            int order = StringComparer.Ordinal.Compare(a.Definition, b.Definition);
            return order != 0 ? order : a.Original.CompareTo(b.Original);
        };
    }
}
#endif

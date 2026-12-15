using HsSim;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.SimpleTasks;

// 串行验收中，牌库和按 ID 再次取牌的生成效果必须看到同一份定义。
internal sealed class RecordedRules : IDisposable
{
    // 两版导出都标成 37.0.0.254477。只有已知的原始池能确定所用的旧规则。
    private const string PreBe = "0fc0a8e9de1b05f3ff650561694bbbc0c22847b0c3bdf43047c31c6d0db3d6b3";
    internal const string VioletHold = "0ffc85941d64bce909a63c255ea1ec85567d8d18593aab291eff421f838186cf";
    internal OfflinePoolManifest Pools { get; }
    private readonly List<Action> restore = new();

    private RecordedRules(OfflinePoolManifest pools) => Pools = pools;

    internal static RecordedRules Open(GameRecord record)
    {
        string hash = record.PoolManifestHash;
        if (record.ReplaySchema != 3 || record.BoardTransformAgeVersion != null ||
            hash is not (PinnedPoolFixture.Hash or PreBe or VioletHold)) return null;

        var pools = PoolSnapshots.Read(PoolSnapshots.PathFor(hash), hash, out var policy);
        var rules = new RecordedRules(pools);
        try
        {
            rules.Install370(policy);
            pools.Replay370 = true;
            return rules;
        }
        catch { rules.Dispose(); throw; }
    }

    private void Install370(OfflinePoolPolicy policy)
    {
        foreach (var member in policy.Members)
        {
            if (member.Scope == "Past") continue;
            var card = Cards.FromId(member.CardId);
            if (card.Cost != member.Cost)
            {
                if (card.Tags[GameTag.COST] != card.Cost)
                    throw new InvalidDataException("Invalid printed cost: " + card.Id);
                int cost = card.Cost;
                restore.Add(() => card.SetPrintedCost(cost));
                card.SetPrintedCost(member.Cost);
            }
            if (card.Id == "BE_012")
            {
                const GameTag tag = GameTag.TAG_SCRIPT_DATA_NUM_1;
                int threshold = card.Tags[tag];
                restore.Add(() => card.Tags[tag] = threshold);
                card.Tags[tag] = member.Tags[(int)tag];
            }
        }

        // 非收集衍生牌和旧亡语取自固定上游 8f58654，池文件未保存这两项。
        var fanatic = Cards.FromId("BE_013t5");
        int health = fanatic.Health;
        restore.Add(() => fanatic.SetPrintedStats(fanatic.ATK, health));
        fanatic.SetPrintedStats(fanatic.ATK, 3);

        var bat = Cards.FromId("EDR_892");
        var power = bat.Power;
        bool consumes = bat.ConsumesHistory;
        restore.Add(() => { bat.Power = power; bat.ConsumesHistory = consumes; });
        bat.ConsumesHistory = false;
        bat.Power = new Power { DeathrattleTask = new CustomTask((game, owner, source, target, stack) => {
            if (owner.BoardZone.IsFull) return;
            var pool = owner.GraveyardZone.OfType<Minion>()
                .Where(m => m.ToBeDestroyed && m.Card.Deathrattle && m.Card.Cost >= 5 && !m.Card.IsSameCardAs(source.Card)).ToArray();
            if (pool.Length == 0) return;
            var selected = pool.Length == 1 ? pool[0] : pool[game.Random.Next(pool.Length)];
            if (pool.Length > 1) game.OnRandomHappened(true);
            int position = EffectContext.DeathrattlePosition(owner, source);
            var raised = new TaskStack { Number = position + 1 };
            new SummonCopyTask(EntityType.TARGET, addToStack: true, side: SummonSide.NUMBER)
                .Process(game, owner, source, selected, raised);
            if (raised.Playables?.FirstOrDefault() is IPlayable revived)
                new SummonCopyTask(EntityType.TARGET, side: SummonSide.NUMBER)
                    .Process(game, owner, source, revived, new TaskStack { Number = position + 2 });
        }) };
    }

    public void Dispose()
    {
        Pools.Replay370 = false;
        foreach (var reset in restore) reset();
    }
}

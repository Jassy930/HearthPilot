using System.Reflection;
using HsSim;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static class CloneProof
{
    internal static void Benchmark()
    {
        var game = new Game(new GameConfig {
            RandomSeed = 1, StartPlayer = 1, SkipMulligan = true, History = true, Logging = false,
            Player1Deck = Enumerable.Repeat(Cards.FromId("CS2_231"), 30).ToList(),
            Player2Deck = Enumerable.Repeat(Cards.FromId("CS2_231"), 30).ToList()
        });
        game.StartGame();
        for (int i = 0; i < 8; i++) game.Process(EndTurnTask.Any(game.CurrentPlayer));
        foreach (var player in new[] { game.Player1, game.Player2 })
        foreach (string card in new[] { "NEW1_019", "EX1_007", "EX1_162", "EX1_604", "CS2_122" })
            Entity.FromCard(player, Cards.FromId(card), zone: player.BoardZone);
        game.AuraUpdate();
        var handlers = EventFields.SelectMany(f => EngineHandlers(f, game.TriggerManager)).ToArray();
        for (int i = 0; i < 250; i++) game.CloneExact();
        var timings = new List<double>();
        var bindingTimings = new List<double>();
        for (int trial = 0; trial < 5; trial++)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            var watch = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < 1000; i++) GC.KeepAlive(game.CloneExact());
            timings.Add(watch.Elapsed.TotalSeconds);
            watch.Restart();
            for (int i = 0; i < 1000; i++)
            foreach (var handler in handlers)
                GC.KeepAlive(Delegate.CreateDelegate(typeof(TriggerManager.TriggerHandler), handler.Target, handler.Method));
            bindingTimings.Add(watch.Elapsed.TotalSeconds);
        }
        double median = timings.OrderBy(x => x).ElementAt(2);
        double binding = bindingTimings.OrderBy(x => x).ElementAt(2);
        Console.WriteLine($"clone benchmark: turn={game.Turn}, entities={game.IdEntityDic.Count}, handlers={handlers.Length}, " +
            $"1000 clones, median of 5 after 250 warmups: {1000 / median:F0} clones/s ({median * 1000:F2} ms); " +
            $"delegate rebinding alone={binding * 1000:F2} ms ({binding / median:P1})");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new Exception(message);
    }

    private static readonly PropertyInfo RandomProperty = typeof(Game).GetProperty("Random", BindingFlags.Instance | BindingFlags.NonPublic);
    private static RngState Rng(Game game) => ((Util.DeepCloneableRandom)RandomProperty.GetValue(game)).CaptureState();

    private static List<PlayerTask> Legal(Game game) => game.CurrentPlayer.Options()
        .OrderBy(Key, StringComparer.Ordinal).ToList();

    private static string Key(PlayerTask task) => $"{task.PlayerTaskType}:{task.Controller.Id}:{task.Source?.Id}:{task.Target?.Id}:" +
        $"{(task is PlayCardTask play ? play.ZonePosition : 0)}:{task.ChooseOne}:" +
        (task is ChooseTask choice ? string.Join(",", choice.Choices) : "");

    private static void SameFuture(Game game, Game clone, int steps = 20)
    {
        var policy = new PolicyRandom(11);
        for (int i = 0; i < steps && game.State != State.COMPLETE; i++)
        {
            var legal = Legal(game);
            var clonedLegal = Legal(clone);
            Check(legal.Select(Key).SequenceEqual(clonedLegal.Select(Key)), "focused clone legal options");
            int index = policy.Index(legal.Count);
            Check(game.Process(legal[index]) && clone.Process(clonedLegal[index]), "focused continuation accepted");
            SameState(game, clone);
        }
    }

    private static void SameState(Game game, Game clone)
    {
        Check(Canonical.State(game) == Canonical.State(clone), "focused clone future state");
        Check(Rng(game).Equals(Rng(clone)), "focused clone future RNG");
        if (game.History)
            Check(game.PowerHistory.Last.Select(e => Canonical.Value(e)).SequenceEqual(
                clone.PowerHistory.Last.Select(e => Canonical.Value(e))), "focused clone future history");
    }

    private static void TigerDefinitions()
    {
        var tiger = Cards.FromId("TRL_309t");
        foreach (bool history in new[] { true, false })
        {
            var game = new Game(new GameConfig { RandomSeed = 1, StartPlayer = 1, SkipMulligan = true,
                History = history, Logging = false, FormatType = FormatType.FT_WILD });
            game.StartGame();
            game.Player1.BaseMana = 10;
            Play(game, "TRL_309");
            Play(game, "CS2_024");
            var clone = game.CloneExact(history);
            var snapshot = game.SaveSnapshot();
            var branch = game.CloneForSimulation(19, history);
            Play(branch, "CS2_029");
            var loaded = Game.LoadSnapshot(snapshot);
            Check(snapshot.SequenceEqual(loaded.SaveSnapshot()), "Tiger snapshot bytes changed on load");
            foreach (var state in new[] { game, clone, loaded, branch })
            {
                var tigers = state.Player1.BoardZone.Where(c => c.Card.Id == "TRL_309t").ToArray();
                int[] sizes = state == branch ? [2, 4] : [2];
                Check(tigers.Select(c => c.Card.ATK).SequenceEqual(sizes) && tigers.Select(c => c.Card.Health).SequenceEqual(sizes)
                    && tigers.Select(c => c.AttackDamage).SequenceEqual(sizes) && tigers.Select(c => c.BaseHealth).SequenceEqual(sizes),
                    "a later Tiger changed the first summon, a sibling or a saved game");
                Check(state.HistoryFacts.Query.Summons().Where(f => f.DbfId == tiger.AssetId)
                    .Select(f => f.Definition.Materialize().ATK).SequenceEqual(sizes), "the recorded Tiger definition changed");
            }
            Check(tiger.ATK == 1 && tiger.Health == 1 && tiger[GameTag.ATK] == 1 && tiger[GameTag.HEALTH] == 1,
                "Spirit of the Tiger changed the catalogue");
        }

        static void Play(Game game, string id)
        {
            var player = game.Player1;
            var card = Entity.FromCard(player, Cards.FromId(id), zone: player.HandZone);
            Check(game.Process(PlayCardTask.Any(player, card, card is Spell ? player.Opponent.Hero : null)), "playing " + id);
        }
    }

    private static void KazakusPotions()
    {
        foreach (var (seed, size, oil, fire, bloom, damage, armor) in new[] {
            (33, "11", "3", "2", "4", 3, 4), (16, "12", "17", "16", "18", 5, 7), (16, "13", "26", "25", "33", 8, 10) })
        {
            Card Part(string id) => Cards.FromId("CFM_621t" + id);
            var recipe = Part(size);
            var plain = Card.CreateKazakusPotion(recipe, Part(bloom), Part(oil), true);
            var game = new Game(new GameConfig { RandomSeed = seed, StartPlayer = 1, SkipMulligan = true,
                History = true, Logging = false, FormatType = FormatType.FT_WILD });
            game.StartGame();
            var player = game.Player1;
            player.BaseMana = 10;
            var kazakus = Entity.FromCard(player, Cards.FromId("CFM_621"), zone: player.HandZone);
            Check(game.Process(PlayCardTask.Any(player, kazakus)), "play Kazakus");
            foreach (string part in new[] { size, oil, fire })
            {
                int id = player.Choice.Choices.Single(i => game.IdEntityDic[i].Card.Id == Part(part).Id);
                Check(game.Process(ChooseTask.Pick(player, id)), "choose " + part);
            }
            var potion = player.HandZone.Last();
            var second = Card.CreateKazakusPotion(recipe, Part(bloom), Part(fire), true);
            Check(potion.Card.MustHaveTargetToPlay && second.MustHaveTargetToPlay && !plain.RequiresTarget && !recipe.RequiresTarget,
                "Heart of Fire must target in either position without changing sibling potions or the recipe");
            player.UsedMana = 0;
            Entity.FromCard(player, Cards.FromId("CS2_052"), zone: player.BoardZone);
            game.DeathProcessingAndAuraUpdate();
            var snapshot = game.SaveSnapshot();
            foreach (var state in new[] { game.CloneExact(), Game.LoadSnapshot(snapshot), game })
            {
                var owner = state.Player1;
                var hero = state.Player2.Hero;
                int hp = hero.Health;
                var play = Legal(state).Single(t => t.Source?.Id == potion.Id && t.Target == hero);
                Check(state.Process(play) && owner.Hero.Armor == armor && hp - hero.Health == damage + 1,
                    $"Kazakus {recipe.Cost}: both ingredients and Spell Damage must survive a clone and snapshot");
            }
        }
    }

    private static void ExtraHeroAttacks()
    {
        foreach (bool history in new[] { true, false })
        {
            var game = new Game(new GameConfig { RandomSeed = 1, StartPlayer = 1, SkipMulligan = true, History = history, Logging = false });
            game.StartGame();
            game.Player1.BaseMana = 10;
            var weapon = Entity.FromCard(game.Player1, Cards.FromId("TRL_325"), zone: game.Player1.HandZone);
            var victim = (Minion)Entity.FromCard(game.Player2, Cards.FromId("CS2_231"), zone: game.Player2.BoardZone);
            Check(game.Process(PlayCardTask.Any(game.Player1, weapon)), "Sul'thraze equipped");
            Check(game.Process(HeroAttackTask.Any(game.Player1, victim)), "Sul'thraze overkill attack");
            Check(game.Player1.Hero.ExtraAttacksThisTurn > 0 && game.Player1.Hero.CanAttack, "overkill grants extra attack");
            var clone = game.CloneExact(history: history);
            Check(clone.Player1.Hero.ExtraAttacksThisTurn == game.Player1.Hero.ExtraAttacksThisTurn, "extra attack backing field copied");
            Check(Legal(game).Select(Key).SequenceEqual(Legal(clone).Select(Key)), "extra attack legal options");
            Check(game.Process(HeroAttackTask.Any(game.Player1, game.Player2.Hero)) &&
                clone.Process(HeroAttackTask.Any(clone.Player1, clone.Player2.Hero)), "granted extra attack accepted by both");
            SameState(game, clone);
            SameFuture(game, clone);
        }
    }

    private static void EnchantmentIdentity()
    {
        var game = new Game(new GameConfig { RandomSeed = 1, StartPlayer = 1, SkipMulligan = true, History = true, Logging = false });
        game.StartGame();
        game.Player1.BaseMana = 10;
        var minion = (Minion)Entity.FromCard(game.Player1, Cards.FromId("CS2_231"), zone: game.Player1.BoardZone);
        Entity.FromCard(game.Player1, Cards.FromId("CS2_231"), zone: game.Player1.HandZone);
        var core = Entity.FromCard(game.Player1, Cards.FromId("UNG_067t1"), zone: game.Player1.HandZone);
        Check(game.Process(PlayCardTask.Any(game.Player1, core)), "Crystal Core played");
        var parent = game.Player1.AppliedEnchantments.Single(e => e.Card.Id == "UNG_067t1e");
        Check(minion.AppliedEnchantments.Any(e => ReferenceEquals(e.Creator, parent)), "Crystal Core child fixture");
        var clone = game.CloneExact(history: true);
        var clonedParent = (Enchantment)clone.IdEntityDic[parent.Id];
        var clonedMinion = (Minion)clone.IdEntityDic[minion.Id];
        Check(ReferenceEquals(clonedParent, clone.Player1.AppliedEnchantments.Single(e => e.Id == parent.Id)), "parent registry identity");
        Check(ReferenceEquals(clonedParent.OngoingEffect.Owner, clonedParent), "aura owner registry identity");
        foreach (var pair in clone.IdEntityDic)
        {
            if (pair.Value.AppliedEnchantments != null)
                foreach (var child in pair.Value.AppliedEnchantments)
                    Check(ReferenceEquals(child, clone.IdEntityDic[child.Id]), "attachment registry identity");
            if (pair.Value is Enchantment enchantment)
            {
                Check(ReferenceEquals(enchantment.Creator, clone.IdEntityDic[enchantment.Creator.Id]), "creator registry identity");
                Check(ReferenceEquals(enchantment.Target, enchantment.Target is Controller ?
                    clone.ControllerById(enchantment.Target.Id) : clone.IdEntityDic[enchantment.Target.Id]), "target registry identity");
            }
        }
        // Moving out of HAND_AND_BOARD exercises Aura.DeApply's creator reference comparison.
        game.Player1.BoardZone.Remove(minion);
        clone.Player1.BoardZone.Remove(clonedMinion);
        game.Player1.DeckZone.Add(minion);
        clone.Player1.DeckZone.Add(clonedMinion);
        game.AuraUpdate();
        clone.AuraUpdate();
        Check(!minion.AppliedEnchantments.Any(e => e.Creator == parent) &&
            !clonedMinion.AppliedEnchantments.Any(e => e.Creator == clonedParent), "aura child cleanup");
        Check(minion.AppliedEnchantments.Count == clonedMinion.AppliedEnchantments.Count, "no orphaned cloned children");
        Check(Canonical.State(game) == Canonical.State(clone), "Crystal Core cleanup state");
        SameFuture(game, clone);
    }

    private static readonly EventInfo[] EventFields = typeof(TriggerManager).GetEvents();

    private static Delegate[] EngineHandlers(EventInfo field, TriggerManager manager) =>
        manager.Events.GetSubscriptions(field.Name).Select(s => (Delegate)s.Handler)
        .Where(h => h.Method.Module.Assembly == typeof(Game).Assembly || h.Target?.GetType().Assembly == typeof(Game).Assembly)
        .ToArray();

    private static void SameSubscriptions(Game game, Game clone)
    {
        foreach (var field in EventFields)
        {
            var source = EngineHandlers(field, game.TriggerManager);
            var copied = EngineHandlers(field, clone.TriggerManager);
            Check(source.Length == copied.Length, $"engine handler count: {field.Name}");
            Check(game.TriggerManager.Events.GetSubscriptions(field.Name)
                .Where(s => source.Contains(s.Handler)).Select(s => s.Ordinal)
                .SequenceEqual(clone.TriggerManager.Events.GetSubscriptions(field.Name).Select(s => s.Ordinal)),
                $"engine registration ordinals: {field.Name}");
            for (int i = 0; i < source.Length; i++)
            {
                Check(source[i].Method == copied[i].Method, $"engine handler order: {field.Name}");
                Check(source[i].Target == null || !ReferenceEquals(source[i].Target, copied[i].Target),
                    $"engine handler source isolation: {field.Name}");
            }
        }
    }

    private static void SubscriptionOwnership()
    {
        var game = new Game(new GameConfig { RandomSeed = 1, StartPlayer = 1, SkipMulligan = true, History = true, Logging = false });
        game.StartGame();
        Entity.FromCard(game.Player1, Cards.FromId("NEW1_019"), zone: game.Player1.BoardZone);
        // Controllers in this fixture have no shield counter. Use a real static engine method.
        game.TriggerManager.EndTurnTrigger += SabberStoneCore.Actions.DeathContextRules.ResetShield;
        int diagnostics = 0;
        game.TriggerManager.EndTurnTrigger += _ => diagnostics++;
        game.TriggerManager.EndTurnTrigger += ExternalObserver;
        var clone = game.CloneExact(history: true);
        SameSubscriptions(game, clone);
        clone.Process(EndTurnTask.Any(clone.CurrentPlayer));
        Check(diagnostics == 0, "external diagnostic closure excluded");
        game.TriggerManager.EndTurnTrigger -= ExternalObserver;
        game.Process(EndTurnTask.Any(game.CurrentPlayer));
        Check(diagnostics == 1, "source diagnostic remains subscribed");
        SameState(game, clone);

        bool rejected = false;
        try { TriggerManager.CloneHandlers(UnmappedHandler(), new Dictionary<object, object>(), clone); }
        catch (InvalidOperationException e) when (e.Message.Contains("missing target mapping")) { rejected = true; }
        Check(rejected, "unmapped engine handler must fail, never disappear silently");
    }

    // Inherited code belongs to the engine, while the subscriber belongs to the test assembly.
    private sealed class ExternalManager : TriggerManager { }
    internal static TriggerManager.TriggerHandler UnmappedHandler() => new ExternalManager().OnEndTurnTrigger;

    private static void ExternalObserver(IEntity sender) => throw new Exception("external static observer leaked into clone");

    private static void DetachedCostSubscription()
    {
        var game = new Game(new GameConfig { RandomSeed = 1, StartPlayer = 1, SkipMulligan = true, History = true, Logging = false });
        game.StartGame();
        var ghoul = Entity.FromCard(game.Player1, Cards.FromId("ICC_700"), zone: game.Player1.HandZone);
        game.Player1.Hero.Damage = 3;
        game.Player1.Hero.TakeHeal(game.Player1.Hero, 1);
        game.AuraUpdate();
        Check(ghoul.Cost == 0, "Happy Ghoul cost triggered");
        Check(game.Process(PlayCardTask.Any(game.Player1, ghoul)), "Happy Ghoul played");
        var endTurn = EventFields.Single(f => f.Name == "EndTurnTrigger");
        Check(ghoul.OngoingEffect == null && game.Auras.Count == 0 && EngineHandlers(endTurn, game.TriggerManager).Length == 1,
            "played cost aura retains end-turn subscription outside aura registry");
        var clone = game.CloneExact(history: true).CloneExact(history: true);
        Check(clone.Auras.Count == 0 && clone.IdEntityDic[ghoul.Id].OngoingEffect == null, "detached clone does not reactivate cost aura");
        SameSubscriptions(game, clone);
        game.Process(EndTurnTask.Any(game.CurrentPlayer));
        clone.Process(EndTurnTask.Any(clone.CurrentPlayer));
        SameState(game, clone);
        Check(EngineHandlers(endTurn, game.TriggerManager).Length == 0 && EngineHandlers(endTurn, clone.TriggerManager).Length == 0,
            "detached cost handlers unsubscribe from their own games");
        SameFuture(game, clone);
    }

    private static void DetachedHeroSubscription()
    {
        var game = new Game(new GameConfig { RandomSeed = 1, StartPlayer = 1, SkipMulligan = true, History = true, Logging = false });
        game.StartGame();
        game.Player1.BaseMana = 10;
        var oldHero = game.Player1.Hero;
        var gonk = (Minion)Entity.FromCard(game.Player1, Cards.FromId("TRL_241"), zone: game.Player1.BoardZone);
        var jaina = Entity.FromCard(game.Player1, Cards.FromId("ICC_833"), zone: game.Player1.HandZone);
        Check(game.Process(PlayCardTask.Any(game.Player1, jaina)), "hero replaced with Frost Lich Jaina");
        gonk.Silence();
        Check(gonk.ActivatedTrigger == null && oldHero.Events.GetSubscriptions("AfterAttackTrigger").Count == 1,
            "old hero retains removed Gonk callback");
        var clone = game.CloneExact(history: true);
        EventOrdinalProof.Same(oldHero.Events, ((Character)clone.IdEntityDic[oldHero.Id]).Events, EventOrdinalProof.LocalChannels);
        Check(clone.IdEntityDic[gonk.Id].ActivatedTrigger == null, "removed Gonk trigger stays detached");
        SameFuture(game, clone);
    }

    private static void ExpiredEnchantments()
    {
        var game = new Game(new GameConfig { RandomSeed = 1, StartPlayer = 1, SkipMulligan = true, History = true, Logging = false });
        game.StartGame();
        var card = Entity.FromCard(game.Player1, Cards.FromId("CS2_231"), zone: game.Player1.BoardZone);
        SabberStoneCore.Actions.Generic.AddEnchantmentBlock(game, Cards.FromId("CS2_188o"), card, card);
        Check(game.OneTurnEffectEnchantments.Count == 1, "temporary enchantment fixture");
        game.Process(EndTurnTask.Any(game.CurrentPlayer));
        Check(game.OneTurnEffectEnchantments.Count == 0, "temporary enchantment expired");
        var clone = game.CloneExact(history: true);
        Check(clone.OneTurnEffectEnchantments.Count == 0, "clone must not reactivate expired enchantments");
        game.Process(EndTurnTask.Any(game.CurrentPlayer));
        clone.Process(EndTurnTask.Any(clone.CurrentPlayer));
        Check(game.PowerHistory.Last.Select(e => Canonical.Value(e)).SequenceEqual(
            clone.PowerHistory.Last.Select(e => Canonical.Value(e))), "expired enchantment does not emit cleanup twice");
    }

    private static void AncillaryRemoval()
    {
        var game = new Game(new GameConfig { RandomSeed = 1, StartPlayer = 1, SkipMulligan = true, History = true, Logging = false });
        game.StartGame();
        var card = Entity.FromCard(game.Player1, Cards.FromId("CS2_231"), zone: game.Player1.HandZone);
        SabberStoneCore.Actions.Generic.AddEnchantmentBlock(game, Cards.FromId("UNG_202e"), card, card);
        var clone = game.CloneExact(history: true);
        Check(game.Process(PlayCardTask.Any(game.Player1, card)) &&
            clone.Process(PlayCardTask.Any(clone.Player1, clone.IdEntityDic[card.Id])), "ancillary removal play accepted");
        Check(Canonical.State(game) == Canonical.State(clone), "clone preserves remove-when-played ancillary trigger");
    }

    private static void ChooseOneReferences()
    {
        var game = new Game(new GameConfig { RandomSeed = 1, History = true, Logging = false });
        var card = Entity.FromCard(game.Player1, Cards.FromId("TRL_343"), zone: game.Player1.HandZone);
        var clone = game.CloneExact(history: true);
        var branches = clone.IdEntityDic[card.Id].ChooseOnePlayables;
        Check(branches.Length == 4 && branches.All(branch => ReferenceEquals(branch, clone.IdEntityDic[branch.Id])),
            "all four Choose One branches must belong to cloned registry");
    }

    private static void RegistrationOrder()
    {
        var game = new Game(new GameConfig { RandomSeed = 42, History = true, Logging = false });
        // The older juggler is on the right; reconstruction by board position reverses its callbacks.
        Entity.FromCard(game.Player1, Cards.FromId("NEW1_019"), zone: game.Player1.BoardZone);
        Entity.FromCard(game.Player2, Cards.FromId("EX1_007"), zone: game.Player2.BoardZone);
        Entity.FromCard(game.Player1, Cards.FromId("NEW1_019"), zone: game.Player1.BoardZone, zonePos: 0);
        game.AuraUpdate();
        var clone = game.CloneExact(history: true);
        int start = game.PowerHistory.Full.Count, cloneStart = clone.PowerHistory.Full.Count;
        Entity.FromCard(game.Player1, Cards.FromId("CS2_231"), zone: game.Player1.BoardZone);
        Entity.FromCard(clone.Player1, Cards.FromId("CS2_231"), zone: clone.Player1.BoardZone);
        Check(game.PowerHistory.Full.Skip(start).Select(e => Canonical.Value(e)).SequenceEqual(
            clone.PowerHistory.Full.Skip(cloneStart).Select(e => Canonical.Value(e))), "clone preserves interleaved listener registration order after board insertion");
        Check(Canonical.State(game) == Canonical.State(clone), "reordered listeners keep future state");
    }

    private static void CloneBookkeeping()
    {
        var game = new Game(new GameConfig { RandomSeed = 1, History = true, Logging = false });
        int nextClone = game.NextCloneIndex;
        var clone = game.CloneExact();
        Check(game.NextCloneIndex == nextClone && clone.NextCloneIndex == nextClone,
            "exact cloning must not consume source clone index");
        var minion = (Minion)Entity.FromCard(game.Player1, Cards.FromId("EX1_335"), zone: game.Player1.BoardZone);
        clone = game.CloneExact();
        minion.IsExhausted = true;
        ((Minion)clone.IdEntityDic[minion.Id]).IsExhausted = true;
        Check(Canonical.State(game) == Canonical.State(clone), "history-disabled clone keeps source tag semantics");
        Check(clone.PowerHistory == null || clone.PowerHistory.Full.Count == 0, "history-disabled clone retains no history");

        foreach (bool history in new[] { true, false })
        {
            var pending = LocationProofs.Game(history: history);
            var owner = pending.Player1;
            var tide = LocationProofs.Minion(owner, "EX1_509");
            var victim = LocationProofs.Minion(owner);
            var location = LocationProofs.Location(owner);
            int attack = tide.AttackDamage;
            SabberStoneCore.Actions.Generic.SummonBlock(pending, (Minion)Entity.FromCard(owner, Cards.FromId("EX1_506")), -1, null);
            victim.Destroy();
            location.Destroy();
            pending.PowerHistory?.Last.Clear();
            var fork = pending.CloneExact(history);
            var simulation = pending.CloneForSimulation(19, history);
            foreach (var branch in new[] { fork, simulation, pending })
            {
                branch.DeathProcessingAndAuraUpdate();
                Check(((Minion)branch.IdEntityDic[tide.Id]).AttackDamage == attack + 1, "pending summon triggers once");
                Check(branch.IdEntityDic[victim.Id].Zone == branch.Player1.GraveyardZone &&
                    branch.IdEntityDic[location.Id].Zone == branch.Player1.GraveyardZone &&
                    branch.NumMinionsKilledThisTurn == 1, "mixed deaths settle on the correct branch");
            }
            SameState(pending, fork);
        }
    }

    private static void PendingReborns()
    {
        foreach (bool history in new[] { true, false })
        foreach (bool mixed in new[] { false, true })
        {
            var game = LocationProofs.Game(history: history);
            var p = game.Player1;
            var mummy = LocationProofs.Minion(p, "ULD_217");
            var gifted = LocationProofs.Minion(p);
            foreach (string id in new[] { "EDR_100t9e", "EDR_100t3e", "CS2_011o" })
                SabberStoneCore.Actions.Generic.AddEnchantmentBlock(game, Cards.FromId(id), p.Hero, gifted);
            gifted.Damage = 2;
            if (mixed) LocationProofs.Location(p).Destroy();
            gifted.Destroy();
            mummy.Destroy();
            game.GraveYard();
            Check(!game.IsSnapshotBoundary && game.TaskQueue.IsQuiescent, "Reborn awaits cleanup after death creation");
            game.PowerHistory?.Last.Clear();
            var exact = game.CloneExact(history);
            var simulation = game.CloneForSimulation(19, history);
            foreach (var branch in new[] { exact, simulation, game })
            {
                Check(branch.DarkGiftRebirths.TryGetValue(gifted.Id, out var saved) && saved.Enchantments.Length > 0 &&
                    saved.Enchantments.All(e => ReferenceEquals(e, branch.IdEntityDic[e.Id]) && e.Creator == branch.Player1.Hero),
                    "pending Reborn retains branch-local enchantments");
                branch.DeathProcessingAndAuraUpdate();
                var board = branch.Player1.BoardZone;
                Check(board.Count == 2 && board[0].Card.Id == mummy.Card.Id && board[0].Health == 1 &&
                    board[1].Card.Id == gifted.Card.Id && board[1].Health == 9 && board[1].HasTaunt && board[1].AttackDamage == 6 &&
                    board.All(m => m[GameTag.REBORN] == 0 && m[GameTag.HAS_BEEN_REBORN] == 1),
                    "printed and enchanted Reborn settle in play order");
                Check(branch.DarkGiftRebirths.Count == 0 && branch.HistoryFacts.Query.Reborns().Count() == 2,
                    "Reborn consumes each pending source once");
            }
            SameState(game, exact);
            foreach (var branch in new[] { exact, simulation, game })
            {
                LocationProofs.End(branch);
                Check(branch.Player1.BoardZone[1].AttackDamage == 5, "Micro Mummy grants +1 and Savage Roar expires");
            }
            SameState(game, exact);
        }
    }

    private static void QueuedDeathrattle()
    {
        var game = LocationProofs.Game();
        var hoarder = LocationProofs.Minion(game.Player1, "EX1_096");
        hoarder[GameTag.REBORN] = 1;
        hoarder.Destroy();
        game.GraveYard();
        int hand = game.Player1.HandZone.Count;
        bool rejected = false;
        try { game.CloneExact(); } catch (NotSupportedException) { rejected = true; }
        Check(rejected, "clone must not silently discard a queued Deathrattle");
        game.ProcessTasks();
        Check(game.Player1.HandZone.Count == hand + 1, "rejected clone leaves the Deathrattle intact");
        game.PowerHistory.Last.Clear();
        var clone = game.CloneExact(history: true);
        game.DeathProcessingAndAuraUpdate();
        clone.DeathProcessingAndAuraUpdate();
        SameState(game, clone);
    }

    private static void EnrageRemoval()
    {
        var game = new Game(new GameConfig { RandomSeed = 1, History = true, Logging = false });
        var minion = (Minion)Entity.FromCard(game.Player1, Cards.FromId("TLC_101"), zone: game.Player1.BoardZone);
        minion.Damage = 1;
        game.AuraUpdate();
        Check(minion.AppliedEnchantments?.Count == 1, "damaged enrage fixture has enchantment");
        var clone = game.CloneExact(history: true);
        Check(Canonical.State(game) == Canonical.State(clone), "enrage initial clone");
        minion.Damage = 0;
        ((Minion)clone.IdEntityDic[minion.Id]).Damage = 0;
        game.AuraUpdate();
        clone.AuraUpdate();
        Check(Canonical.State(game) == Canonical.State(clone), "enrage clone removes same enchantment when healed");
    }

    private static void FinjaRecruitment()
    {
        foreach (string id in new[] { "CFM_344", "CORE_CFM_344" })
        foreach (bool history in new[] { true, false })
        foreach (int spaces in new[] { 1, 2 })
        {
            var game = new Game(new GameConfig { RandomSeed = 1, StartPlayer = 1, SkipMulligan = true,
                History = history, Logging = false });
            game.StartGame();
            var player = game.Player1;
            var finja = (Minion)Entity.FromCard(player, Cards.FromId(id), zone: player.BoardZone);
            while (player.BoardZone.Count < Game.MAX_MINIONS_ON_BOARD - spaces)
                Entity.FromCard(player, Cards.FromId("CS2_231"), zone: player.BoardZone);
            var recruits = new[] { "EX1_508", "EX1_507" }.Select(card =>
                Entity.FromCard(player, Cards.FromId(card), zone: player.DeckZone)).ToArray();
            var victim = (Minion)Entity.FromCard(game.Player2, Cards.FromId("CS2_231"), zone: game.Player2.BoardZone);
            finja.IsExhausted = false;
            Check(game.Process(MinionAttackTask.Any(player, finja, victim)), "Finja lethal attack accepted");
            Check(player.DeckZone.Count == 2 - spaces && player.BoardZone.Count == Game.MAX_MINIONS_ON_BOARD,
                "Finja moves only recruits that fit from deck to board");
            foreach (var recruit in recruits)
                Check(player.DeckZone.Count(p => p.Id == recruit.Id) + player.BoardZone.Count(p => p.Id == recruit.Id) == 1,
                    "recruited entity belongs to exactly one zone");
            var clone = game.CloneExact(history: history);
            Check(game.Hash() == clone.Hash(), "Finja aura recruits retain identical clone hash");
            Check(Canonical.State(game) == Canonical.State(clone), "Finja recruits retain identical canonical state");
            SameFuture(game, clone);
        }
    }

    private static void ManaDisplayHistory()
    {
        foreach (string id in new[] { "JAIL_501", "BE_142" })
        {
            var game = LocationProofs.Game();
            var player = game.Player1;
            var driver = Core2026Proof.Add(player, "JAIL_462");
            player.BaseMana = driver.Cost + 2;
            var draw = Entity.FromCard(player, Cards.FromId(id), zone: player.DeckZone);
            var exact = game.CloneExact(history: true);
            var loaded = Game.LoadSnapshot(game.SaveSnapshot());
            foreach (var branch in new[] { game, exact, loaded })
            {
                Check(branch.Process(PlayCardTask.Any(branch.Player1, branch.IdEntityDic[driver.Id])), "Hogdriver draw");
                var held = branch.IdEntityDic[draw.Id];
                Check(held.Zone == branch.Player1.HandZone && held.Cost == 2, "drawn card tracks remaining mana");
            }
            SameState(game, exact);
            SameState(game, loaded);
        }
    }

    private static void WholeGameProbes()
    {
        var decks = Simulation.DeckIds("classic");
        string Probe(Action<Game> drift)
        {
            var record = new GameRecord { Suite = "classic", Player = decks[0], Opponent = decks[1],
                Seed = 9151221, Policy = "first", ClonePoints = [0, 1] };
            try
            {
                Simulation.Run(record, processed: task =>
                {
                    if (record.Actions.Count == 1) drift?.Invoke(task.Controller.Game);
                });
            }
            catch (InvariantException error) { return $"{error.Invariant}@{record.Actions.Count}"; }
            return "complete";
        }

        Check(Probe(null) == "complete", "overlapping clone probes must finish the game");
        var rng = Probe(g =>
        {
            var state = g.Random.CaptureState();
            g.Random.RestoreState(new RngState(state.State0, state.State1, state.DrawCount + 1));
        });
        var deck = Probe(g =>
        {
            var state = g.Random.CaptureState();
            g.Player2.DeckZone.Shuffle();
            g.Random.RestoreState(state);
        });
        var history = Probe(g => g.PowerHistory.Last.Clear());
        Check(rng == "clone.rng@1" && deck == "clone.deck@1" && history == "clone.history@1",
            $"first divergent action: rng={rng}, deck={deck}, history={history}");
    }

    internal static void Run()
    {
        WholeGameProbes();
        TigerDefinitions();
        KazakusPotions();
        ManaDisplayHistory();
        FinjaRecruitment();
        ExtraHeroAttacks();
        EnchantmentIdentity();
        SubscriptionOwnership();
        DetachedCostSubscription();
        DetachedHeroSubscription();
        ExpiredEnchantments();
        AncillaryRemoval();
        ChooseOneReferences();
        RegistrationOrder();
        CloneBookkeeping();
        PendingReborns();
        QueuedDeathrattle();
        EnrageRemoval();
        // Enchantments, persistent triggers, positional auras, random effects and removal.
        string[] cards = { "EX1_604", "EX1_007", "NEW1_019", "NEW1_020", "EX1_162", "CS2_122",
            "CS2_189", "EX1_019", "EX1_277", "CS2_024" };
        foreach (bool sourceHistory in new[] { true, false })
        foreach (bool captureHistory in new[] { true, false })
        foreach (long seed in new long[] { 1, 19, 42, 123 })
        {
            var game = new Game(new GameConfig {
                RandomSeed = seed, StartPlayer = -1, Shuffle = true, SkipMulligan = true,
                History = sourceHistory, Logging = false, FormatType = FormatType.FT_WILD,
                Player1HeroClass = CardClass.MAGE, Player2HeroClass = CardClass.MAGE,
                Player1Deck = Enumerable.Range(0, 30).Select(i => Cards.FromId(cards[i % cards.Length])).ToList(),
                Player2Deck = Enumerable.Range(0, 30).Select(i => Cards.FromId(cards[(i + 3) % cards.Length])).ToList()
            });
            game.StartGame();
            var policy = new PolicyRandom((ulong)seed);
            Game clone = null;
            int step = 0;
            while (game.State != State.COMPLETE && step < 2000)
            {
                if (step % 20 == 0)
                {
                    string before = Canonical.State(game);
                    RngState beforeRng = Rng(game);
                    int beforeIndex = game.NextCloneIndex, beforeHistory = game.PowerHistory?.Full.Count ?? 0;
                    clone = game.CloneExact(history: captureHistory);
                    SameSubscriptions(game, clone);
                    Check(Rng(game).Equals(beforeRng) && Rng(clone).Equals(beforeRng), "clone copies RNG without consuming source");
                    Check(game.NextCloneIndex == beforeIndex && (game.PowerHistory?.Full.Count ?? 0) == beforeHistory,
                        "clone leaves source counters/history untouched");
                    Check(Canonical.State(game) == before, $"clone mutated source: seed {seed}, step {step}");
                    Check(Canonical.State(clone) == before, $"clone.initial: seed {seed}, step {step}");
                }
                var legal = Legal(game);
                var cloneLegal = Legal(clone);
                Check(legal.Select(Key).SequenceEqual(cloneLegal.Select(Key)), $"clone.legal: seed {seed}, step {step}");
                int index = policy.Index(legal.Count);
                Check(game.Process(legal[index]) && clone.Process(cloneLegal[index]), "clone actions accepted");
                Check(Canonical.State(game) == Canonical.State(clone), $"clone.advance: seed {seed}, step {step}, action {Key(legal[index])}");
                Check(Rng(game).Equals(Rng(clone)), $"clone.rng: seed {seed}, step {step}");
                if (sourceHistory && captureHistory)
                    Check(game.PowerHistory.Last.Select(e => Canonical.Value(e)).SequenceEqual(
                        clone.PowerHistory.Last.Select(e => Canonical.Value(e))), $"clone.history: seed {seed}, step {step}");
                step++;
            }
            Check(game.State == State.COMPLETE, "clone proof game terminates");
        }
        Console.WriteLine("PASS clone state/RNG/history and 20-action futures; four seeds, four history modes, focused clone regressions");
    }
}

using SabberStoneCore.Enums;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

internal static class LegacySummonProof
{
    [GroupProof("summon-opponent-deck")]
    internal static void OpponentDeck()
    {
        foreach (bool second in new[] { false, true })
        foreach (string source in new[] { "DAL_058", "ICC_052" })
        foreach (bool ownFull in new[] { true, false })
        foreach (bool enemyFull in new[] { false, true })
        {
            var game = CorpseProof.NewGame(CardClass.HUNTER, enabled: false);
            if (second) End(game);
            var p = game.CurrentPlayer;
            if (source == "ICC_052") Summon(p, "FP1_009");
            for (int i = 0; ownFull && i < 6; ++i) Summon(p, "CS2_231");
            for (int i = 0; enemyFull && i < 7; ++i) Summon(p.Opponent, "CS2_231");
            VhWindowEventsProof.Deck(p.Opponent, "CS2_182", "CS2_008");
            PoolPilotProof.Resume(game, branch =>
            {
                var owner = branch.CurrentPlayer;
                var enemy = owner.Opponent;
                var target = enemy.DeckZone[0];
                var rng = branch.Random.CaptureState();
                Play(branch, owner, source, source == "ICC_052" ? owner.BoardZone[0] : null);
                string label = $"{source} P{owner.PlayerId} ownFull={ownFull} enemyFull={enemyFull}";
                Core2026Proof.Check(owner.BoardZone.IsFull == ownFull && enemy.BoardZone.Count == (enemyFull ? 7 : 1) &&
                    target.Controller == enemy && (enemyFull ? target.Zone == enemy.DeckZone : target.Zone == enemy.BoardZone),
                    label + " only the summoned minion's board needs space");
                Core2026Proof.Check(enemy.DeckZone.Count == (enemyFull ? 2 : 1) && enemy.DeckZone.TopCard.Card.Id == "CS2_008" &&
                    branch.Random.CaptureState().Equals(rng), label + " unique eligible target and remaining deck");
            });
        }
        Console.WriteLine("PASS opponent deck summons: both seats, Hecklebot or Play Dead on Deathlord, either board full");
    }

    [GroupProof("summon-stack-rush")]
    internal static void Rush()
    {
        foreach (bool second in new[] { false, true })
        foreach (string source in new[] { "BOT_069", "TRL_126" })
        foreach (int space in new[] { 1, 2, 3, 4 })
        {
            bool fromHand = source == "BOT_069";
            var game = CorpseProof.NewGame(fromHand ? CardClass.WARRIOR : CardClass.ROGUE, enabled: false);
            if (second) End(game);
            var p = game.CurrentPlayer;
            PoolPilotProof.EmptyHand(p);
            for (int i = 0; i < (fromHand ? 7 : 6) - space; ++i) Summon(p, "CS2_231");
            if (fromHand)
                for (int i = 0; i < 3; ++i) Add(p, "NEW1_018");
            else VhWindowEventsProof.Deck(p, "NEW1_018", "NEW1_018", "NEW1_018");
            PoolPilotProof.Resume(game, branch =>
            {
                var owner = branch.CurrentPlayer;
                var selected = (fromHand ? owner.HandZone.ToArray() : owner.DeckZone.ToArray()).Cast<Minion>().ToArray();
                Play(branch, owner, source);
                string label = $"{source} P{owner.PlayerId} space={space}";
                Core2026Proof.Check(selected.Count(m => m.Zone == owner.BoardZone) == Math.Min(space, 3) &&
                    selected.All(m => m.Zone == owner.BoardZone ? m.IsRush :
                        !m.IsRush && (fromHand ? m.Zone == owner.HandZone : m.Zone == owner.DeckZone)),
                    label + " Rush only on minions actually summoned");
            });
        }
        Console.WriteLine("PASS Rush after summoning: both seats, The Boomship and Captain Hooktusk, one to four slots");
    }
}

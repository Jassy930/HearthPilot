using System.Runtime.Serialization;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using static Core2026Proof;

internal static class SnapshotBranchProof
{
    [GroupProof("snapshot-branch")]
    internal static void Run()
    {
        foreach (int seat in new[] { 1, 2 })
        {
            foreach (bool fromHand in new[] { true, false })
                ReturnedCard(seat, fromHand);
            RetryFromOffer(seat);
        }
        foreach (bool corpses in new[] { false, true })
        foreach (bool reveal in new[] { false, true })
        foreach (bool legacy in new[] { false, true })
            Envelope(corpses, reveal, legacy);
        Console.WriteLine("PASS snapshot branch: both seats, returning hand entity, Rewind, v2-v6 and corrupt cursors");
    }

    private static void ReturnedCard(int seat, bool fromHand)
    {
        var game = CorpseProof.NewGame(CardClass.DRUID, enabled: false);
        if (seat == 2) End(game);
        var owner = game.CurrentPlayer;
        var body = fromHand ? Play(game, owner, "CS2_231") : Summon(owner, "CS2_231");
        game.SetRandomSeed(1);
        Play(game, owner, "EDR_232");
        Core2026Proof.Check(body.Zone == owner.DeckZone, "the public body returns to its own deck");
        var clone = game.CloneExact(history: true);
        long start = clone.PowerHistory.FirstFactSequence;
        Core2026Proof.Check(start == game.HistoryFacts.Sequence && clone.PowerHistory.Full.Count == 0, "fresh branch");

        void CheckDeck(Game branch)
        {
            var player = branch.CurrentPlayer;
            var known = OwnDeckLedger.Observe(branch, player, null).Known(branch, player);
            int expected = seat == 1 ? 26 : 25;
            Core2026Proof.Check(player.DeckZone.Count == expected && known.Count == 1 &&
                known.GetValueOrDefault("CS2_182") == expected, $"wrong known deck on seat {seat}, fromHand={fromHand}");
            Core2026Proof.Check(branch.PowerHistory.FirstFactSequence == start, "branch lost its first fact");
        }

        var before = clone.SaveSnapshot();
        Generic.Draw(clone.CurrentPlayer, clone.IdEntityDic[body.Id]);
        CheckDeck(clone);
        CheckDeck(Game.LoadSnapshot(clone.SaveSnapshot()));
        var early = Game.LoadSnapshot(before);
        Generic.Draw(early.CurrentPlayer, early.IdEntityDic[body.Id]);
        CheckDeck(early);
        Play(clone, clone.CurrentPlayer, "TIME_001");
        var pending = Game.LoadSnapshot(clone.SaveSnapshot());
        RewindTestHelpers.AnswerRewind(pending);
        CheckDeck(pending);
    }

    private static void RetryFromOffer(int seat)
    {
        var game = CorpseProof.NewGame(CardClass.DRUID, enabled: false);
        if (seat == 2) End(game);
        Summon(game.CurrentPlayer.Opponent, "CS2_231");
        game.SetRandomSeed(1);
        Play(game, game.CurrentPlayer, "TIME_001");
        var clone = game.CloneExact(history: true);
        RewindTestHelpers.AnswerRewind(clone);
        long first = clone.ReplayedFromHistoryCount.Value + 1L;
        Core2026Proof.Check(clone.PowerHistory.FirstFactSequence == first &&
            Game.LoadSnapshot(clone.SaveSnapshot()).PowerHistory.FirstFactSequence == first,
            "retry begins at the restored prefix when the fork was made at an offer");
    }

    private static void Envelope(bool corpses, bool reveal, bool legacy)
    {
        var game = CorpseProof.NewGame(enabled: corpses);
        game.RestoreSnapshotConfiguration(corpses, legacy);
        var card = game.Player1.HandZone[0];
        if (reveal) Generic.RevealCardBlock(game.Player1.Hero, card);
        var clone = game.CloneExact(history: true);
        foreach (var branch in new[] { game, game.CloneExact(history: false), clone })
        {
            byte[] bytes = branch.SaveSnapshot();
            using var reader = new BinaryReader(new MemoryStream(bytes));
            reader.ReadString();
            int version = branch == clone ? 6 : legacy ? 5 : reveal ? 4 : corpses ? 3 : 2;
            Core2026Proof.Check(reader.ReadInt32() == version, "snapshot envelope version");
            var loaded = Game.LoadSnapshot(bytes);
            Core2026Proof.Check(loaded.EnableCorpses == corpses && loaded.LegacyBoardTransformAgeReplay == legacy &&
                loaded.PowerHistory.TryGetPublicHandReveal(card.Id, 1, out _, out _) == reveal &&
                loaded.PowerHistory.FirstFactSequence == branch.PowerHistory.FirstFactSequence &&
                bytes.SequenceEqual(loaded.SaveSnapshot()), "snapshot envelope changed");
            if (version != 6) continue;
            reader.ReadString();
            reader.ReadString();
            var badFlags = (byte[])bytes.Clone();
            badFlags[reader.BaseStream.Position] |= 8;
            Reject(badFlags, "unknown flags");
            Reject(bytes[..^1], "truncated cursor");
            Reject(bytes.Append((byte)0).ToArray(), "trailing data");
            foreach (long invalid in new[] { -1L, 0L, branch.HistoryFacts.Sequence + 1 })
            {
                var corrupt = (byte[])bytes.Clone();
                using var writer = new BinaryWriter(new MemoryStream(corrupt));
                writer.BaseStream.Position = corrupt.Length - sizeof(long);
                writer.Write(invalid);
                Reject(corrupt, "invalid first fact " + invalid);
            }
        }
    }

    private static void Reject(byte[] bytes, string reason)
    {
        try { Game.LoadSnapshot(bytes); }
        catch (SerializationException) { return; }
        throw new Exception("branch snapshot accepted " + reason);
    }
}

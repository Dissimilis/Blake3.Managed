using System.Buffers.Binary;
using System.Runtime.InteropServices;

namespace Blake3.Managed.Tests;

[Collection(ParallelismCollection.Name)]
public class CheckpointTests
{
    private static readonly byte[] Key = HasherTests.MakeTestInput(32);
    private const string Context = "checkpoint tests";
    private const int PieceSize = 64 * 1024;

    private static Hasher Create(int mode) => mode switch
    {
        0 => Hasher.New(),
        1 => Hasher.NewKeyed(Key),
        _ => Hasher.NewDeriveKey(Context)
    };

    private static Blake3SubtreeContext CreatePieces(int mode, long total) => mode switch
    {
        0 => Blake3SubtreeContext.Create(PieceSize, total),
        1 => Blake3SubtreeContext.CreateKeyed(Key, PieceSize, total),
        _ => Blake3SubtreeContext.CreateDeriveKey(Context, PieceSize, total)
    };

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void RestoreAtBlockChunkAndSubtreeBoundaries(int mode)
    {
        var data = HasherTests.MakeTestInput(320 * 1024 + 97);
        using var reference = Create(mode);
        reference.Update(data);
        var expected = new byte[143];
        reference.Finalize(17, expected);

        foreach (int split in new[] { 0, 1, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2048,
                     3073, 4096, 5120, 8191, 8192, 8193, 16384, 24576, 32768, 65535, 65536,
                     65537, 128 * 1024, 256 * 1024, 264 * 1024, 320 * 1024, data.Length })
        foreach (bool join in new[] { false, true })
        {
            using var source = Create(mode);
            var prefix = data.AsSpan(0, split);
            if (join) source.UpdateWithJoin(prefix);
            else source.Update(prefix);
            Assert.Equal(split, source.Length);

            var saved = source.SaveState();
            var buffer = new byte[Hasher.MaxStateSize + 1];
            buffer.AsSpan().Fill(0xcc);
            int size = source.SaveState(buffer.AsSpan(1));
            Assert.Equal(saved, buffer[1..(size + 1)]);
            Assert.True(buffer.AsSpan(size + 1).IndexOfAnyExcept((byte)0xcc) < 0);

            using var restored = Create(mode);
            restored.Update("replace me"u8);
            Assert.True(restored.TryRestoreState(saved), $"mode={mode}, split={split}, join={join}");
            Assert.Equal(split, restored.Length);
            Assert.Equal(saved, restored.SaveState());
            Assert.Equal(source.Finalize(), restored.Finalize());

            if (join) restored.Update(data.AsSpan(split));
            else restored.UpdateWithJoin(data.AsSpan(split));
            var actual = new byte[expected.Length];
            restored.Finalize(17, actual);
            Assert.Equal(expected, actual);
            source.Update(data.AsSpan(split));
            Assert.Equal(reference.Finalize(), source.Finalize());
            restored.Reset();
            Assert.Equal(0, restored.Length);
        }
    }

    [Fact]
    public void GenericUpdatesCountBytes()
    {
        var data = HasherTests.MakeTestInput(128 * 1024);
        using var source = Hasher.New();
        source.Update<uint>(MemoryMarshal.Cast<byte, uint>(data.AsSpan(0, 64)));
        source.UpdateWithJoin<ushort>(MemoryMarshal.Cast<byte, ushort>(data.AsSpan(64)));
        using var restored = Hasher.New();
        Assert.True(restored.TryRestoreState(source.SaveState()));
        Assert.Equal(data.Length, restored.Length);
        Assert.Equal(Hasher.Hash(data), restored.Finalize());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void ResumeInANewContextIncludingCompletePieces(int mode)
    {
        var data = HasherTests.MakeTestInput(4 * PieceSize + 151);
        using var original = CreatePieces(mode, data.Length);
        using var ctx = CreatePieces(mode, data.Length);
        var pieces = new Blake3Subtree[ctx.PieceCount];
        int[] splits = { 0, 1025, 8192, PieceSize, 151 };
        var buffer = new byte[Blake3SubtreeHasher.MaxStateSize];
        for (int i = 0; i < pieces.Length; i++)
        {
            var bytes = data.AsSpan(i * PieceSize, (int)ctx.GetPieceLength(i));
            using var source = original.CreateSubtreeHasher(i);
            source.Update(bytes[..splits[i]]);
            int count = source.SaveState(buffer);
            Assert.Equal(source.SaveState(), buffer[..count]);
            using var restored = ctx.CreateSubtreeHasher(i);
            Assert.True(restored.TryRestoreState(buffer.AsSpan(0, count)));
            Assert.Equal(splits[i], restored.Length);
            if (splits[i] != bytes.Length) restored.Update(bytes[splits[i]..]);
            pieces[i] = restored.Finish();
        }

        using var expected = Create(mode);
        expected.Update(data);
        Assert.Equal(expected.Finalize(), ctx.Finalize(pieces));
    }

    [Fact]
    public void RepeatedCheckpointsAfterFragmentedUpdates()
    {
        using var h = Hasher.New();
        Assert.True(h.TryRestoreState(DeferredV1()));
        var data = new byte[16385];
        HasherTests.MakeTestInput(data.Length - 8192).CopyTo(data, 8192);
        for (int pos = 8192; pos < data.Length;)
        {
            int take = Math.Min(pos == 8192 ? 1 : 37, data.Length - pos);
            h.Update(data.AsSpan(pos, take));
            pos += take;
            var saved = h.SaveState();
            h.Reset();
            Assert.True(h.TryRestoreState(saved));
            Assert.Equal(pos, h.Length);
        }
        Assert.Equal(Hasher.Hash(data), h.Finalize());
    }

    [Fact]
    public void SingleUnalignedPieceCanResumeAndFinish()
    {
        var data = HasherTests.MakeTestInput(1597);
        using var ctx = Blake3SubtreeContext.Create(1601, data.Length);
        using var source = ctx.CreateSubtreeHasher(0);
        source.Update(data.AsSpan(0, 1301));
        using var resumed = ctx.CreateSubtreeHasher(0);
        Assert.True(resumed.TryRestoreState(source.SaveState()));
        resumed.Update(data.AsSpan((int)resumed.Length));
        Assert.Equal(Hasher.Hash(data), ctx.Finalize([resumed.Finish()]));
    }

    [Fact]
    public async Task WholeHasherCanMoveBetweenThreads()
    {
        // Capture the same mutable struct in the closure. A method group would box a copy.
        var h = Hasher.New();
        try
        {
            h.Update("first"u8);
            var saved = await Task.Factory.StartNew(() => h.SaveState(), CancellationToken.None,
                TaskCreationOptions.LongRunning, TaskScheduler.Default);
            h.Reset();
            Assert.True(h.TryRestoreState(saved));
            await Task.Run(() => h.Update("second"u8));
            Assert.Equal(Hasher.Hash("firstsecond"u8), h.Finalize());
        }
        finally
        {
            h.Dispose();
        }
    }

    [Fact]
    public async Task SequentialCallsCanMoveBetweenThreads()
    {
        using var ctx = Blake3SubtreeContext.Create(PieceSize);
        using var piece = ctx.CreateSubtreeHasher(0);
        piece.Update("first"u8);
        var saved = await Task.Run(() => piece.SaveState());
        piece.Update("second"u8);
        using var resumed = ctx.CreateSubtreeHasher(0);
        Assert.True(resumed.TryRestoreState(saved));
        await Task.Run(() => resumed.Update("second"u8));
        Assert.Equal(ctx.Finalize([piece.Finish()]), ctx.Finalize([resumed.Finish()]));
    }

    [Fact]
    public void RejectsMismatchedScopesAndKeysWithoutChangingTheReceiver()
    {
        using var ctx = Blake3SubtreeContext.CreateKeyed(Key, PieceSize, 4 * PieceSize);
        using var piece = ctx.CreateSubtreeHasher(0);
        piece.Update("checkpoint"u8);
        var saved = piece.SaveState();
        using var wrongTotal = Blake3SubtreeContext.CreateKeyed(Key, PieceSize, 4 * PieceSize - 1);
        using var unknown = Blake3SubtreeContext.CreateKeyed(Key, PieceSize);
        using var wrongSize = Blake3SubtreeContext.CreateKeyed(Key, PieceSize * 2, 4 * PieceSize);
        using var wrongKey = Blake3SubtreeContext.CreateKeyed(new byte[32], PieceSize, 4 * PieceSize);
        using var wrongMode = CreatePieces(0, 4 * PieceSize);
        foreach (var other in new[] { ctx, wrongTotal, unknown, wrongSize, wrongKey, wrongMode })
        {
            using var receiver = other.CreateSubtreeHasher(other == ctx ? 1 : 0);
            receiver.Update("abc"u8);
            var before = receiver.SaveState();
            Assert.False(receiver.TryRestoreState(saved));
            Assert.Equal(3, receiver.Length);
            Assert.Equal(before, receiver.SaveState());
        }

        using var whole = Hasher.NewKeyed(Key);
        Assert.False(whole.TryRestoreState(saved));
        Assert.False(piece.TryRestoreState(whole.SaveState()));
        using var keyed = Hasher.NewKeyed(new byte[32]);
        using var derived = Hasher.NewDeriveKey(Context);
        using var otherDerived = Hasher.NewDeriveKey("different");
        Assert.False(keyed.TryRestoreState(whole.SaveState()));
        Assert.False(derived.TryRestoreState(whole.SaveState()));
        Assert.False(otherDerived.TryRestoreState(derived.SaveState()));
    }

    [Fact]
    public void NeverSerializesTheInitialKeyOrUnusedBuffer()
    {
        using var h = Hasher.NewKeyed(Key);
        foreach (int n in new[] { 0, 1, 64, 65, 1024, 1025, 8192 })
        {
            h.Reset();
            h.Update(new byte[n]);
            var saved = h.SaveState();
            Assert.True(saved.AsSpan().IndexOf(Key) < 0);
            if (n <= 64) Assert.Equal(36 + n + 32, saved.Length);
        }
    }

    [Fact]
    public void CorruptionAndShortBuffersAreAtomic()
    {
        using var h = Hasher.New();
        h.Update(HasherTests.MakeTestInput(5 * 1024 + 123));
        var saved = h.SaveState();
        var shortBuffer = new byte[saved.Length - 1];
        Assert.Throws<ArgumentException>(() => h.SaveState(shortBuffer));
        Assert.Equal(new byte[shortBuffer.Length], shortBuffer);
        h.Update("more"u8);
        var before = h.SaveState();
        for (int i = 0; i < saved.Length; i++)
        {
            Assert.False(h.TryRestoreState(saved.AsSpan(0, i)));
            saved[i] ^= 1;
            Assert.False(h.TryRestoreState(saved));
            saved[i] ^= 1;
        }
        Assert.False(h.TryRestoreState([.. saved, 0]));
        Assert.False(h.TryRestoreState(new byte[Hasher.MaxStateSize + 1]));
        Assert.Equal(before, h.SaveState());
    }

    // Produced on AVX2 with one Update of 8 KiB. Even a scalar reader must be able
    // to finish with a deferred four-chunk subtree or merge it on the next update.
    private static byte[] DeferredV1() => Convert.FromHexString(
        "42334D530100030100200000000000000000000000000000000000000000000000000000" +
        "3694B08B169D1C322EF5E9D4DEE1A3D2536233851FFFD7977A8C1B5A0D51628F" +
        "64B687935A6F38F68A040817D157412BF934EC48790E6B34D85825252979E5BE" +
        "B1A00D73DE5239941EEE6FA3DAEA7A907BBFBCC0C3F0FCDDB0CD8F637581837F");

    [Fact]
    public void PortableV1Fixture()
    {
        using var h = Hasher.New();
        Assert.True(h.TryRestoreState(DeferredV1()));
        Assert.Equal(DeferredV1(), h.SaveState());
        Assert.Equal(Hasher.Hash(new byte[8192]), h.Finalize());
        h.Update(new byte[1]);
        Assert.Equal(Hasher.Hash(new byte[8193]), h.Finalize());
    }

    [Fact]
    public void KeyedPieceV1Fixture()
    {
        // The first 65 bytes of piece 1 in an all-zero file, with one compressed block.
        var saved = Convert.FromHexString(
            "42334D530110000041000000000000000100000000100000000000008813000000000000" +
            "0AA6F1969439F3102C433686FDCD6BA2582FCD0510C493BDB9823F0C330B9A7D00" +
            "00E2817B7CBB82AD27335D6F3842D4BF19D48973955709146FC5D6A1F8B4D6D6");
        using var ctx = Blake3SubtreeContext.CreateKeyed(Key, 4096, 5000);
        using var piece = ctx.CreateSubtreeHasher(1);
        Assert.True(piece.TryRestoreState(saved));
        Assert.Equal(65, piece.Length);
        Assert.Equal(saved, piece.SaveState());
        piece.Update(new byte[904 - 65]);
        var first = ctx.HashSubtree(new byte[4096], 0);
        Assert.Equal(Hasher.HashKeyed(Key, new byte[5000]), ctx.Finalize([first, piece.Finish()]));
    }

    [Fact]
    public void DeriveKeyJoinV1Fixture()
    {
        // UpdateWithJoin deferred the last 16 chunks of a 32 KiB input.
        var saved = Convert.FromHexString(
            "42334D530140050100800000000000000000000000000000000000000000000000000000" +
            "B353D8FFD3BA151CB5E577CEA8960441AB7550336AECD3F92E7C7B8BD788A9C53B" +
            "FF80E46169A32523662C9E74A8EFCC45055D6B16B86339C65069CC29827677C4FC" +
            "C920F5C4A82C958A0A13B14794F99BC8BB09B40662CB16437B7981DCA30C");
        using var h = Hasher.NewDeriveKey(Context);
        Assert.True(h.TryRestoreState(saved));
        Assert.Equal(saved, h.SaveState());
        h.Update(new byte[1]);
        using var expected = Hasher.NewDeriveKey(Context);
        expected.Update(new byte[32769]);
        Assert.Equal(expected.Finalize(), h.Finalize());
    }

    [Fact]
    public void DeferredSingleChunkV1Fixture()
    {
        var saved = Convert.FromHexString(
            "42334D530100010100080000000000000000000000000000000000000000000000000000" +
            "91715AD631C858232D522CC2FF678052288C8C540FC6AB6C5FA5104CB63E0D39F0" +
            "EEF3B0033ABB623278828FCC75F90C65BDE353141EC7C6854EAE1C515B93CAD848" +
            "ABCDD7543E21E5B1D827DF839BFC91FE0A4B02EDEAB0ABC6AE84F53F2E57");
        using var h = Hasher.New();
        Assert.True(h.TryRestoreState(saved));
        Assert.Equal(Hasher.Hash(new byte[2048]), h.Finalize());
        h.Update(new byte[1]);
        Assert.Equal(Hasher.Hash(new byte[2049]), h.Finalize());
    }

    [Theory]
    [InlineData(2, 3, 1, 8192)] // version
    [InlineData(1, 3, 2, 8192)] // stack count
    [InlineData(1, 255, 1, 8192)] // oversized shift
    [InlineData(1, 4, 1, 8192)] // no left sibling
    [InlineData(1, 3, 1, 8193)] // partial deferred chunk
    [InlineData(1, 3, 1, 7168)] // misaligned subtree
    [InlineData(1, 3, 1, -1)]
    [InlineData(1, 0, 1, 1025)] // wrong payload size
    public void StructuralChecksApplyEvenWithAValidChecksum(byte version, byte pending, byte depth, long length)
    {
        var saved = DeferredV1();
        saved[4] = version;
        saved[6] = pending;
        saved[7] = depth;
        BinaryPrimitives.WriteInt64LittleEndian(saved.AsSpan(8), length);
        Hasher.Hash(saved.AsSpan(0, saved.Length - 32), saved.AsSpan(saved.Length - 32));
        using var h = Hasher.New();
        Assert.False(h.TryRestoreState(saved));
        Assert.Equal(0, h.Length);
    }

    [Fact]
    public void RestoringAShortPrefixClearsTheOldStackBeforeDispose()
    {
        var h = Hasher.NewKeyed(Key);
        var empty = h.SaveState();
        h.Update(HasherTests.MakeTestInput(63 * 1024 + 17));
        Assert.True(h.TryRestoreState(empty));
        Assert.Equal(0, h.Length);
        h.Dispose();
        var bytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateSpan(ref h, 1));
        Assert.True(bytes.Count((byte)0) >= bytes.Length - 8);
    }

    [Fact]
    public void RejectsACheckpointPastTheEndOfThePiece()
    {
        using var ctx = Blake3SubtreeContext.Create(1024, 1025);
        using var piece = ctx.CreateSubtreeHasher(1);
        using var other = Blake3SubtreeContext.Create(1024, 1026);
        using var source = other.CreateSubtreeHasher(1);
        source.Update("ab"u8);
        var saved = source.SaveState();
        BinaryPrimitives.WriteInt64LittleEndian(saved.AsSpan(28), 1025);
        Hasher.Hash(saved.AsSpan(0, saved.Length - 32), saved.AsSpan(saved.Length - 32));
        Assert.False(piece.TryRestoreState(saved));
        Assert.Equal(0, piece.Length);
        piece.Update("a"u8);
        piece.Finish();
    }

    [Fact]
    public void HonorsLifecycleGuards()
    {
        var h = default(Hasher);
        Assert.Throws<InvalidOperationException>(() => h.Length);
        Assert.Throws<InvalidOperationException>(() => h.SaveState());
        Assert.Throws<InvalidOperationException>(() => h.TryRestoreState([]));
        using var ctx = Blake3SubtreeContext.Create(1024);
        var piece = ctx.CreateSubtreeHasher(0);
        piece.Update("done"u8);
        var saved = piece.SaveState();
        piece.Finish();
        Assert.Throws<InvalidOperationException>(() => piece.SaveState());
        Assert.Throws<InvalidOperationException>(() => piece.TryRestoreState(saved));
        piece.Dispose();
        Assert.Throws<ObjectDisposedException>(() => piece.SaveState());
        Assert.Throws<ObjectDisposedException>(() => piece.TryRestoreState(saved));
    }
}

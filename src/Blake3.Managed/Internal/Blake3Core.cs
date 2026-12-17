using System.Buffers;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;

namespace Blake3.Managed.Internal;

internal static partial class Blake3Core
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void CompressInPlace(ReadOnlySpan<uint> cv, ReadOnlySpan<uint> block,
        ulong counter, uint blockLen, uint flags,
        Span<uint> output)
    {
        if (CompressSse41.IsSupported)
        {
            CompressSse41.Compress(cv, block, counter, blockLen, flags, output);
        }
        else
        {
            CompressScalar.Compress(cv, block, counter, blockLen, flags, output);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void CompressCv(ReadOnlySpan<uint> cv, ReadOnlySpan<uint> block,
        ulong counter, uint blockLen, uint flags,
        Span<uint> chainingValue)
    {
        if (CompressSse41.IsSupported)
        {
            CompressSse41.CompressChainingValue(cv, block, counter, blockLen, flags, chainingValue);
        }
        else
        {
            CompressScalar.CompressChainingValue(cv, block, counter, blockLen, flags, chainingValue);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void HashChunkCv(ReadOnlySpan<uint> key, ReadOnlySpan<byte> chunk, ulong chunkCounter, uint flags, Span<uint> cv)
    {
        if (CompressSse41.IsSupported)
        {
            CompressSse41.HashChunkCv(key, chunk.Slice(0, Blake3Constants.ChunkLen), chunkCounter, flags, cv);
            return;
        }

        if (BitConverter.IsLittleEndian)
        {
            CompressScalar.HashChunk(key, chunkCounter, flags, false, chunk.Slice(0, Blake3Constants.ChunkLen), cv);
            return;
        }

        key[..8].CopyTo(cv);

        for (int blockIdx = 0; blockIdx < 15; blockIdx++)
        {
            ReadOnlySpan<uint> blockWords = MemoryMarshal.Cast<byte, uint>(chunk.Slice(blockIdx * 64, 64));
            uint blockFlags = flags | (blockIdx == 0 ? Blake3Constants.ChunkStart : 0u);
            CompressCv(cv, blockWords, chunkCounter, Blake3Constants.BlockLen, blockFlags, cv);
        }

        ReadOnlySpan<uint> lastBlockWords = MemoryMarshal.Cast<byte, uint>(chunk.Slice(15 * 64, 64));
        CompressCv(cv, lastBlockWords, chunkCounter, Blake3Constants.BlockLen,
            flags | Blake3Constants.ChunkEnd, cv);
    }

    /// <summary>
    /// Hashes a single chunk straight into a 32-byte destination.
    /// </summary>
    /// <remarks>
    /// The default one-shot case. The general path computes all 16 root words, copies 32 of the
    /// 64 resulting bytes into a scratch buffer, and copies them again into the returned Hash.
    /// None of that is needed for a 32-byte digest: the root output's first eight words are
    /// exactly the chaining value, so CompressCv produces the answer directly, and it can be
    /// written into the caller's buffer with no intermediate copy at all.
    /// </remarks>
    [SkipLocalsInit]
    internal static void HashOneChunkRoot32(ReadOnlySpan<uint> key, ulong chunkCounter, uint flags,
        Span<byte> output, ReadOnlySpan<byte> input)
    {
        if (!CompressSse41.IsSupported && BitConverter.IsLittleEndian
            && input.Length > Blake3Constants.BlockLen)
        {
            // The scalar path (every ARM64 CPU) for more than one block: one fused loop with
            // the chaining value in registers. A single block keeps the direct path below,
            // which measured faster for 4- and 64-byte inputs on a Cortex-A73.
            CompressScalar.HashChunk(key, chunkCounter, flags, true, input,
                MemoryMarshal.Cast<byte, uint>(output));
            return;
        }

        if (input.Length <= Blake3Constants.BlockLen)
        {
            // One block, which is the overwhelmingly common short-input case.
            if (CompressSse41.IsSupported && flags == 0 && chunkCounter == 0)
            {
                // Default unkeyed hash: every compression state row except the message and the
                // block length is a compile-time constant, and the message is assembled in
                // registers, so this touches no scratch memory at all.
                CompressSse41.CompressRootIvSingleBlock(input, MemoryMarshal.Cast<byte, uint>(output));
                return;
            }

            if (CompressSse41.IsSupported && input.Length != Blake3Constants.BlockLen)
            {
                // Keyed or derive-key short input: the message is assembled in registers instead
                // of a padded stack block. A full 64-byte block is compressed where it lies below.
                CompressSse41.HashChunkRoot32(key, chunkCounter, flags, input,
                    MemoryMarshal.Cast<byte, uint>(output));
                return;
            }

            // No SSE: the generic compressor needs a padded block. No
            // compression has happened yet, so the chaining value is still the key and is passed
            // straight through rather than copied into a scratch buffer.
            uint singleFlags = flags | Blake3Constants.ChunkStart
                               | Blake3Constants.ChunkEnd | Blake3Constants.Root;

            if (input.Length == Blake3Constants.BlockLen)
            {
                StoreRoot32(key, input, chunkCounter, (uint)input.Length, singleFlags, output);
                return;
            }

            // Scratch is declared here, not at the top of the method: the fast paths above never
            // touch it, and hoisting it made every short hash carry the frame for a buffer it
            // did not use.
            Span<byte> padded = stackalloc byte[Blake3Constants.BlockLen];
            ZeroBlock(padded);
            CopyUpTo64(input, padded);
            StoreRoot32(key, padded, chunkCounter, (uint)input.Length, singleFlags, output);
            return;
        }

        if (CompressSse41.IsSupported && flags == 0 && chunkCounter == 0)
        {
            // Multi-block default unkeyed chunk: the fused loop keeps the chaining value in
            // registers across every block instead of round-tripping it through memory. Placed
            // after the single-block case, which has a cheaper constant-state path of its own.
            CompressSse41.HashChunkRoot32Iv(input, MemoryMarshal.Cast<byte, uint>(output));
            return;
        }

        if (CompressSse41.IsSupported)
        {
            CompressSse41.HashChunkRoot32(key, chunkCounter, flags, input,
                MemoryMarshal.Cast<byte, uint>(output));
            return;
        }

        Span<uint> cv = stackalloc uint[8];
        key[..8].CopyTo(cv);

        int pos = 0;
        int blocksCompressed = 0;

        while (pos + Blake3Constants.BlockLen < input.Length)
        {
            ReadOnlySpan<uint> blockWords = MemoryMarshal.Cast<byte, uint>(input.Slice(pos, Blake3Constants.BlockLen));
            uint blockFlags = flags | (blocksCompressed == 0 ? Blake3Constants.ChunkStart : 0u);
            CompressCv(cv, blockWords, chunkCounter, Blake3Constants.BlockLen, blockFlags, cv);
            pos += Blake3Constants.BlockLen;
            blocksCompressed++;
        }

        // Same again for the tail: an input that is an exact multiple of the block size ends on a
        // full block, which needs neither zeroing nor copying.
        int remaining = input.Length - pos;
        uint tailFlags = flags | Blake3Constants.ChunkEnd | Blake3Constants.Root;

        if (remaining == Blake3Constants.BlockLen)
        {
            StoreRoot32(cv, input.Slice(pos), chunkCounter, (uint)remaining, tailFlags, output);
            return;
        }

        Span<byte> lastBlock = stackalloc byte[Blake3Constants.BlockLen];
        ZeroBlock(lastBlock);
        CopyUpTo64(input.Slice(pos, remaining), lastBlock);
        StoreRoot32(cv, lastBlock, chunkCounter, (uint)remaining, tailFlags, output);
    }

    /// <summary>
    /// Copies 1..63 bytes without leaving the caller's code.
    /// </summary>
    /// <remarks>
    /// Span.CopyTo bottoms out in Buffer.Memmove, an out-of-line call with its own size dispatch.
    /// For a 4-byte hash that call is a visible share of the total. The overlapping-load ladder
    /// below is the standard small-copy shape and compiles to a couple of instructions per case.
    /// The destination is already zeroed, so writing past the source length is not a concern --
    /// but every write here stays within the copied region anyway.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void CopyUpTo64(ReadOnlySpan<byte> src, Span<byte> dst)
    {
        int n = src.Length;
        ref byte s = ref MemoryMarshal.GetReference(src);
        ref byte d = ref MemoryMarshal.GetReference(dst);

        if (n == 64)
        {
            Unsafe.WriteUnaligned(ref d, Unsafe.ReadUnaligned<Vector128<byte>>(ref s));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref d, 16), Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.Add(ref s, 16)));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref d, 32), Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.Add(ref s, 32)));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref d, 48), Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.Add(ref s, 48)));
        }
        else if (n >= 32)
        {
            Unsafe.WriteUnaligned(ref d, Unsafe.ReadUnaligned<Vector128<byte>>(ref s));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref d, 16), Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.Add(ref s, 16)));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref d, n - 32), Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.Add(ref s, n - 32)));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref d, n - 16), Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.Add(ref s, n - 16)));
        }
        else if (n >= 16)
        {
            Unsafe.WriteUnaligned(ref d, Unsafe.ReadUnaligned<Vector128<byte>>(ref s));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref d, n - 16), Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.Add(ref s, n - 16)));
        }
        else if (n >= 8)
        {
            Unsafe.WriteUnaligned(ref d, Unsafe.ReadUnaligned<ulong>(ref s));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref d, n - 8), Unsafe.ReadUnaligned<ulong>(ref Unsafe.Add(ref s, n - 8)));
        }
        else if (n >= 4)
        {
            Unsafe.WriteUnaligned(ref d, Unsafe.ReadUnaligned<uint>(ref s));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref d, n - 4), Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref s, n - 4)));
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                Unsafe.Add(ref d, i) = Unsafe.Add(ref s, i);
            }
        }
    }

    /// <summary>
    /// Zeroes a 64-byte block with inline stores.
    /// </summary>
    /// <remarks>
    /// Span.Clear() is an out-of-line memset call. That is the right choice for large buffers and
    /// the wrong one here: the whole short-input hash is under 100 ns, so a call plus its
    /// size-dispatch costs a visible fraction of it. Four 128-bit stores have no call at all.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ZeroBlock(Span<byte> block)
    {
        ref byte dst = ref MemoryMarshal.GetReference(block);
        Unsafe.WriteUnaligned(ref dst, default(Vector128<byte>));
        Unsafe.WriteUnaligned(ref Unsafe.Add(ref dst, 16), default(Vector128<byte>));
        Unsafe.WriteUnaligned(ref Unsafe.Add(ref dst, 32), default(Vector128<byte>));
        Unsafe.WriteUnaligned(ref Unsafe.Add(ref dst, 48), default(Vector128<byte>));
    }

    /// <summary>
    /// Compresses the final block and writes the 32 root bytes, in little-endian order.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreRoot32(ReadOnlySpan<uint> cv, ReadOnlySpan<byte> block,
        ulong chunkCounter, uint blockLen, uint flags, Span<byte> output)
    {
        ReadOnlySpan<uint> blockWords = MemoryMarshal.Cast<byte, uint>(block);

        if (BitConverter.IsLittleEndian)
        {
            // Straight into the destination; the words are already in the right byte order.
            CompressCv(cv, blockWords, chunkCounter, blockLen, flags,
                MemoryMarshal.Cast<byte, uint>(output));
            return;
        }

        Span<uint> words = stackalloc uint[8];
        CompressCv(cv, blockWords, chunkCounter, blockLen, flags, words);
        for (int i = 0; i < 8; i++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(output.Slice(i * 4), words[i]);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void HashOneChunk(ReadOnlySpan<uint> key, ulong chunkCounter, uint flags, Span<byte> output, ReadOnlySpan<byte> input)
    {
        if (input.Length <= Blake3Constants.BlockLen && output.Length == Blake3Constants.BlockLen
            && BitConverter.IsLittleEndian && CompressSse41.IsSupported)
        {
            CompressSse41.CompressPartialBlockRoot64(key, input, chunkCounter,
                flags | Blake3Constants.ChunkStart | Blake3Constants.ChunkEnd | Blake3Constants.Root,
                MemoryMarshal.Cast<byte, uint>(output));
            return;
        }

        Span<uint> cv = stackalloc uint[8];
        key[..8].CopyTo(cv);

        int pos = 0;
        int blocksCompressed = 0;

        while (pos + Blake3Constants.BlockLen < input.Length)
        {
            ReadOnlySpan<uint> blockWords = MemoryMarshal.Cast<byte, uint>(input.Slice(pos, Blake3Constants.BlockLen));
            uint blockFlags = flags | (blocksCompressed == 0 ? Blake3Constants.ChunkStart : 0u);
            CompressCv(cv, blockWords, chunkCounter, Blake3Constants.BlockLen, blockFlags, cv);
            pos += Blake3Constants.BlockLen;
            blocksCompressed++;
        }

        Span<byte> lastBlock = stackalloc byte[Blake3Constants.BlockLen];
        lastBlock.Clear();
        int remaining = input.Length - pos;
        if (remaining > 0)
            input.Slice(pos, remaining).CopyTo(lastBlock);

        ReadOnlySpan<uint> lastBlockWords = MemoryMarshal.Cast<byte, uint>(lastBlock);
        uint lastFlags = flags | Blake3Constants.ChunkEnd | Blake3Constants.Root
                         | (blocksCompressed == 0 ? Blake3Constants.ChunkStart : 0u);

        Span<uint> state = stackalloc uint[16];
        CompressInPlace(cv, lastBlockWords, chunkCounter, (uint)remaining, lastFlags, state);

        Span<byte> stateBytes = MemoryMarshal.AsBytes(state);
        int toCopy = Math.Min(output.Length, 64);
        stateBytes.Slice(0, toCopy).CopyTo(output);
    }

    /// <summary>
    /// Entry point for inputs above the serial tree's range.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static void HashLargeParallel(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
        uint flags, Span<byte> output, int maxDegreeOfParallelism = -1)
    {
        Blake3Tree.HashAllAtOnceParallel(input, key, flags, output, maxDegreeOfParallelism);
    }

    /// <summary>
    /// Reduces <paramref name="numCvs"/> chaining values (a power of two, stored
    /// contiguously in <paramref name="cvs"/>) to a single CV at cvs[0..8] by hashing
    /// parent nodes level by level, 16/8/2 parents at a time where possible.
    /// </summary>
    [SkipLocalsInit]
    internal static void ReduceCvs(Span<uint> cvs, int numCvs, ReadOnlySpan<uint> key, uint flags)
        => ReduceCvsTo(cvs, numCvs, 1, key, flags);

    /// <summary>
    /// Reduces <paramref name="numCvs"/> chaining values (a power of two >= 2) down to two CVs
    /// at <c>cvs[0..8]</c> (left half) and <c>cvs[8..16]</c> (right half).
    /// </summary>
    [SkipLocalsInit]
    internal static void ReduceCvsToTwo(Span<uint> cvs, int numCvs, ReadOnlySpan<uint> key, uint flags)
        => ReduceCvsTo(cvs, numCvs, 2, key, flags);

    [SkipLocalsInit]
    private static void ReduceCvsTo(Span<uint> cvs, int numCvs, int targetCvs, ReadOnlySpan<uint> key, uint flags)
    {
        uint parentFlags = flags | Blake3Constants.Parent;
        Span<uint> block = stackalloc uint[16];
        while (numCvs > targetCvs)
        {
            int numParents = numCvs >> 1;
            int p = 0;
            if (HashManyAvx2.IsSupported)
            {
#if NET8_0_OR_GREATER
                if (HashManyAvx512.IsSupported)
                {
                    for (; p + 16 <= numParents; p += 16)
                    {
                        HashParentsInPlaceAvx512(cvs, p, key, parentFlags);
                    }
                }
#endif
                for (; p + 8 <= numParents; p += 8)
                {
                    HashParentsInPlace(cvs, p, key, parentFlags);
                }

                // A tail of 3..7 parents through the 8-way kernel, ignoring the spare lanes, as
                // the one-shot tree does. The kernel loads all its input before storing, and the
                // spare lanes read and write only words beyond the live CVs of this level.
                if (numParents - p >= 3 && cvs.Length >= p * 16 + 128)
                {
                    HashParentsInPlace(cvs, p, key, parentFlags);
                    p = numParents;
                }
                else
                {
                    for (; p + 2 <= numParents; p += 2)
                    {
                        HashTwoAvx2.HashParents2(cvs.Slice(p * 16, 32), key, parentFlags, cvs.Slice(p * 8, 16));
                    }
                }
            }
            else if (HashManyNeon.IsSupported)
            {
                for (; p + 4 <= numParents; p += 4)
                {
                    HashParentsInPlaceNeon(cvs, p, key, parentFlags);
                }
            }
            for (; p < numParents; p++)
            {
                // Copy the block out first: the output (cvs[p*8..]) can overlap it.
                cvs.Slice(p * 16, 16).CopyTo(block);
                CompressCv(key, block, 0, Blake3Constants.BlockLen, parentFlags, cvs.Slice(p * 8, 8));
            }
            numCvs = numParents;
        }
    }

#if NET8_0_OR_GREATER
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void HashParentsInPlaceAvx512(Span<uint> cvs, int p, ReadOnlySpan<uint> key, uint parentFlags)
    {
        HashManyAvx512.HashParents16(cvs.Slice(p * 16, 256), key, parentFlags, cvs.Slice(p * 8, 128));
    }
#endif

    // Non-inlined wrapper so ReduceCvs itself stays small; keeps the AVX2 codegen isolated.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void HashParentsInPlace(Span<uint> cvs, int p, ReadOnlySpan<uint> key, uint parentFlags)
    {
        HashManyAvx2.HashParents8(cvs.Slice(p * 16, 128), key, parentFlags, cvs.Slice(p * 8, 64));
    }

    // As above for the 4-way NEON parent kernel.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void HashParentsInPlaceNeon(Span<uint> cvs, int p, ReadOnlySpan<uint> key, uint parentFlags)
    {
        HashManyNeon.HashParents4(cvs.Slice(p * 16, 64), key, parentFlags, cvs.Slice(p * 8, 32));
    }

    public static void WordsFromLeBytes(ReadOnlySpan<byte> bytes, Span<uint> words)
    {
        if (BitConverter.IsLittleEndian)
        {
            MemoryMarshal.Cast<byte, uint>(bytes.Slice(0, 32)).CopyTo(words);
        }
        else
        {
            for (int i = 0; i < 8; i++)
            {
                words[i] = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(i * 4));
            }
        }
    }

    internal partial struct ChunkState
    {
        private unsafe fixed uint _cv[8];
        internal ulong ChunkCounter;
        private unsafe fixed byte _block[Blake3Constants.BlockLen];
        private byte _blockLen;
        private byte _blocksCompressed;
        private uint _flags;

        [SkipLocalsInit]
        public ChunkState(ReadOnlySpan<uint> key, ulong chunkCounter, uint flags)
        {
            Initialize(key, chunkCounter, flags);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Initialize(ReadOnlySpan<uint> key, ulong chunkCounter, uint flags)
        {
            ref uint src = ref MemoryMarshal.GetReference(key);
            ref uint dst = ref MemoryMarshal.GetReference(CvSpan);
            Unsafe.WriteUnaligned(ref Unsafe.As<uint, byte>(ref dst),
                Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.As<uint, byte>(ref src)));
            Unsafe.WriteUnaligned(ref Unsafe.As<uint, byte>(ref Unsafe.Add(ref dst, 4)),
                Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.As<uint, byte>(ref Unsafe.Add(ref src, 4))));
            ChunkCounter = chunkCounter;
            _blockLen = 0;
            _blocksCompressed = 0;
            _flags = flags;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Clear()
        {
            ref byte cv = ref Unsafe.As<uint, byte>(ref MemoryMarshal.GetReference(CvSpan));
            Unsafe.WriteUnaligned(ref cv, default(Vector128<byte>));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref cv, 16), default(Vector128<byte>));
            ZeroBlock(BlockSpan);
            ChunkCounter = 0;
            _blockLen = 0;
            _blocksCompressed = 0;
            _flags = 0;
        }

        public int Len => Blake3Constants.BlockLen * _blocksCompressed + _blockLen;

        private unsafe Span<uint> CvSpan
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get
            {
                fixed (uint* p = _cv) return new Span<uint>(p, 8);
            }
        }

        private unsafe Span<byte> BlockSpan
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get
            {
                fixed (byte* p = _block) return new Span<byte>(p, Blake3Constants.BlockLen);
            }
        }

        private uint StartFlag => _blocksCompressed == 0 ? Blake3Constants.ChunkStart : 0;

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Update(ReadOnlySpan<byte> input)
        {
            var remaining = input;

            // Whole blocks compress straight from the caller's span, skipping the copy into
            // _block. The strict inequality keeps the chunk's final block buffered, because
            // CreateOutput needs it to apply ChunkEnd with the real length. A chunk-aligned
            // 1 KiB Update otherwise memcpys the whole kilobyte 64 bytes at a time.
            if (_blockLen == 0)
            {
                if (CompressSse41.IsSupported && remaining.Length > Blake3Constants.BlockLen)
                {
                    int consumed = CompressSse41.HashChunkPrefix(remaining, CvSpan,
                        ChunkCounter, _flags, _blocksCompressed);
                    _blocksCompressed += (byte)(consumed / Blake3Constants.BlockLen);
                    remaining = remaining.Slice(consumed);
                }
                else
                {
                    while (remaining.Length > Blake3Constants.BlockLen)
                    {
                        ReadOnlySpan<uint> directWords =
                            MemoryMarshal.Cast<byte, uint>(remaining.Slice(0, Blake3Constants.BlockLen));

                        CompressCv(CvSpan, directWords, ChunkCounter,
                            Blake3Constants.BlockLen, _flags | StartFlag, CvSpan);

                        _blocksCompressed++;
                        remaining = remaining.Slice(Blake3Constants.BlockLen);
                    }
                }
            }

            while (remaining.Length > 0)
            {
                if (_blockLen == Blake3Constants.BlockLen)
                {
                    // On LE, reinterpret block bytes as uint words
                    ReadOnlySpan<uint> blockWords = MemoryMarshal.Cast<byte, uint>(BlockSpan);

                    CompressCv(CvSpan, blockWords, ChunkCounter,
                        Blake3Constants.BlockLen, _flags | StartFlag, CvSpan);

                    _blocksCompressed++;
                    _blockLen = 0;
                }

                int want = Blake3Constants.BlockLen - _blockLen;
                int take = Math.Min(want, remaining.Length);
                if (_blockLen == 0)
                {
                    // Short or full-block write into an empty block: inline stores rather than an
                    // out-of-line Memmove call.
                    CopyUpTo64(remaining.Slice(0, take), BlockSpan);
                }
                else
                {
                    remaining.Slice(0, take).CopyTo(BlockSpan.Slice(_blockLen));
                }
                _blockLen += (byte)take;
                remaining = remaining.Slice(take);
            }
        }

        /// <summary>
        /// The 32-byte root digest of an input that is this chunk alone, written straight into
        /// <paramref name="output"/> (little-endian only).
        /// </summary>
        /// <remarks>
        /// What <c>CreateOutput().RootOutputBytes(output)</c> computes, without materialising the
        /// <see cref="Output"/>: that copies the chaining value and the whole block into a new
        /// struct, returns it by value, and only then compresses. For a short incremental hash
        /// those copies are a visible part of the call.
        /// </remarks>
        [SkipLocalsInit]
        public void RootBytes32(Span<byte> output)
        {
            uint flags = _flags | StartFlag | Blake3Constants.ChunkEnd | Blake3Constants.Root;
            if (CompressSse41.IsSupported)
            {
                CompressSse41.CompressPartialBlockRoot32(CvSpan, BlockSpan.Slice(0, _blockLen),
                    ChunkCounter, flags, MemoryMarshal.Cast<byte, uint>(output));
                return;
            }

            if (_blockLen < Blake3Constants.BlockLen)
                BlockSpan.Slice(_blockLen).Clear();

            CompressCv(CvSpan, MemoryMarshal.Cast<byte, uint>(BlockSpan), ChunkCounter,
                _blockLen, flags, MemoryMarshal.Cast<byte, uint>(output));
        }

        [SkipLocalsInit]
        public void RootBytes64(Span<byte> output)
        {
            uint flags = _flags | StartFlag | Blake3Constants.ChunkEnd | Blake3Constants.Root;
            if (CompressSse41.IsSupported)
            {
                CompressSse41.CompressPartialBlockRoot64(CvSpan, BlockSpan.Slice(0, _blockLen),
                    ChunkCounter, flags, MemoryMarshal.Cast<byte, uint>(output));
                return;
            }

            if (_blockLen < Blake3Constants.BlockLen)
                BlockSpan.Slice(_blockLen).Clear();

            CompressInPlace(CvSpan, MemoryMarshal.Cast<byte, uint>(BlockSpan), ChunkCounter,
                _blockLen, flags, MemoryMarshal.Cast<byte, uint>(output));
        }

        /// <summary>
        /// Sets the state this chunk reaches after absorbing <paramref name="blocks"/> whole blocks
        /// (whose resulting chaining value is <paramref name="cv"/>) and then the bytes of
        /// <paramref name="lastBlock"/> (1..64), which stay buffered as usual.
        /// </summary>
        public void SetPrefix(ReadOnlySpan<uint> cv, int blocks, ReadOnlySpan<byte> lastBlock)
        {
            cv.Slice(0, 8).CopyTo(CvSpan);
            _blocksCompressed = (byte)blocks;
            lastBlock.CopyTo(BlockSpan);
            _blockLen = (byte)lastBlock.Length;
        }

        [SkipLocalsInit]
        public Output CreateOutput()
        {
            if (_blockLen < Blake3Constants.BlockLen)
                BlockSpan.Slice(_blockLen).Clear();

            // On LE (always true on x86), reinterpret block bytes directly as uint words
            ReadOnlySpan<uint> blockWords = MemoryMarshal.Cast<byte, uint>(BlockSpan);

            uint outputFlags = _flags | StartFlag | Blake3Constants.ChunkEnd;

            var output = new Output();
            output.Init(CvSpan, blockWords, ChunkCounter, (uint)_blockLen, outputFlags);
            return output;
        }
    }

    internal struct Output
    {
        private unsafe fixed uint _inputCv[8];
        private unsafe fixed uint _block[16];
        private ulong _counter;
        private uint _blockLen;
        private uint _flags;

        public unsafe void Init(ReadOnlySpan<uint> inputCv, ReadOnlySpan<uint> block,
            ulong counter, uint blockLen, uint flags)
        {
            fixed (uint* p = _inputCv) inputCv.Slice(0, 8).CopyTo(new Span<uint>(p, 8));
            fixed (uint* p = _block) block.Slice(0, 16).CopyTo(new Span<uint>(p, 16));
            _counter = counter;
            _blockLen = blockLen;
            _flags = flags;
        }

        private unsafe ReadOnlySpan<uint> InputCvSpan
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get
            {
                fixed (uint* p = _inputCv) return new ReadOnlySpan<uint>(p, 8);
            }
        }

        private unsafe ReadOnlySpan<uint> BlockSpan
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get
            {
                fixed (uint* p = _block) return new ReadOnlySpan<uint>(p, 16);
            }
        }

        [SkipLocalsInit]
        public void ChainingValue(Span<uint> cv)
        {
            CompressCv(InputCvSpan, BlockSpan, _counter, _blockLen, _flags, cv);
        }

        [SkipLocalsInit]
        public void RootOutputBytes(Span<byte> output)
        {
            // The default 32-byte digest is exactly the root chaining value: compress it
            // straight into the destination, as the one-shot path does, instead of producing
            // a 64-byte block through the general XOF routine and copying half of it.
            if (output.Length == 32 && BitConverter.IsLittleEndian)
            {
                CompressCv(InputCvSpan, BlockSpan, _counter, _blockLen, _flags | Blake3Constants.Root,
                    MemoryMarshal.Cast<byte, uint>(output));
                return;
            }

            RootOutputBytesAt(0, output);
        }

        [SkipLocalsInit]
        public void RootOutputBytesAt(ulong seekOffset, Span<byte> output)
        {
#if NET8_0_OR_GREATER
            if (HashManyAvx512.IsSupported)
            {
                RootOutputBytesAtAvx512(seekOffset, output);
                return;
            }
#endif
#if NET10_0_OR_GREATER
            if (OutputManySve2.IsSupported)
            {
                RootOutputBytesAtSve2(seekOffset, output);
                return;
            }
#endif
            if (OutputManyNeon.IsSupported)
            {
                RootOutputBytesAtNeon(seekOffset, output);
                return;
            }

            int outputLen = output.Length;
            int pos = 0;
            ulong blockCounter = seekOffset / 64;
            int byteOffset = (int)(seekOffset % 64);

            Span<uint> state = stackalloc uint[16];

            // Align a seek into the middle of a block before emitting complete SIMD batches.
            if (byteOffset != 0 && outputLen > 0)
            {
                if (HashTwoAvx2.IsSupported && outputLen > 64 - byteOffset && outputLen <= 128 - byteOffset)
                {
                    EmitTwoBatch(blockCounter, output, byteOffset);
                    return;
                }

                if (HashFourAvx2.IsSupported && outputLen > 128 - byteOffset && outputLen <= 256 - byteOffset)
                {
                    EmitFourBatch(blockCounter, output, byteOffset);
                    return;
                }

                // At three blocks or more the suffix already needs an eight-lane batch.
                // Include the first block in it when the whole window fits.
                if (OutputManyAvx2.IsSupported && outputLen >= 3 * Blake3Constants.BlockLen
                    && outputLen <= 512 - byteOffset)
                {
                    EmitPartialBatch(blockCounter, output, byteOffset);
                    return;
                }

                CompressInPlace(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags | Blake3Constants.Root, state);
                int take = Math.Min(64 - byteOffset, outputLen);
                MemoryMarshal.AsBytes(state).Slice(byteOffset, take).CopyTo(output);
                pos = take;
                blockCounter++;
            }

            if (OutputManyAvx2.IsSupported && outputLen - pos >= 512)
            {
                int batchBytes = (outputLen - pos) & ~511;
                OutputManyAvx2.HashOutput(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags, output.Slice(pos, batchBytes));
                pos += batchBytes;
                blockCounter += (ulong)(batchBytes / 64);
            }

            int tailRem = outputLen - pos;
            if (OutputManyAvx2.IsSupported && tailRem > Blake3Constants.BlockLen)
            {
                if (tailRem > 256)
                {
                    EmitPartialBatch(blockCounter, output.Slice(pos, tailRem));
                    return;
                }
                if (tailRem == 256)
                {
                    HashFourAvx2.OutputFour(InputCvSpan, BlockSpan, blockCounter, _blockLen, _flags, output.Slice(pos, 256));
                    return;
                }
                if (tailRem > 128)
                {
                    EmitFourBatch(blockCounter, output.Slice(pos, tailRem));
                    return;
                }
                if (tailRem == 128)
                {
                    HashTwoAvx2.OutputTwo(InputCvSpan, BlockSpan, blockCounter, _blockLen, _flags, output.Slice(pos, 128));
                    return;
                }
                EmitTwoBatch(blockCounter, output.Slice(pos, tailRem));
                return;
            }

            while (pos < outputLen)
            {
                CompressInPlace(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags | Blake3Constants.Root, state);

                Span<byte> stateBytes = MemoryMarshal.AsBytes(state);

                int needed = outputLen - pos;
                int toCopy = Math.Min(64, needed);

                stateBytes.Slice(0, toCopy).CopyTo(output.Slice(pos));
                pos += toCopy;
                blockCounter++;
            }
        }

#if NET8_0_OR_GREATER
        /// <summary>
        /// <see cref="RootOutputBytesAt"/> with sixteen blocks per AVX-512 call; the AVX2 kernel
        /// and the scalar loop take whatever is left under 1 KiB.
        /// </summary>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private void RootOutputBytesAtAvx512(ulong seekOffset, Span<byte> output)
        {
            int outputLen = output.Length;
            int pos = 0;
            ulong blockCounter = seekOffset / 64;
            int byteOffset = (int)(seekOffset % 64);

            Span<uint> state = stackalloc uint[16];

            if (byteOffset != 0 && outputLen > 0)
            {
                if (outputLen > 64 - byteOffset && outputLen <= 128 - byteOffset)
                {
                    EmitTwoBatch(blockCounter, output, byteOffset);
                    return;
                }

                if (outputLen > 128 - byteOffset && outputLen <= 256 - byteOffset)
                {
                    EmitFourBatch(blockCounter, output, byteOffset);
                    return;
                }

                // AVX-512VL makes the eight-lane kernel worthwhile even for a two-block read.
                if (outputLen >= 2 * Blake3Constants.BlockLen && outputLen <= 512 - byteOffset)
                {
                    EmitPartialBatch(blockCounter, output, byteOffset);
                    return;
                }

                CompressInPlace(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags | Blake3Constants.Root, state);
                int take = Math.Min(64 - byteOffset, outputLen);
                MemoryMarshal.AsBytes(state).Slice(byteOffset, take).CopyTo(output);
                pos = take;
                blockCounter++;
            }

            if (outputLen - pos >= 1024)
            {
                int batchBytes = (outputLen - pos) & ~1023;
                HashManyAvx512.HashOutput16(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags, output.Slice(pos, batchBytes));
                pos += batchBytes;
                blockCounter += (ulong)(batchBytes / 64);
            }

            if (outputLen - pos >= 512)
            {
                OutputManyAvx2.HashOutput(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags, output.Slice(pos, 512));
                pos += 512;
                blockCounter += 8;
            }

            int tailRem = outputLen - pos;
            if (tailRem > Blake3Constants.BlockLen)
            {
                if (tailRem > 256)
                {
                    EmitPartialBatch(blockCounter, output.Slice(pos, tailRem));
                    return;
                }
                if (tailRem == 256)
                {
                    HashFourAvx2.OutputFour(InputCvSpan, BlockSpan, blockCounter, _blockLen, _flags, output.Slice(pos, 256));
                    return;
                }
                if (tailRem > 128)
                {
                    EmitFourBatch(blockCounter, output.Slice(pos, tailRem));
                    return;
                }
                if (tailRem == 128)
                {
                    HashTwoAvx2.OutputTwo(InputCvSpan, BlockSpan, blockCounter, _blockLen, _flags, output.Slice(pos, 128));
                    return;
                }
                EmitTwoBatch(blockCounter, output.Slice(pos, tailRem));
                return;
            }

            while (pos < outputLen)
            {
                CompressInPlace(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags | Blake3Constants.Root, state);
                int toCopy = Math.Min(64, outputLen - pos);
                MemoryMarshal.AsBytes(state).Slice(0, toCopy).CopyTo(output.Slice(pos));
                pos += toCopy;
                blockCounter++;
            }
        }
#endif

#if NET10_0_OR_GREATER
        /// <summary>
        /// <see cref="RootOutputBytesAt"/> for SVE2, eight blocks per kernel call. Forwarded to from
        /// the top of that method, the placement that leaves its code on other CPUs unchanged.
        /// </summary>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private void RootOutputBytesAtSve2(ulong seekOffset, Span<byte> output)
        {
            if (ArmTuning.CortexA510)
            {
                RootOutputBytesAtSve2Four(seekOffset, output);
                return;
            }
            int outputLen = output.Length;
            int pos = 0;
            ulong blockCounter = seekOffset / 64;
            int byteOffset = (int)(seekOffset % 64);

            Span<uint> state = stackalloc uint[16];

            if (byteOffset != 0 && outputLen > 0)
            {
                CompressInPlace(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags | Blake3Constants.Root, state);
                int take = Math.Min(64 - byteOffset, outputLen);
                MemoryMarshal.AsBytes(state).Slice(byteOffset, take).CopyTo(output);
                pos = take;
                blockCounter++;
            }

            if (outputLen - pos >= 512)
            {
                int batchBytes = (outputLen - pos) & ~511;
                OutputManySve2.HashOutput8(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags, output.Slice(pos, batchBytes));
                pos += batchBytes;
                blockCounter += (ulong)(batchBytes / 64);
            }

            // Three to seven blocks left: one batch into scratch. Unlike AVX2, two blocks are
            // cheaper as two scalar compressions here: the batch cost 112 ns against about 90
            // for a second scalar block on Graviton4 (2026-09-23).
            if (outputLen - pos >= 3 * Blake3Constants.BlockLen)
            {
                Span<byte> batch = stackalloc byte[512];
                OutputManySve2.HashOutput8(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags, batch);
                int take = outputLen - pos;
                batch.Slice(0, take).CopyTo(output.Slice(pos));
                pos += take;
            }

            while (pos < outputLen)
            {
                CompressInPlace(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags | Blake3Constants.Root, state);
                int toCopy = Math.Min(64, outputLen - pos);
                MemoryMarshal.AsBytes(state).Slice(0, toCopy).CopyTo(output.Slice(pos));
                pos += toCopy;
                blockCounter++;
            }
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private void RootOutputBytesAtSve2Four(ulong seekOffset, Span<byte> output)
        {
            int outputLen = output.Length;
            int pos = 0;
            ulong blockCounter = seekOffset / 64;
            int byteOffset = (int)(seekOffset % 64);

            Span<uint> state = stackalloc uint[16];

            if (byteOffset != 0 && outputLen > 0)
            {
                CompressInPlace(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags | Blake3Constants.Root, state);
                int take = Math.Min(64 - byteOffset, outputLen);
                MemoryMarshal.AsBytes(state).Slice(byteOffset, take).CopyTo(output);
                pos = take;
                blockCounter++;
            }

            if (outputLen - pos >= 256)
            {
                int batchBytes = (outputLen - pos) & ~255;
                OutputManySve2.HashOutput4(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags, output.Slice(pos, batchBytes));
                pos += batchBytes;
                blockCounter += (ulong)(batchBytes / 64);
            }

            // A 192-255 byte remainder uses one four-block batch and copies only valid bytes.
            // Smaller remainders stay scalar to avoid the measured 128-byte regression.
            if (outputLen - pos >= 3 * Blake3Constants.BlockLen)
            {
                Span<byte> batch = stackalloc byte[256];
                OutputManySve2.HashOutput4(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags, batch);
                int take = outputLen - pos;
                batch.Slice(0, take).CopyTo(output.Slice(pos));
                pos += take;
            }

            while (pos < outputLen)
            {
                CompressInPlace(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags | Blake3Constants.Root, state);
                int toCopy = Math.Min(64, outputLen - pos);
                MemoryMarshal.AsBytes(state).Slice(0, toCopy).CopyTo(output.Slice(pos));
                pos += toCopy;
                blockCounter++;
            }
        }
#endif

        /// <summary>
        /// <see cref="RootOutputBytesAt"/> for NEON without SVE2, four blocks per kernel call.
        /// Forwarded to from the top of that method, like the SVE2 form.
        /// </summary>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private void RootOutputBytesAtNeon(ulong seekOffset, Span<byte> output)
        {
            int outputLen = output.Length;
            int pos = 0;
            ulong blockCounter = seekOffset / 64;
            int byteOffset = (int)(seekOffset % 64);

            Span<uint> state = stackalloc uint[16];

            if (byteOffset != 0 && outputLen > 0)
            {
                CompressInPlace(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags | Blake3Constants.Root, state);
                int take = Math.Min(64 - byteOffset, outputLen);
                MemoryMarshal.AsBytes(state).Slice(byteOffset, take).CopyTo(output);
                pos = take;
                blockCounter++;
            }

            if (outputLen - pos >= 256)
            {
                int batchBytes = (outputLen - pos) & ~255;
                OutputManyNeon.HashOutput4(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags, output.Slice(pos, batchBytes));
                pos += batchBytes;
                blockCounter += (ulong)(batchBytes / 64);
            }

            // Three blocks still needed: one batch into scratch. Two stay scalar, where a
            // four-lane batch costs about as much as or more than two single blocks.
            if (outputLen - pos > 2 * Blake3Constants.BlockLen)
            {
                Span<byte> batch = stackalloc byte[256];
                OutputManyNeon.HashOutput4(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags, batch);
                int take = outputLen - pos;
                batch.Slice(0, take).CopyTo(output.Slice(pos));
                pos += take;
            }

            while (pos < outputLen)
            {
                CompressInPlace(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                    _flags | Blake3Constants.Root, state);
                int toCopy = Math.Min(64, outputLen - pos);
                MemoryMarshal.AsBytes(state).Slice(0, toCopy).CopyTo(output.Slice(pos));
                pos += toCopy;
                blockCounter++;
            }
        }

        /// <summary>
        /// Emits one eight-lane batch and copies the requested window of its output.
        /// </summary>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private void EmitPartialBatch(ulong blockCounter, Span<byte> destination, int byteOffset = 0)
        {
            Span<byte> batch = stackalloc byte[512];
            OutputManyAvx2.HashOutput(InputCvSpan, BlockSpan, blockCounter, _blockLen,
                _flags, batch);
            batch.Slice(byteOffset, destination.Length).CopyTo(destination);
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private void EmitTwoBatch(ulong blockCounter, Span<byte> destination, int byteOffset = 0)
        {
            Span<byte> batch = stackalloc byte[128];
            HashTwoAvx2.OutputTwo(InputCvSpan, BlockSpan, blockCounter, _blockLen, _flags, batch);
            batch.Slice(byteOffset, destination.Length).CopyTo(destination);
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private void EmitFourBatch(ulong blockCounter, Span<byte> destination, int byteOffset = 0)
        {
            Span<byte> batch = stackalloc byte[256];
            HashFourAvx2.OutputFour(InputCvSpan, BlockSpan, blockCounter, _blockLen, _flags, batch);
            batch.Slice(byteOffset, destination.Length).CopyTo(destination);
        }
    }

    /// <summary>
    /// Fan-out for <see cref="HasherState.UpdateWithJoin"/>: items below
    /// <c>subtrees</c> are whole 64-chunk subtrees reduced to one CV, the rest are
    /// eight-chunk batches whose CVs are merged by the caller.
    /// </summary>
    private sealed unsafe class JoinJob : Blake3Tree.FlatJob
    {
        private readonly byte* _input;
        private readonly uint* _key;
        private readonly uint* _cvPtr;
        private readonly ulong _startCounter;
        private readonly uint _flags;
        private readonly int _subtrees;
        private readonly int _subtreeChunks;

        public JoinJob(int items, byte* input, uint* key, uint* cvPtr,
            ulong startCounter, uint flags, int subtrees, int subtreeChunks)
            : base(items)
        {
            _input = input;
            _key = key;
            _cvPtr = cvPtr;
            _startCounter = startCounter;
            _flags = flags;
            _subtrees = subtrees;
            _subtreeChunks = subtreeChunks;
        }

#if NET8_0_OR_GREATER
        /// <summary>A worker's subtree in 16-chunk AVX-512 batches (see <see cref="HashManyAvx512"/>).</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe void HashSubtreeChunksAvx512(byte* subtreeBase, int subtreeChunks,
            ReadOnlySpan<uint> key, ulong counter, uint flags, Span<uint> cvs)
        {
            const int chunkLen = Blake3Constants.ChunkLen;
            for (int b = 0; b < subtreeChunks / 16; b++)
            {
                // Pass remaining subtree bytes so HashMany16 prefetches across 16-chunk groups.
                HashManyAvx512.HashMany16(
                    new ReadOnlySpan<byte>(subtreeBase + b * 16 * chunkLen, (subtreeChunks - b * 16) * chunkLen),
                    key, counter + (ulong)(b * 16), flags, cvs.Slice(b * 128, 128));
            }
        }
#endif

        protected override void Process(int item)
        {
            const int chunkLen = Blake3Constants.ChunkLen;
            int subtreeChunks = _subtreeChunks;
            long subtreeLen = (long)subtreeChunks * chunkLen;

            var key = new ReadOnlySpan<uint>(_key, 8);

            if (item < _subtrees)
            {
                byte* subtreeBase = _input + (long)item * subtreeLen;
                ulong counter = _startCounter + (ulong)(item * subtreeChunks);
                // Fixed 64-chunk capacity so the unit stays a variable without a variable
                // stackalloc; only the first subtreeChunks * 8 words are used.
                Span<uint> cvsBuffer = stackalloc uint[64 * 8];
                Span<uint> cvs = cvsBuffer.Slice(0, subtreeChunks * 8);

#if NET8_0_OR_GREATER
                if (HashManyAvx512.IsSupported && subtreeChunks >= 16)
                {
                    HashSubtreeChunksAvx512(subtreeBase, subtreeChunks, key, counter, _flags, cvs);
                }
                else
#endif
                for (int b = 0; b < subtreeChunks / 8; b++)
                {
                    HashManyAvx2.HashManySerial(
                        new ReadOnlySpan<byte>(subtreeBase + b * 8 * chunkLen, (subtreeChunks - b * 8) * chunkLen),
                        key, counter + (ulong)(b * 8), _flags,
                        cvs.Slice(b * 64, 64));
                }

                ReduceCvs(cvs, subtreeChunks, key, _flags);
                cvs.Slice(0, 8).CopyTo(new Span<uint>(_cvPtr + item * 8, 8));
            }
            else
            {
                int batch = item - _subtrees;
                long offset = (long)_subtrees * subtreeLen + (long)batch * 8 * chunkLen;
                HashManyAvx2.HashManySerial(
                    new ReadOnlySpan<byte>(_input + offset, 8 * chunkLen),
                    key, _startCounter + (ulong)(_subtrees * subtreeChunks + batch * 8),
                    _flags, new Span<uint>(_cvPtr + _subtrees * 8 + batch * 64, 64));
            }
        }
    }

    private sealed unsafe class JoinJobArm : Blake3Tree.FlatJob
    {
        private readonly byte* _input;
        private readonly uint* _key;
        private readonly uint[] _cvBuffer;
        private readonly ulong _startCounter;
        private readonly uint _flags;
        private readonly int _subtrees;
        private readonly int _subtreeChunks;

        public JoinJobArm(int items, byte* input, uint* key, uint[] cvBuffer,
            ulong startCounter, uint flags, int subtrees, int subtreeChunks)
            : base(items)
        {
            _input = input;
            _key = key;
            _cvBuffer = cvBuffer;
            _startCounter = startCounter;
            _flags = flags;
            _subtrees = subtrees;
            _subtreeChunks = subtreeChunks;
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        private static void HashEight(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
            ulong counter, uint flags, Span<uint> cvs)
        {
#if NET10_0_OR_GREATER
            if (HashManySve2.IsSupported)
            {
                HashManySve2.HashMany8(input, key, counter, flags, cvs);
                return;
            }
#endif
            HashManyNeon.HashMany(input.Slice(0, 4096), 4, key, counter, flags, cvs.Slice(0, 32));
            HashManyNeon.HashMany(input.Slice(4096, 4096), 4, key, counter + 4, flags, cvs.Slice(32, 32));
        }

        protected override void Process(int item)
        {
            const int chunkLen = Blake3Constants.ChunkLen;
            int subtreeChunks = _subtreeChunks;
            long subtreeLen = (long)subtreeChunks * chunkLen;
            var key = new ReadOnlySpan<uint>(_key, 8);
            if (item < _subtrees)
            {
                byte* subtreeBase = _input + (long)item * subtreeLen;
                ulong counter = _startCounter + (ulong)(item * subtreeChunks);
                Span<uint> buffer = stackalloc uint[64 * 8];
                Span<uint> cvs = buffer.Slice(0, subtreeChunks * 8);
                for (int b = 0; b < subtreeChunks / 8; b++)
                    HashEight(new ReadOnlySpan<byte>(subtreeBase + b * 8 * chunkLen, 8 * chunkLen),
                        key, counter + (ulong)(b * 8), _flags, cvs.Slice(b * 64, 64));
                ReduceCvs(cvs, subtreeChunks, key, _flags);
                cvs.Slice(0, 8).CopyTo(_cvBuffer.AsSpan(item * 8, 8));
            }
            else
            {
                int batch = item - _subtrees;
                long offset = (long)_subtrees * subtreeLen + (long)batch * 8 * chunkLen;
                HashEight(new ReadOnlySpan<byte>(_input + offset, 8 * chunkLen), key,
                    _startCounter + (ulong)(_subtrees * subtreeChunks + batch * 8), _flags,
                    _cvBuffer.AsSpan(_subtrees * 8 + batch * 64, 64));
            }
        }
    }

    internal partial struct HasherState
    {
        private unsafe fixed uint _key[8];
        private unsafe fixed uint _cvStack[Blake3Constants.MaxDepth * 8];
        private byte _cvStackLen;
        private ChunkState _chunkState;
        private uint _flags; // not readonly: set by Initialize

        // Index of the first chunk this state hashes. Zero for a whole input. For one piece of a
        // larger input it is the piece's first chunk, which every chunk counter is offset by,
        // while the merge bookkeeping in AddChunkCv counts chunks from the piece start: the
        // merge rule pairs subtrees by the parity of the relative count, and using the absolute
        // count would try to merge past the top of the stack at the end of an aligned piece.
        private ulong _chunkBase; // not readonly: set by Initialize

        // Set when a complete chunk's CV from a SIMD batch has not yet been merged into the
        // stack, because it may turn out to be the final chunk.
        //
        // Finalize needs the last chunk's chaining value as the right child of the root parent.
        // It used to obtain that by re-running the whole chunk through _chunkState -- 16 further
        // compressions to recompute a value the SIMD kernel had already produced and discarded.
        // Deferring instead: if more input arrives the CV is merged normally, and if not,
        // Finalize consumes it directly.
        //
        // The CV lives in the first unused CV-stack slot rather than its own buffer, and its
        // chunk count is always _chunkState.ChunkCounter. Both details keep HasherState the same
        // size as before: this struct is created per hash, so growing it cost measurably more on
        // small inputs than the deferral saved.
        private bool _hasPendingCv;

        // log2 of the deferred CV's size in chunks: 0 for a chunk, more for the right half of an
        // aligned subtree that consumed the whole of an Update (see FinishAlignedSubtree).
        private byte _pendingShift;

        public HasherState(ReadOnlySpan<uint> key, uint flags)
            : this(key, flags, 0)
        {
        }

        /// <summary>
        /// A state whose first chunk is chunk <paramref name="startChunk"/> of a larger input.
        /// </summary>
        /// <remarks>
        /// <see cref="Finalize"/> then describes the top node of the subtree covering the bytes
        /// fed in, which is canonical when those bytes form a power-of-two number of chunks
        /// starting at a multiple of that count, or the short tail of the input.
        /// </remarks>
        public HasherState(ReadOnlySpan<uint> key, uint flags, ulong startChunk)
        {
            Unsafe.SkipInit(out this);
            Initialize(key, flags, startChunk);
        }

        /// <summary>
        /// Sets up a state in place. Every field is written except the CV stack, which needs no
        /// clearing: slots are always written by PushCv before PopCv/Finalize read them (Reset()
        /// already relies on this).
        /// </summary>
        /// <remarks>
        /// The state is about 1.9 KB, almost all of it CV stack. Constructing it as a temporary
        /// and assigning it to <see cref="Hasher"/>'s field zeroed and then copied all of that
        /// on every <c>Hasher.New()</c>; on Graviton4 a 64-byte New/Update/Finalize spent over a
        /// third of its time in those memsets and memcpys (2026-09-23).
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Initialize(ReadOnlySpan<uint> key, uint flags, ulong startChunk)
        {
            _cvStackLen = 0;
            _flags = flags;
            _hasPendingCv = false;
            _pendingShift = 0;
            _chunkBase = startChunk;
            ref uint src = ref MemoryMarshal.GetReference(key);
            ref uint dst = ref MemoryMarshal.GetReference(KeySpan);
            Unsafe.WriteUnaligned(ref Unsafe.As<uint, byte>(ref dst),
                Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.As<uint, byte>(ref src)));
            Unsafe.WriteUnaligned(ref Unsafe.As<uint, byte>(ref Unsafe.Add(ref dst, 4)),
                Unsafe.ReadUnaligned<Vector128<byte>>(ref Unsafe.As<uint, byte>(ref Unsafe.Add(ref src, 4))));
            _chunkState.Initialize(key, startChunk, flags);
        }

        /// <summary>
        /// Absorbs <paramref name="input"/> if it fits in the current chunk, and returns false
        /// otherwise without consuming anything.
        /// </summary>
        /// <remarks>
        /// This is what <see cref="Update"/> does for such an input -- hand it to the chunk state
        /// -- without that method's frame: a 2 KiB stackalloc and its whole dispatch ladder, for
        /// what is usually a small buffered write. A pending CV must be flushed first, so that
        /// case goes the long way.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool TryUpdateWithinChunk(ReadOnlySpan<byte> input)
        {
            if (_hasPendingCv || input.Length > Blake3Constants.ChunkLen - _chunkState.Len) return false;
            if (input.Length != 0) _chunkState.Update(input);
            return true;
        }

        // The slot one past the top of the stack: unused until the next PushCv, which cannot
        // happen while a CV is deferred.
        private Span<uint> PendingCvSpan
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => CvStackSpan.Slice(_cvStackLen * 8, 8);
        }

        /// <summary>
        /// Merges a deferred chunk CV into the stack. Called before any new input is consumed:
        /// once more data exists, the deferred chunk is definitely not the last one.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void FlushPendingCv()
        {
            if (!_hasPendingCv) return;

            _hasPendingCv = false;
            AddChunkCv(PendingCvSpan, (_chunkState.ChunkCounter - _chunkBase) >> _pendingShift);
        }

        /// <summary>
        /// Defers the CV of the final complete chunk of a SIMD batch instead of re-hashing it.
        /// </summary>
        /// <remarks>
        /// Only called after at least one sibling CV from the same batch has been merged, so
        /// the CV stack is never empty here. That matters: a deferred CV can only serve as the
        /// right child of a root *parent* node. Were the stack empty, the root would have to be
        /// the chunk itself, which needs its pre-final-block state and not just its CV.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void DeferChunkCv(ReadOnlySpan<uint> cv)
        {
            cv.Slice(0, 8).CopyTo(PendingCvSpan);
            _hasPendingCv = true;
            _pendingShift = 0;
        }

        /// <summary>
        /// As <see cref="DeferChunkCv"/>, for the CV of a whole aligned subtree of
        /// 2^<paramref name="shift"/> chunks that ends exactly where the input does.
        /// </summary>
        private void DeferSubtreeCv(ReadOnlySpan<uint> cv, int shift)
        {
            cv.Slice(0, 8).CopyTo(PendingCvSpan);
            _hasPendingCv = true;
            _pendingShift = (byte)shift;
        }

        private unsafe Span<uint> KeySpan
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get
            {
                fixed (uint* p = _key) return new Span<uint>(p, 8);
            }
        }

        private unsafe Span<uint> CvStackSpan
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get
            {
                fixed (uint* p = _cvStack) return new Span<uint>(p, Blake3Constants.MaxDepth * 8);
            }
        }

        private void PushCv(ReadOnlySpan<uint> cv)
        {
            cv.Slice(0, 8).CopyTo(CvStackSpan.Slice(_cvStackLen * 8, 8));
            _cvStackLen++;
        }

        private void PopCv(Span<uint> cv)
        {
            _cvStackLen--;
            CvStackSpan.Slice(_cvStackLen * 8, 8).CopyTo(cv);
        }

        /// <summary>
        /// Pushes a new subtree CV onto the CV stack, merging completed sibling pairs.
        /// <paramref name="totalChunks"/> is the total number of *units* processed so far,
        /// where a unit is the subtree size that <paramref name="newCv"/> represents
        /// (1 chunk for ordinary adds; for a 64-chunk subtree CV pass totalChunks >> 6).
        /// </summary>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void AddChunkCv(ReadOnlySpan<uint> newCv, ulong totalChunks)
        {
            Span<uint> parentBlock = stackalloc uint[16];
            Span<uint> rightCv = stackalloc uint[8];
            Span<uint> leftCv = stackalloc uint[8];

            newCv.Slice(0, 8).CopyTo(rightCv);

            ulong tc = totalChunks;
            while ((tc & 1) == 0)
            {
                PopCv(leftCv);
                leftCv.CopyTo(parentBlock.Slice(0, 8));
                rightCv.Slice(0, 8).CopyTo(parentBlock.Slice(8, 8));

                CompressCv(KeySpan, parentBlock, 0, Blake3Constants.BlockLen,
                    _flags | Blake3Constants.Parent, rightCv);

                tc >>= 1;
            }

            PushCv(rightCv);
        }

        /// <summary>
        /// Reduces an aligned subtree's chunk CVs and records it. Normally that is one merged CV.
        /// When the subtree consumed the whole input, the root may still turn out to be its own
        /// parent node, so its two halves are kept apart: the left one is pushed and the right
        /// one deferred, to be merged if more input arrives or used as the root's right child.
        /// </summary>
        /// <remarks>
        /// Before this, a subtree always had to leave at least one byte behind, so an Update of
        /// exactly 16 or 32 KiB hashed half of it through the per-chunk path with scalar parent
        /// merges, and could not use the 16-way kernel: 16 KiB cost 3.0 us against 2.1 us for the
        /// one-shot on Zen 4 (2026-09-23). The Rust crate avoids it the same way, by keeping the
        /// last subtree's children unmerged.
        /// </remarks>
        private int FinishAlignedSubtree(int remainingLength, Span<uint> batchCvs, ulong startCounter,
            int treeChunks)
        {
            if (remainingLength == treeChunks * Blake3Constants.ChunkLen)
            {
                ReduceCvsToTwo(batchCvs, treeChunks, KeySpan, _flags);
                int half = treeChunks >> 1;
                AddChunkCv(batchCvs.Slice(0, 8), (startCounter - _chunkBase) / (ulong)half + 1);
                DeferSubtreeCv(batchCvs.Slice(8, 8), BitOperations.Log2((uint)half));
            }
            else
            {
                ReduceCvs(batchCvs, treeChunks, KeySpan, _flags);
                AddChunkCv(batchCvs.Slice(0, 8), (startCounter - _chunkBase) / (ulong)treeChunks + 1);
            }

            _chunkState.Initialize(KeySpan, startCounter + (ulong)treeChunks, _flags);
            return treeChunks * Blake3Constants.ChunkLen;
        }

        /// <summary>
        /// Hashes the largest aligned power-of-two subtree of 8..64 chunks at the start of
        /// <paramref name="remaining"/>, records it (see <see cref="FinishAlignedSubtree"/>),
        /// and returns the bytes consumed. The chunk counter must be a multiple of 8 and
        /// <paramref name="remaining"/> at least 8 chunks. Merging chunk CVs one at a time
        /// costs seven scalar parent compressions per eight chunks; this batches them 8-way.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private int HashAlignedSubtree(ReadOnlySpan<byte> remaining, Span<uint> batchCvs)
        {
            const int subtreeChunks = 64;
            ulong startCounter = _chunkState.ChunkCounter;
            int treeChunks = 8;
            while (treeChunks < subtreeChunks
                   && (startCounter & (ulong)(2 * treeChunks - 1)) == 0
                   && remaining.Length >= 2 * treeChunks * Blake3Constants.ChunkLen)
            {
                treeChunks *= 2;
            }

#if NET8_0_OR_GREATER
            if (HashManyAvx512.IsSupported && treeChunks >= 16)
            {
                return HashAlignedSubtreeAvx512(remaining, batchCvs, startCounter, treeChunks);
            }
#endif

            // Single-threaded here, so the interleaved schedule that won in the serial
            // one-shot tree applies; pass remaining tail so HashManySerial prefetches across batches.
            for (int b = 0; b < treeChunks / 8; b++)
            {
                HashManyAvx2.HashManySerial(
                    remaining.Slice(b * 8 * Blake3Constants.ChunkLen),
                    KeySpan, startCounter + (ulong)(b * 8), _flags,
                    batchCvs.Slice(b * 64, 64));
            }

            return FinishAlignedSubtree(remaining.Length, batchCvs, startCounter, treeChunks);
        }

#if NET8_0_OR_GREATER
        /// <summary>
        /// <see cref="HashAlignedSubtree"/> with sixteen chunks per kernel call (see
        /// <see cref="HashManyAvx512"/>), taking over once that method has sized the subtree --
        /// the placement that kept the NEON and SVE2 split from changing other CPUs' code.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private int HashAlignedSubtreeAvx512(ReadOnlySpan<byte> remaining, Span<uint> batchCvs,
            ulong startCounter, int treeChunks)
        {
            for (int b = 0; b < treeChunks / 16; b++)
            {
                HashManyAvx512.HashMany16(
                    remaining.Slice(b * 16 * Blake3Constants.ChunkLen),
                    KeySpan, startCounter + (ulong)(b * 16), _flags,
                    batchCvs.Slice(b * 128, 128));
            }

            return FinishAlignedSubtree(remaining.Length, batchCvs, startCounter, treeChunks);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private int HashRagged16Exact(ReadOnlySpan<byte> remaining, Span<uint> batchCvs)
        {
            ulong startCounter = _chunkState.ChunkCounter;
            int chunks = remaining.Length / Blake3Constants.ChunkLen; // 12..15
            HashManyAvx512.HashMany16Ragged(remaining, KeySpan, startCounter, _flags, batchCvs);

            // Reduce the left aligned 8-chunk subtree via SIMD and push it; then handle remaining 4..7 chunks.
            ReduceCvs(batchCvs.Slice(0, 64), 8, KeySpan, _flags);
            AddChunkCv(batchCvs.Slice(0, 8), ((startCounter - _chunkBase) >> 3) + 1);

            int rem = chunks - 8; // 4..7
            if (rem == 4)
            {
                // Exact 12 KiB: chunks 8..11 are a 4-chunk subtree at an 8-aligned + 8 = 4-aligned counter.
                HashTwoAvx2.HashParents2(batchCvs.Slice(8 * 8, 32), KeySpan, _flags | Blake3Constants.Parent, batchCvs.Slice(8 * 8, 16));
                AddChunkCv(batchCvs.Slice(8 * 8, 8), ((startCounter - _chunkBase + 8) >> 1) + 1);
                DeferSubtreeCv(batchCvs.Slice(8 * 8 + 8, 8), 1);
            }
            else
            {
                // 13..15 KiB: merge chunks 8..11 via SIMD, then chunks 12..chunks-2 serially, defer last chunk.
                ReduceCvs(batchCvs.Slice(8 * 8, 32), 4, KeySpan, _flags);
                AddChunkCv(batchCvs.Slice(8 * 8, 8), ((startCounter - _chunkBase + 8) >> 2) + 1);
                for (int i = 12; i < chunks - 1; i++)
                {
                    AddChunkCv(batchCvs.Slice(i * 8, 8), startCounter - _chunkBase + (ulong)i + 1);
                }
                DeferChunkCv(batchCvs.Slice((chunks - 1) * 8, 8));
            }

            _chunkState.Initialize(KeySpan, startCounter + (ulong)chunks, _flags);
            return chunks * Blake3Constants.ChunkLen;
        }
#endif

        /// <summary>
        /// As <see cref="HashAlignedSubtree"/> but in units of four chunks, for the NEON tier.
        /// The chunk counter must be a multiple of 4 and <paramref name="remaining"/> at least
        /// four chunks; a subtree that ends exactly at the end of the input is finished by
        /// <see cref="FinishAlignedSubtree"/>, as on x86.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private int HashAlignedSubtreeNeon(ReadOnlySpan<byte> remaining, Span<uint> batchCvs)
        {
            const int subtreeChunks = 64;
            ulong startCounter = _chunkState.ChunkCounter;
            int treeChunks = 4;
            while (treeChunks < subtreeChunks
                   && (startCounter & (ulong)(2 * treeChunks - 1)) == 0
                   && remaining.Length >= 2 * treeChunks * Blake3Constants.ChunkLen)
            {
                treeChunks *= 2;
            }

#if NET10_0_OR_GREATER
            if (HashManySve2.IsSupported)
            {
                return HashAlignedSubtreeSve2(remaining, batchCvs, startCounter, treeChunks);
            }
#endif

            for (int b = 0; b < treeChunks / 4; b++)
            {
                HashManyNeon.HashMany(
                    remaining.Slice(b * 4 * Blake3Constants.ChunkLen, 4 * Blake3Constants.ChunkLen),
                    4, KeySpan, startCounter + (ulong)(b * 4), _flags,
                    batchCvs.Slice(b * 32, 32));
            }

            return FinishAlignedSubtree(remaining.Length, batchCvs, startCounter, treeChunks);
        }

#if NET10_0_OR_GREATER
        /// <summary>
        /// <see cref="HashAlignedSubtreeNeon"/> with eight chunks per kernel call (see
        /// <see cref="HashManySve2.HashMany8"/>), taking over once the NEON method has sized the
        /// subtree. Choosing it anywhere else changed compiled code on another CPU (2026-09-23): an
        /// if/else around the NEON loop, or forwarding from the top of the NEON method, changed its
        /// loop layout on Cortex-A73, and a ternary at the call site in Update added a stack slot
        /// and a zero-init to x86's Update.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private int HashAlignedSubtreeSve2(ReadOnlySpan<byte> remaining, Span<uint> batchCvs,
            ulong startCounter, int treeChunks)
        {
            if (treeChunks >= 8)
            {
                // treeChunks is a power of two, so from 8 up it is whole 8-chunk batches.
                for (int b = 0; b < treeChunks / 8; b++)
                {
                    HashManySve2.HashMany8(
                        remaining.Slice(b * 8 * Blake3Constants.ChunkLen, 8 * Blake3Constants.ChunkLen),
                        KeySpan, startCounter + (ulong)(b * 8), _flags,
                        batchCvs.Slice(b * 64, 64));
                }
            }
            else
            {
                HashManySve2.HashMany(remaining.Slice(0, 4 * Blake3Constants.ChunkLen),
                    4, KeySpan, startCounter, _flags, batchCvs.Slice(0, 32));
            }

            return FinishAlignedSubtree(remaining.Length, batchCvs, startCounter, treeChunks);
        }
#endif

        /// <summary>
        /// After a batch kernel hashed the whole chunks before <paramref name="partial"/> and carried
        /// the partial chunk in a spare lane: starts that chunk from <paramref name="prefixCv"/>, its
        /// state before its final block, instead of compressing its blocks again one at a time.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private void StartPartialChunk(ulong counter, ReadOnlySpan<uint> prefixCv, ReadOnlySpan<byte> partial)
        {
            int lastBlock = (partial.Length - 1) >> 6;
            _chunkState.Initialize(KeySpan, counter, _flags);
            _chunkState.SetPrefix(prefixCv, lastBlock, partial.Slice(lastBlock * Blake3Constants.BlockLen));
        }

        /// <summary>
        /// Two or three whole chunks and the partial chunk after them through the 4-way NEON
        /// kernel, the partial chunk taking the spare lane; consumes all of
        /// <paramref name="length"/> bytes.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private void UpdateNeonPartialTail(ref byte start, int length, ref uint batch)
        {
            // Raw arguments: spans passed to a call need stack temporaries, and those appeared in
            // x86's Update frame even though this call is dead code there.
            ReadOnlySpan<byte> remaining = MemoryMarshal.CreateReadOnlySpan(ref start, length);
            Span<uint> batchCvs = MemoryMarshal.CreateSpan(ref batch, 64 * 8);
            Span<uint> prefix = stackalloc uint[8];
            ulong startCounter = _chunkState.ChunkCounter;
            int chunks = remaining.Length / Blake3Constants.ChunkLen;
            HashManyNeon.HashManyPartialTail(remaining, chunks, KeySpan, startCounter, _flags, batchCvs, prefix);
            for (int i = 0; i < chunks; i++)
            {
                AddChunkCv(batchCvs.Slice(i * 8, 8), startCounter - _chunkBase + (ulong)i + 1);
            }
            StartPartialChunk(startCounter + (ulong)chunks, prefix, remaining.Slice(chunks * Blake3Constants.ChunkLen));
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Update(ReadOnlySpan<byte> input)
        {
            const int subtreeChunks = 64;

            if (input.Length == 0) return;

            // New input means any deferred chunk is not the last one after all.
            FlushPendingCv();

            var remaining = input;
            Span<uint> chunkCv = stackalloc uint[8];
            Span<uint> batchCvs = HashManyAvx2.IsSupported || HashManyNeon.IsSupported
                                ? stackalloc uint[subtreeChunks * 8]
                                : HashManySse41.IsSupported
                                    ? stackalloc uint[8 * 8]
                                    : default;

            while (remaining.Length > 0)
            {
                if (_chunkState.Len == Blake3Constants.ChunkLen)
                {
                    var output = _chunkState.CreateOutput();
                    output.ChainingValue(chunkCv);

                    ulong nextChunk = _chunkState.ChunkCounter + 1;
                    AddChunkCv(chunkCv, nextChunk - _chunkBase);

                    _chunkState.Initialize(KeySpan, nextChunk, _flags);
                }

#if NET8_0_OR_GREATER
                // 12..15 exact full chunks at an 8-aligned counter on AVX-512: one 16-way ragged
                // pass plus SIMD parent reduction instead of an 8-way AVX2 pass + 4..7-way pass.
                if (HashManyAvx512.IsSupported && _chunkState.Len == 0
                    && ((_chunkState.ChunkCounter - _chunkBase) & 7) == 0
                    && remaining.Length >= 12 * Blake3Constants.ChunkLen
                    && remaining.Length < 16 * Blake3Constants.ChunkLen
                    && remaining.Length % Blake3Constants.ChunkLen == 0)
                {
                    int consumed = HashRagged16Exact(remaining, batchCvs);
                    remaining = remaining.Slice(consumed);
                    continue;
                }
#endif

                // AVX2 aligned-subtree fast path: 8, 16, 32 or 64 chunks reduced to one CV with
                // 8-way parent hashing. Kept out of line so this loop's register allocation
                // does not change for the paths below.
                if (HashManyAvx2.IsSupported && _chunkState.Len == 0
                    && (_chunkState.ChunkCounter & 7) == 0
                    && remaining.Length >= 8 * Blake3Constants.ChunkLen)
                {
                    int consumed = HashAlignedSubtree(remaining, batchCvs);
                    remaining = remaining.Slice(consumed);
                    continue;
                }

                // Same idea on ARM, in units of four chunks: without it Update merges chunk CVs
                // one at a time and pays three scalar parent compressions per four chunks.
                if (HashManyNeon.IsSupported && _chunkState.Len == 0
                    && (_chunkState.ChunkCounter & 3) == 0
                    && remaining.Length >= 4 * Blake3Constants.ChunkLen)
                {
                    int consumed = HashAlignedSubtreeNeon(remaining, batchCvs);
                    remaining = remaining.Slice(consumed);
                    continue;
                }

                // AVX2 batches of up to eight complete chunks. Inactive lanes reread valid input,
                // so remainders need neither padding nor a narrower second kernel.
                if (HashManyAvx2.IsSupported && _chunkState.Len == 0 && remaining.Length >= Blake3Constants.ChunkLen * 5)
                {
                    ulong startCounter = _chunkState.ChunkCounter;
                    int chunks = Math.Min(8, remaining.Length / Blake3Constants.ChunkLen);

                    // The interleaved serial kernel measured 6.6% slower than this one for a lone
                    // eight-chunk batch (8 KB Update).
                    int tail = remaining.Length - chunks * Blake3Constants.ChunkLen;
                    bool partialLane = chunks < 8 && tail > Blake3Constants.BlockLen;
#if NET8_0_OR_GREATER
                    // A full batch would preserve the misalignment for the entire write.
                    // Stop at the next eight-chunk boundary so the next iteration can use
                    // HashAlignedSubtree. With 48 chunks left, at least two 16-way batches
                    // remain after reaching the next 16-chunk boundary.
                    if (HashManyAvx512.IsSupported && remaining.Length >= 48 * Blake3Constants.ChunkLen)
                        chunks = 8 - (int)(startCounter & 7);
#endif
                    if (chunks == 8)
                        HashManyAvx2.HashMany(remaining, 8, KeySpan, startCounter, _flags, batchCvs);
                    else if (partialLane)
                        HashManyAvx2.HashManyPartialTail(remaining, chunks, KeySpan, startCounter, _flags, batchCvs, chunkCv);
                    else
                        HashManyAvx2.HashManyPartial(remaining, chunks, KeySpan, startCounter, _flags, batchCvs);

                    bool hasMore = remaining.Length > Blake3Constants.ChunkLen * chunks;
                    int cvsToAdd = hasMore ? chunks : chunks - 1;

                    for (int i = 0; i < cvsToAdd; i++)
                    {
                        AddChunkCv(batchCvs.Slice(i * 8, 8), startCounter - _chunkBase + (ulong)i + 1);
                    }

                    if (partialLane)
                    {
                        // The partial chunk's blocks were compressed in the spare lane.
                        StartPartialChunk(startCounter + (ulong)chunks, chunkCv,
                            remaining.Slice(Blake3Constants.ChunkLen * chunks));
                        remaining = default;
                        continue;
                    }

                    _chunkState.Initialize(KeySpan, startCounter + (ulong)chunks, _flags);

                    if (!hasMore)
                    {
                        // Preserve the final chunk for root finalization or the next update.
                        DeferChunkCv(batchCvs.Slice((chunks - 1) * 8, 8));
                    }

                    remaining = remaining.Slice(Blake3Constants.ChunkLen * chunks);
                    continue;
                }

                // 4-way fast path (NEON or SSE)
                // Three or four whole chunks as two interleaved two-chunk chains, ahead of the
                // 128-bit four-way kernel; see HashFourAvx2.
                if (HashFourAvx2.IsSupported && _chunkState.Len == 0
                    && remaining.Length >= Blake3Constants.ChunkLen * 3)
                {
                    ulong startCounter = _chunkState.ChunkCounter;
                    int chunks = Math.Min(4, remaining.Length / Blake3Constants.ChunkLen);
                    if (chunks == 4 && HashManyAvx2.HasAvx512Vl && remaining.Length < 5 * Blake3Constants.ChunkLen
                        && remaining.Length - 4 * Blake3Constants.ChunkLen > 7 * Blake3Constants.BlockLen)
                    {
                        // Four whole chunks and a long partial one: the eight-way kernel's fifth
                        // lane carries the partial chunk, as in the one-shot tree.
                        HashManyAvx2.HashManyPartialTail(remaining, 4, KeySpan, startCounter, _flags, batchCvs, chunkCv);
                        for (int i = 0; i < 4; i++)
                        {
                            AddChunkCv(batchCvs.Slice(i * 8, 8), startCounter - _chunkBase + (ulong)i + 1);
                        }
                        StartPartialChunk(startCounter + 4, chunkCv, remaining.Slice(4 * Blake3Constants.ChunkLen));
                        remaining = default;
                        continue;
                    }

                    if (chunks == 3 && remaining.Length - 3 * Blake3Constants.ChunkLen > Blake3Constants.BlockLen)
                    {
                        HashFourAvx2.HashFourPartial(remaining, 3, KeySpan, startCounter, _flags, batchCvs, chunkCv);
                        for (int i = 0; i < 3; i++)
                        {
                            AddChunkCv(batchCvs.Slice(i * 8, 8), startCounter - _chunkBase + (ulong)i + 1);
                        }
                        StartPartialChunk(startCounter + 3, chunkCv, remaining.Slice(3 * Blake3Constants.ChunkLen));
                        remaining = default;
                        continue;
                    }

                    HashFourAvx2.HashFour(remaining, chunks, KeySpan, startCounter, _flags, batchCvs);

                    bool hasMore = remaining.Length > Blake3Constants.ChunkLen * chunks;
                    if (chunks == 4 && ((startCounter - _chunkBase) & 3) == 0 && HashTwoAvx2.IsSupported)
                    {
                        if (!hasMore)
                        {
                            HashTwoAvx2.HashParents2(batchCvs.Slice(0, 32), KeySpan,
                                _flags | Blake3Constants.Parent, batchCvs.Slice(0, 16));
                            AddChunkCv(batchCvs.Slice(0, 8), ((startCounter - _chunkBase) >> 1) + 1);
                            _chunkState.Initialize(KeySpan, startCounter + 4, _flags);
                            DeferSubtreeCv(batchCvs.Slice(8, 8), 1);
                            remaining = default;
                            continue;
                        }

                        ReduceCvs(batchCvs.Slice(0, 32), 4, KeySpan, _flags);
                        AddChunkCv(batchCvs.Slice(0, 8), ((startCounter - _chunkBase) >> 2) + 1);
                        _chunkState.Initialize(KeySpan, startCounter + 4, _flags);
                        remaining = remaining.Slice(Blake3Constants.ChunkLen * 4);
                        continue;
                    }

                    int cvsToAdd = hasMore ? chunks : chunks - 1;

                    for (int i = 0; i < cvsToAdd; i++)
                    {
                        AddChunkCv(batchCvs.Slice(i * 8, 8), startCounter - _chunkBase + (ulong)i + 1);
                    }

                    _chunkState.Initialize(KeySpan, startCounter + (ulong)chunks, _flags);

                    if (!hasMore)
                    {
                        DeferChunkCv(batchCvs.Slice((chunks - 1) * 8, 8));
                    }

                    remaining = remaining.Slice(Blake3Constants.ChunkLen * chunks);
                    continue;
                }

                if ((HashManyNeon.IsSupported || HashManySse41.IsSupported)
                    && _chunkState.Len == 0 && remaining.Length >= Blake3Constants.ChunkLen * 4)
                {
                    ulong startCounter = _chunkState.ChunkCounter;

                    if (HashManyNeon.IsSupported)
                        HashManyNeon.HashMany(remaining, 4, KeySpan, startCounter, _flags, batchCvs);
                    else
                        HashManySse41.HashMany(remaining, 4, KeySpan, startCounter, _flags, batchCvs);

                    bool hasMore = remaining.Length > Blake3Constants.ChunkLen * 4;
                    int cvsToAdd = hasMore ? 4 : 3;

                    for (int i = 0; i < cvsToAdd; i++)
                    {
                        AddChunkCv(batchCvs.Slice(i * 8, 8), startCounter - _chunkBase + (ulong)i + 1);
                    }

                    _chunkState.Initialize(KeySpan, startCounter + 4, _flags);

                    if (!hasMore)
                    {
                        // Input ends exactly on the batch boundary; the 4th chunk's CV is already
                        // in batchCvs. Same deferral as the 8-way path above.
                        DeferChunkCv(batchCvs.Slice(3 * 8, 8));
                    }

                    remaining = remaining.Slice(Blake3Constants.ChunkLen * 4);
                    continue;
                }

                // Two or three whole chunks and a partial one on ARM (not SVE2): the partial chunk
                // takes the 4-way kernel's spare lane. Out of line and apart from the constant-count
                // branch below, so x86's Update compiles as before.
                if (HashManyNeon.IsSupported
#if NET10_0_OR_GREATER
                    && !HashManySve2.IsSupported
#endif
                    && !ArmTuning.UseScalarNeonTails
                    && _chunkState.Len == 0
                    && remaining.Length < Blake3Constants.ChunkLen * 4
                    && remaining.Length % Blake3Constants.ChunkLen > Blake3Constants.BlockLen
                    && remaining.Length > Blake3Constants.ChunkLen * 2 + 7 * Blake3Constants.BlockLen)
                {
                    UpdateNeonPartialTail(ref MemoryMarshal.GetReference(remaining), remaining.Length,
                        ref MemoryMarshal.GetReference(batchCvs));
                    remaining = default;
                    continue;
                }

                // Exactly three whole chunks on ARM through the 4-way NEON kernel. Two chunks
                // measured 24-28% slower than scalar there; see HashManyNeon.HashManyPartial.
                // SVE2 would gain on two chunks as the one-shot tree does, but making this count
                // variable added a stack slot and a zero-init to x86's Update (2026-09-23).
                if (HashManyNeon.IsSupported && !ArmTuning.UseScalarNeonTails && _chunkState.Len == 0
                    && remaining.Length >= Blake3Constants.ChunkLen * 3)
                {
                    ulong startCounter = _chunkState.ChunkCounter;
                    const int chunks = 3;
                    HashManyNeon.HashManyPartial(remaining, chunks, KeySpan, startCounter, _flags, batchCvs);

                    bool hasMore = remaining.Length > Blake3Constants.ChunkLen * chunks;
                    int cvsToAdd = hasMore ? chunks : chunks - 1;

                    for (int i = 0; i < cvsToAdd; i++)
                    {
                        AddChunkCv(batchCvs.Slice(i * 8, 8), startCounter - _chunkBase + (ulong)i + 1);
                    }

                    _chunkState.Initialize(KeySpan, startCounter + (ulong)chunks, _flags);

                    if (!hasMore)
                    {
                        DeferChunkCv(batchCvs.Slice((chunks - 1) * 8, 8));
                    }

                    remaining = remaining.Slice(Blake3Constants.ChunkLen * chunks);
                    continue;
                }

                if (HashTwoAvx2.IsSupported && _chunkState.Len == 0
                    && remaining.Length >= Blake3Constants.ChunkLen * 2)
                {
                    ulong startCounter = _chunkState.ChunkCounter;
                    if (HashFourAvx2.IsSupported && remaining.Length < Blake3Constants.ChunkLen * 3
                        && remaining.Length > Blake3Constants.ChunkLen * 2 + 3 * Blake3Constants.BlockLen)
                    {
                        HashFourAvx2.HashFourPartial(remaining, 2, KeySpan, startCounter, _flags, batchCvs, chunkCv);
                        AddChunkCv(batchCvs.Slice(0, 8), startCounter - _chunkBase + 1);
                        AddChunkCv(batchCvs.Slice(8, 8), startCounter - _chunkBase + 2);
                        StartPartialChunk(startCounter + 2, chunkCv, remaining.Slice(2 * Blake3Constants.ChunkLen));
                        remaining = default;
                        continue;
                    }

                    HashTwoAvx2.HashTwo(remaining, KeySpan, startCounter, _flags, batchCvs);
                    AddChunkCv(batchCvs.Slice(0, 8), startCounter - _chunkBase + 1);
                    bool hasMore = remaining.Length > Blake3Constants.ChunkLen * 2;
                    if (hasMore)
                        AddChunkCv(batchCvs.Slice(8, 8), startCounter - _chunkBase + 2);
                    _chunkState.Initialize(KeySpan, startCounter + 2, _flags);
                    if (!hasMore)
                        DeferChunkCv(batchCvs.Slice(8, 8));
                    remaining = remaining.Slice(Blake3Constants.ChunkLen * 2);
                    continue;
                }

                if (HashTwoAvx2.IsSupported && _chunkState.Len == 0
                    && remaining.Length > Blake3Constants.ChunkLen + 2 * Blake3Constants.BlockLen
                    && remaining.Length < 2 * Blake3Constants.ChunkLen)
                {
                    // One whole chunk and the partial one after it, in the pair kernel's two lanes.
                    ulong counter = _chunkState.ChunkCounter;
                    HashTwoAvx2.HashOneAndPartial(remaining, KeySpan, counter, _flags, batchCvs, chunkCv);
                    AddChunkCv(batchCvs.Slice(0, 8), counter + 1 - _chunkBase);
                    StartPartialChunk(counter + 1, chunkCv, remaining.Slice(Blake3Constants.ChunkLen));
                    remaining = default;
                    continue;
                }

                if (_chunkState.Len == 0 && remaining.Length > Blake3Constants.ChunkLen)
                {
                    HashChunkCv(KeySpan, remaining.Slice(0, Blake3Constants.ChunkLen),
                        _chunkState.ChunkCounter, _flags, chunkCv);

                    ulong nextChunk = _chunkState.ChunkCounter + 1;
                    AddChunkCv(chunkCv, nextChunk - _chunkBase);
                    _chunkState.Initialize(KeySpan, nextChunk, _flags);
                    remaining = remaining.Slice(Blake3Constants.ChunkLen);
                    continue;
                }

                int want = Blake3Constants.ChunkLen - _chunkState.Len;
                int take = Math.Min(want, remaining.Length);
                _chunkState.Update(remaining.Slice(0, take));
                remaining = remaining.Slice(take);
            }
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public unsafe void UpdateWithJoin(ReadOnlySpan<byte> input)
        {
            const int chunkLen = Blake3Constants.ChunkLen;

            // An empty update must not commit the deferred final CV. HashAlgorithm calls
            // this when TransformFinalBlock receives an empty buffer.
            if (input.IsEmpty) return;

            // As in Update: new input means a deferred chunk is not the last one.
            if (_hasPendingCv) FlushPendingCv();

            if (!HashManyAvx2.IsSupported || _chunkState.Len > 0)
            {
                if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported && ArmTuning.CortexA510)
                {
                    UpdateWithJoinArm(input);
                    return;
                }
                Update(input);
                return;
            }

            // Chunks we can hash in parallel; the final chunk (possibly partial) must
            // stay in _chunkState so Finalize can produce the root.
            int usableChunks = input.Length % chunkLen == 0
                ? input.Length / chunkLen - 1
                : input.Length / chunkLen;

            // Unit of work: keep 16-chunk units until there are enough 64-chunk units to keep
            // every core busy (~4 per core on 16 threads = 1 MiB). Previously switching to 64
            // chunks at 128 KiB left 256 KiB / 512 KiB / 1 MiB with only 4 / 8 / 16 units.
            int max16Chunks = Math.Max(2 * 64, Environment.ProcessorCount * 64);
            int subtreeChunks = usableChunks > max16Chunks ? 64 : 16;
            if (subtreeChunks == 64 && ((_chunkState.ChunkCounter & 63) != 0 || ((_chunkState.ChunkCounter - _chunkBase) & 63) != 0))
            {
                subtreeChunks = 16;
            }

            // The parallel path needs a counter aligned to the unit so each subtree is canonical
            // and can be reduced to a single CV by its worker.
            if ((_chunkState.ChunkCounter & (ulong)(subtreeChunks - 1)) != 0
                || ((_chunkState.ChunkCounter - _chunkBase) & (ulong)(subtreeChunks - 1)) != 0)
            {
                Update(input);
                return;
            }

            int subtrees = usableChunks / subtreeChunks;
            int tailBatches = (usableChunks - subtrees * subtreeChunks) / 8;

            // When the input is a whole number of chunks that splits into units with nothing
            // left over, the workers hash all of it and the last unit's CV is deferred (as
            // FinishAlignedSubtree does for Update) instead of holding back the final chunk,
            // which used to leave up to 15 chunks to the caller's serial path.
            bool deferLast = false;
            if (input.Length % chunkLen == 0)
            {
                int allChunks = input.Length / chunkLen;
                int fullSubtrees = allChunks / subtreeChunks;
                int rest = allChunks - fullSubtrees * subtreeChunks;
                if ((rest & 7) == 0)
                {
                    subtrees = fullSubtrees;
                    tailBatches = rest / 8;
                    deferLast = true;
                }
            }

            int items = subtrees + tailBatches;

            if (subtrees < 1 || items < 2)
            {
                Update(input);
                return;
            }

            // Gate concurrency across all sizes, matching HashMidSize (mid-size) and
            // HashAllAtOnceParallel (large): under heavy concurrent load, fall back to serial
            // Update instead of oversubscribing the thread pool.
            int slots = input.Length <= Blake3Tree.LoadGatedLength
                ? Blake3Tree.FanOutSlots
                : Blake3Tree.LargeFanOutSlots;

            int others = Blake3Tree.EnterMidSize();
            try
            {
                if (others >= slots)
                {
                    Update(input);
                    return;
                }

                UpdateWithJoinCore(input, subtreeChunks, subtrees, tailBatches, items, deferLast);
            }
            finally
            {
                Blake3Tree.LeaveMidSize();
            }
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        private unsafe void UpdateWithJoinArm(ReadOnlySpan<byte> input)
        {
            const int chunkLen = Blake3Constants.ChunkLen;

            if (_chunkState.Len > 0 || input.Length <= Blake3Tree.MaxUsefulLength)
            {
                Update(input);
                return;
            }

            // Chunks we can hash in parallel; the final chunk (possibly partial) must
            // stay in _chunkState so Finalize can produce the root.
            int usableChunks = input.Length % chunkLen == 0
                ? input.Length / chunkLen - 1
                : input.Length / chunkLen;

            // Use canonical 16-chunk units for smaller calls and 64-chunk units for larger calls.
            int subtreeChunks = usableChunks >= 2 * 64 ? 64 : 16;

            // The parallel path needs a counter aligned to the unit so each subtree is canonical
            // and can be reduced to a single CV by its worker.
            if ((_chunkState.ChunkCounter & (ulong)(subtreeChunks - 1)) != 0)
            {
                Update(input);
                return;
            }

            int subtrees = usableChunks / subtreeChunks;
            int tailBatches = (usableChunks - subtrees * subtreeChunks) / 8;
            int items = subtrees + tailBatches;

            if (subtrees < 1 || items < 2)
            {
                Update(input);
                return;
            }

            // Count every eligible ARM Join call, including serial fallbacks under load.
            // Only the first entrant may fan out; ordinary ARM Hash calls are not all counted.
            int others = Blake3Tree.EnterMidSize();
            try
            {
                if (others >= 1)
                {
                    Update(input);
                    return;
                }

                UpdateWithJoinCoreArm(input, subtreeChunks, subtrees, tailBatches, items);
            }
            finally
            {
                Blake3Tree.LeaveMidSize();
            }

        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        private unsafe void UpdateWithJoinCoreArm(ReadOnlySpan<byte> input,
            int subtreeChunks, int subtrees, int tailBatches, int items)
        {
            const int chunkLen = Blake3Constants.ChunkLen;
            int shift = subtreeChunks == 64 ? 6 : 4;

            ulong startCounter = _chunkState.ChunkCounter;
            uint flagsCopy = _flags;
            int subtreesLocal = subtrees;

            uint* keyPtr = stackalloc uint[8];
            KeySpan.CopyTo(new Span<uint>(keyPtr, 8));
            nint keyAddr = (nint)keyPtr;

            // Layout: one CV per subtree, then 8 CVs per tail batch.
            var cvBuffer = ArrayPool<uint>.Shared.Rent(subtrees * 8 + tailBatches * 64);

            try
            {
                fixed (byte* inputBase = &Unsafe.AsRef(in MemoryMarshal.GetReference(input)))
                {
                    // The same flat fan-out the one-shot tree uses, rather than Parallel.For.
                    // Parallel.For's replicating tasks wake the pool one hop at a time, which
                    // measured 18-27% slower there; this path was simply never migrated with it.
                    // RunOnPool returns only once every item has settled, so the pinned input
                    // and the stack-allocated key stay valid for exactly as long as before.
                    new JoinJobArm(items, inputBase, (uint*)keyAddr, cvBuffer, startCounter,
                        flagsCopy, subtreesLocal, subtreeChunks).RunOnPool(Environment.ProcessorCount);
                }

                Span<uint> tempCv = stackalloc uint[8];

                // Merge subtree CVs (units of subtreeChunks chunks; see AddChunkCv).
                for (int i = 0; i < subtrees; i++)
                {
                    cvBuffer.AsSpan(i * 8, 8).CopyTo(tempCv);
                    AddChunkCv(tempCv, ((startCounter - _chunkBase) >> shift) + (ulong)i + 1);
                }

                // Merge tail batch chunk CVs (units of 1 chunk).
                ulong tailStart = startCounter - _chunkBase + (ulong)(subtrees * subtreeChunks);
                for (int j = 0; j < tailBatches * 8; j++)
                {
                    cvBuffer.AsSpan(subtrees * 8 + j * 8, 8).CopyTo(tempCv);
                    AddChunkCv(tempCv, tailStart + (ulong)j + 1);
                }
            }
            finally
            {
                ArrayPool<uint>.Shared.Return(cvBuffer, clearArray: true);
            }

            int consumedChunks = subtrees * subtreeChunks + tailBatches * 8;
            _chunkState = new ChunkState(KeySpan, startCounter + (ulong)consumedChunks, _flags);

            // Remaining < 8 full chunks plus the reserved final chunk; Update handles it.
            Update(input.Slice(consumedChunks * chunkLen));
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private unsafe void UpdateWithJoinCore(ReadOnlySpan<byte> input,
            int subtreeChunks, int subtrees, int tailBatches, int items, bool deferLast)
        {
            const int chunkLen = Blake3Constants.ChunkLen;
            int shift = subtreeChunks == 64 ? 6 : 4;

            ulong startCounter = _chunkState.ChunkCounter;
            uint flagsCopy = _flags;
            int subtreesLocal = subtrees;

            uint* keyPtr = stackalloc uint[8];
            KeySpan.CopyTo(new Span<uint>(keyPtr, 8));
            nint keyAddr = (nint)keyPtr;

            // Layout: one CV per subtree, then 8 CVs per tail batch.
            // Use stack storage up to 64 CVs (up to 1 MiB at 16-chunk units, 4 MiB at 64-chunk
            // units) to skip ArrayPool contention and full-bucket clearing.
            int totalCvs = subtrees + tailBatches * 8;
            uint[]? rented = totalCvs > 64 ? ArrayPool<uint>.Shared.Rent(totalCvs * 8) : null;
            Span<uint> stackCvs = rented is null ? stackalloc uint[64 * 8] : default;
            Span<uint> cvSpan = rented is not null
                ? rented.AsSpan(0, totalCvs * 8)
                : stackCvs.Slice(0, totalCvs * 8);

            try
            {
                fixed (byte* inputBase = &Unsafe.AsRef(in MemoryMarshal.GetReference(input)))
                fixed (uint* cvPtr = cvSpan)
                {
                    new JoinJob(items, inputBase, (uint*)keyAddr, cvPtr, startCounter,
                        flagsCopy, subtreesLocal, subtreeChunks).RunOnPool(Environment.ProcessorCount);
                }

                // Merge subtree CVs using SIMD parent reductions on maximal aligned power-of-two blocks.
                ulong relUnit = (startCounter - _chunkBase) >> shift;
                if (deferLast && tailBatches == 0 && subtrees >= 2
                    && BitOperations.IsPow2((uint)subtrees)
                    && (relUnit & (ulong)(subtrees - 1)) == 0)
                {
                    ReduceCvsToTwo(cvSpan, subtrees, KeySpan, _flags);
                    int halfSubtrees = subtrees >> 1;
                    int halfLog = BitOperations.Log2((uint)halfSubtrees);
                    AddChunkCv(cvSpan.Slice(0, 8), (relUnit >> halfLog) + 1);
                    DeferSubtreeCv(cvSpan.Slice(8, 8), shift + halfLog);
                }
                else
                {
                    int mergedSubtrees = deferLast && tailBatches == 0 ? subtrees - 1 : subtrees;
                    int idx = 0;
                    while (idx < mergedSubtrees)
                    {
                        int rem = mergedSubtrees - idx;
                        ulong pos = relUnit + (ulong)idx;
                        int maxPow2 = 1 << BitOperations.Log2((uint)rem);
                        if (pos != 0)
                        {
                            int tz = BitOperations.TrailingZeroCount(pos);
                            if (tz < 30)
                            {
                                int alignLimit = 1 << tz;
                                if (maxPow2 > alignLimit) maxPow2 = alignLimit;
                            }
                        }

                        if (maxPow2 >= 2)
                        {
                            ReduceCvs(cvSpan.Slice(idx * 8, maxPow2 * 8), maxPow2, KeySpan, _flags);
                            int log2 = BitOperations.Log2((uint)maxPow2);
                            AddChunkCv(cvSpan.Slice(idx * 8, 8), (pos >> log2) + 1);
                        }
                        else
                        {
                            AddChunkCv(cvSpan.Slice(idx * 8, 8), pos + 1);
                        }
                        idx += maxPow2;
                    }

                    if (mergedSubtrees != subtrees)
                    {
                        DeferSubtreeCv(cvSpan.Slice(mergedSubtrees * 8, 8), shift);
                    }
                }

                // Merge tail batch chunk CVs (units of 1 chunk).
                ulong tailStart = startCounter - _chunkBase + (ulong)(subtrees * subtreeChunks);
                int mergedTail = deferLast && tailBatches > 0 ? tailBatches * 8 - 1 : tailBatches * 8;
                for (int j = 0; j < mergedTail; j++)
                {
                    AddChunkCv(cvSpan.Slice((subtrees + j) * 8, 8), tailStart + (ulong)j + 1);
                }

                if (mergedTail != tailBatches * 8)
                {
                    DeferChunkCv(cvSpan.Slice((subtrees + mergedTail) * 8, 8));
                }
            }
            finally
            {
                cvSpan.Clear();
                if (rented is not null)
                    ArrayPool<uint>.Shared.Return(rented, clearArray: false);
            }

            int consumedChunks = subtrees * subtreeChunks + tailBatches * 8;
            _chunkState.Initialize(KeySpan, startCounter + (ulong)consumedChunks, _flags);

            // Remaining < 8 full chunks plus the reserved final chunk; Update handles it.
            // Nothing remains when the last unit was deferred.
            if (!deferLast) Update(input.Slice(consumedChunks * chunkLen));
        }

        /// <summary>
        /// Writes the 32-byte digest and returns true when the input so far is a single chunk;
        /// otherwise writes nothing and returns false.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool TryFinalizeSingleChunk32(Span<byte> output)
        {
            if (_hasPendingCv || _cvStackLen != 0 || !BitConverter.IsLittleEndian) return false;
            _chunkState.RootBytes32(output);
            return true;
        }

        /// <summary>
        /// Writes the 64-byte XOF block and returns true when the input so far is a single chunk;
        /// otherwise writes nothing and returns false.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool TryFinalizeSingleChunk64(Span<byte> output)
        {
            if (_hasPendingCv || _cvStackLen != 0 || !BitConverter.IsLittleEndian) return false;
            _chunkState.RootBytes64(output);
            return true;
        }

        [SkipLocalsInit]
        public Output Finalize()
        {
            // Single-chunk input: the chunk itself is the root. Handled before anything else so
            // this path touches no stack buffers and no tree state -- it is the whole cost of
            // hashing a short string, and an extra stackalloc above it was measurable.
            if (!_hasPendingCv && _cvStackLen == 0)
            {
                return _chunkState.CreateOutput();
            }

            Span<uint> chunkCv = stackalloc uint[8];

            if (_hasPendingCv && _chunkState.Len == 0)
            {
                // The deferred chunk really was the last one. Its CV is already known, so the
                // whole chunk (16 compressions) does not have to be hashed a second time.
                // DeferChunkCv only runs with a non-empty stack, so the root is a parent node
                // and the CV alone is sufficient.
                PendingCvSpan.CopyTo(chunkCv);
            }
            else
            {
                FlushPendingCv();

                var output = _chunkState.CreateOutput();

                if (_cvStackLen == 0)
                {
                    return output;
                }

                output.ChainingValue(chunkCv);
            }

            Span<uint> parentBlock = stackalloc uint[16];
            Span<uint> leftCv = stackalloc uint[8];

            int stackIdx = (int)_cvStackLen;
            while (stackIdx > 0)
            {
                stackIdx--;
                CvStackSpan.Slice(stackIdx * 8, 8).CopyTo(leftCv);
                leftCv.CopyTo(parentBlock.Slice(0, 8));
                chunkCv.CopyTo(parentBlock.Slice(8, 8));

                if (stackIdx == 0)
                {
                    var rootOutput = new Output();
                    rootOutput.Init(KeySpan, parentBlock, 0, Blake3Constants.BlockLen,
                        _flags | Blake3Constants.Parent);
                    return rootOutput;
                }

                CompressCv(KeySpan, parentBlock, 0, Blake3Constants.BlockLen,
                    _flags | Blake3Constants.Parent, chunkCv);
            }

            var finalOutput = new Output();
            finalOutput.Init(KeySpan, parentBlock, 0, Blake3Constants.BlockLen,
                _flags | Blake3Constants.Parent);
            return finalOutput;
        }

        /// <summary>
        /// Zeroes the key, every CV-stack slot that can have been written, and the chunk state
        /// (whose CV is key-derived).
        /// </summary>
        /// <remarks>
        /// After n chunks the stack has never been deeper than bitlength(n), plus one slot for a
        /// deferred CV, so only that prefix is cleared instead of all ~1.7 KB. Wiping the whole
        /// state was one of three full-size memory passes per short-lived Hasher.
        /// </remarks>
        public void Clear()
        {
            ref byte keyRef = ref Unsafe.As<uint, byte>(ref MemoryMarshal.GetReference(KeySpan));
            Unsafe.WriteUnaligned(ref keyRef, default(Vector128<byte>));
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref keyRef, 16), default(Vector128<byte>));
            ClearUsedCvStack();
            _chunkState.Clear();
            _cvStackLen = 0;
            _hasPendingCv = false;
        }

        /// <summary>
        /// Zeroes every CV-stack slot written since the stack was last cleared.
        /// </summary>
        /// <remarks>
        /// Slots are only written once a chunk has completed, which moves the chunk counter past
        /// <c>_chunkBase</c>; <see cref="Reset"/> clears the stack before moving the counter back,
        /// so a counter still at the base means nothing needs clearing -- the common case for a
        /// short hash, which then skips an out-of-line memset.
        /// </remarks>
        private void ClearUsedCvStack()
        {
            if (_chunkState.ChunkCounter == _chunkBase) return;

            ulong chunks = _chunkState.ChunkCounter - _chunkBase + 1;
            int usedSlots = Math.Min(Blake3Constants.MaxDepth,
                64 - BitOperations.LeadingZeroCount(chunks) + 1);
            CvStackSpan.Slice(0, usedSlots * 8).Clear();
        }

        public void Reset()
        {
            ClearUsedCvStack();
            _cvStackLen = 0;
            _hasPendingCv = false;
            _chunkState.Initialize(KeySpan, _chunkBase, _flags);
        }
    }
}

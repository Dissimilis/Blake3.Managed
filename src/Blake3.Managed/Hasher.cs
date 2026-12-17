using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using Blake3.Managed.Internal;

namespace Blake3.Managed;

/// <summary>
/// An incremental hash state that can accept any number of writes.
/// </summary>
public unsafe struct Hasher : IDisposable
{
    private Blake3Core.HasherState _state;
    private bool _initialized;

    private static int s_maxDegreeOfParallelism = -1;

    /// <summary>
    /// The most threads <see cref="Hash(ReadOnlySpan{byte})"/> may use for a large input.
    /// -1, the default, lets the thread pool decide; 1 hashes on the calling thread only.
    /// </summary>
    /// <remarks>
    /// This is process-wide, and a hint rather than a guarantee: it caps the number of workers
    /// one call queues to the shared thread pool, which may still run them on fewer threads. Setting it to 1 is the stronger statement -- that path skips the pool
    /// entirely and runs the serial tree, which is what a caller who is already parallelising
    /// over many inputs wants, since nesting two fan-outs on one pool costs more than it buys.
    ///
    /// The value never affects the digest. Every unit the parallel path hashes is a canonical
    /// power-of-two subtree, so the tree shape is the same however the work is divided.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">
    /// The value is 0 or below -1.
    /// </exception>
    public static int MaxDegreeOfParallelism
    {
        get => Volatile.Read(ref s_maxDegreeOfParallelism);
        set
        {
            if (value == 0 || value < -1)
            {
                throw new ArgumentOutOfRangeException(nameof(value), value,
                    "MaxDegreeOfParallelism must be -1 (unlimited) or a positive number.");
            }

            Volatile.Write(ref s_maxDegreeOfParallelism, value);
        }
    }

    [Obsolete("Use New() to create a new instance of Hasher", true)]
    public Hasher()
    {
    }

    private Hasher(ReadOnlySpan<uint> key, uint flags)
    {
        // In place, not `_state = new HasherState(...)`: that zeroes and copies ~1.9 KB per
        // hasher. See HasherState.Initialize.
        Unsafe.SkipInit(out this);
        _state.Initialize(key, flags, 0);
        _initialized = true;
    }

    /// <summary>
    /// The default hash function.
    /// </summary>
    /// <param name="input">The input data to hash.</param>
    /// <returns>The calculated 256-bit/32-byte hash.</returns>
    [SkipLocalsInit]
    public static Hash Hash(ReadOnlySpan<byte> input)
    {
        // Written directly into the returned value: the previous shape produced 64 root bytes,
        // copied 32 into a stack buffer, then copied those 32 again into the Hash.
        //
        // SkipInit rather than `new Hash()`: every path below writes all 32 bytes, so zero-
        // initialising first is 32 bytes of stores that are immediately overwritten. That is
        // measurable when the whole call is under 100 ns.
        Unsafe.SkipInit(out Blake3.Managed.Hash hash);

        // Snapshotted once: the branch below and the value handed to the parallel path must be
        // the same reading, or a concurrent setter could send a call that took the "serial"
        // branch into the pool uncapped. It cannot change the digest either way, only the
        // schedule, but a call should honour one setting rather than two.
        //
        // Deliberately read here rather than pushed below the serial branches. Doing that saves
        // an acquire load on short inputs, but it reshapes this dispatch and measured 6-7.5%
        // worse at 64 KB with eight concurrent callers, reproducibly across three runs: that
        // load is a mixed regime where some callers fan out and others do not, and it is
        // sensitive to the cost and layout of this path. The load is not worth the risk.
        int degree = Volatile.Read(ref s_maxDegreeOfParallelism);

        if (input.Length <= Blake3Constants.BlockLen && CompressSse41.IsSupported)
        {
            // The most common shape by far: one block, unkeyed. Dispatched here rather than
            // through Blake3Core so the whole hash is a single call into the compressor.
            CompressSse41.CompressRootIvSingleBlock(input, hash.AsWordSpan());
        }
        else if (input.Length <= 2 * Blake3Constants.BlockLen && CompressSse41.IsSupported)
        {
            // Exactly two blocks: fully unrolled, every flag a compile-time constant.
            CompressSse41.CompressRootIvTwoBlocks(input, hash.AsWordSpan());
        }
        else if (input.Length <= 3 * Blake3Constants.BlockLen && CompressSse41.IsSupported)
        {
            CompressSse41.CompressRootIvThreeBlocks(input, hash.AsWordSpan());
        }
        else if (input.Length <= Blake3Constants.ChunkLen && CompressSse41.IsSupported)
        {
            // Multi-block single chunk, unkeyed: straight to the fused chunk loop, same reason.
            CompressSse41.HashChunkRoot32Iv(input, hash.AsWordSpan());
        }
        else if (input.Length <= Blake3Constants.ChunkLen)
        {
            Blake3Core.HashOneChunkRoot32(Blake3Constants.IV, 0, 0, hash.AsSpan(), input);
        }
        else if (input.Length <= Blake3Tree.MaxUsefulLength || degree == 1)
        {
            // Wide-frontier tree: compresses parents in batches instead of one at a time. Used
            // below the size where the thread-pool path takes over, and at any size when the
            // caller has capped parallelism at one -- a pool with a single thread would do the
            // same work plus the hand-off.
#if NET8_0_OR_GREATER
            if (System.Runtime.Intrinsics.X86.Avx512F.VL.IsSupported
                && input.Length > 3 * 1024 && input.Length <= 4 * 1024)
                Blake3Tree.HashFourChunkRoot32(input, hash.AsSpan());
            else
#endif
                Blake3Tree.HashAllAtOnce(input, Blake3Constants.IV, 0, hash.AsSpan());
        }
        else if (Blake3Tree.IsMidSize(input.Length))
        {
            // Load-gated band: fans out only while the process is lightly loaded.
            Blake3Tree.HashMidSize(input, Blake3Constants.IV, 0, hash.AsSpan(), degree);
        }
        else
        {
            Blake3Core.HashLargeParallel(input, Blake3Constants.IV, 0, hash.AsSpan(),
                degree);
        }

        return hash;
    }

    /// <summary>
    /// The keyed hash function, as a one-shot over an input that is already in hand.
    /// </summary>
    /// <param name="key">The 32-byte key.</param>
    /// <param name="input">The input data to hash.</param>
    /// <returns>The calculated 256-bit/32-byte keyed hash.</returns>
    /// <remarks>
    /// The same dispatch ladder as the unkeyed <see cref="Hash(ReadOnlySpan{byte})"/>, which the
    /// keyed mode could not reach before: keyed callers had to go through NewKeyed, Update and
    /// Finalize, and the incremental state cannot use the tree, because it must assume more
    /// input may arrive. The digest is identical to that sequence for the same key and input.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The key is not 32 bytes.</exception>
    [SkipLocalsInit]
    public static Hash HashKeyed(ReadOnlySpan<byte> key, ReadOnlySpan<byte> input)
    {
        if (key.Length != Blake3.Managed.Hash.Size)
        {
            throw new ArgumentOutOfRangeException(nameof(key), "Expecting the key to be 32 bytes");
        }

        Unsafe.SkipInit(out Blake3.Managed.Hash hash);

        if (BitConverter.IsLittleEndian)
        {
            // The key bytes already are the key words: read them where they lie.
            HashWithKey(MemoryMarshal.Cast<byte, uint>(key), Blake3Constants.KeyedHash, input, hash.AsSpan());
            return hash;
        }

        Span<uint> keyWords = stackalloc uint[8];
        Blake3Core.WordsFromLeBytes(key, keyWords);

        HashWithKey(keyWords, Blake3Constants.KeyedHash, input, hash.AsSpan());
        return hash;
    }

    /// <summary>
    /// Shared body for the keyed one-shot paths: the unkeyed ladder with a caller-supplied key
    /// and domain-separation flags.
    /// </summary>
    /// <remarks>
    /// The short-input compressors the unkeyed path uses are specialised on the IV and on zero
    /// flags, so they cannot serve a keyed hash; the general single-chunk and tree entries below
    /// take both. Everything above one chunk is the same code the unkeyed hash runs.
    /// </remarks>
    [SkipLocalsInit]
    private static void HashWithKey(ReadOnlySpan<uint> keyWords, uint flags,
        ReadOnlySpan<byte> input, Span<byte> output)
    {
        // Read here rather than lazily inside the branch that uses it, matching the unkeyed
        // ladder. Deferring it looks like a free saving for short inputs and is not: on the
        // unkeyed path it measured 6-7.5% worse at 64 KB with eight concurrent callers,
        // reproducibly across three runs, because it reshapes the dispatch around a load that
        // is a mixed serial/parallel regime. Whether that carries over to the keyed path has
        // not been measured, but matching the shape costs nothing and diverging risks a known
        // bad one.
        int degree = Volatile.Read(ref s_maxDegreeOfParallelism);

        if (input.Length <= Blake3Constants.ChunkLen)
        {
            Blake3Core.HashOneChunkRoot32(keyWords, 0, flags, output, input);
        }
        else if (input.Length <= Blake3Tree.MaxUsefulLength || degree == 1)
        {
            Blake3Tree.HashAllAtOnce(input, keyWords, flags, output);
        }
        else if (Blake3Tree.IsMidSize(input.Length))
        {
            Blake3Tree.HashMidSize(input, keyWords, flags, output, degree);
        }
        else
        {
            Blake3Core.HashLargeParallel(input, keyWords, flags, output, degree);
        }
    }

    /// <summary>
    /// The default hash function.
    /// </summary>
    /// <param name="input">The input data to hash.</param>
    /// <param name="output">The output hash.</param>
    [SkipLocalsInit]
    public static void Hash(ReadOnlySpan<byte> input, Span<byte> output)
    {
        // The caller-provided 256-bit destination is also the common one-shot adapter path.
        // Use the same fused compressors as the value-returning overload, without producing
        // a full 64-byte XOF block and copying its first half back out of scratch memory.
        if (output.Length == Blake3.Managed.Hash.Size && input.Length <= Blake3Constants.ChunkLen)
        {
            if (CompressSse41.IsSupported)
            {
                var words = MemoryMarshal.Cast<byte, uint>(output);
                if (input.Length <= Blake3Constants.BlockLen)
                    CompressSse41.CompressRootIvSingleBlock(input, words);
                else if (input.Length <= 2 * Blake3Constants.BlockLen)
                    CompressSse41.CompressRootIvTwoBlocks(input, words);
                else if (input.Length <= 3 * Blake3Constants.BlockLen)
                    CompressSse41.CompressRootIvThreeBlocks(input, words);
                else
                    CompressSse41.HashChunkRoot32Iv(input, words);
            }
            else
            {
                Blake3Core.HashOneChunkRoot32(Blake3Constants.IV, 0, 0, output, input);
            }
            return;
        }

        int degree = Volatile.Read(ref s_maxDegreeOfParallelism);

        // Dispatch on input length first. Splitting on output length at the top left a hole:
        // a single-chunk input asking for more than 64 output bytes matched neither the
        // single-chunk branch nor the multi-chunk one, and fell through to a tree builder that
        // cannot describe a sub-chunk input.
        if (input.Length <= Blake3Constants.ChunkLen)
        {
            if (output.Length <= 64)
            {
                Blake3Core.HashOneChunk(Blake3Constants.IV, 0, 0, output, input);
            }
            else
            {
                // Extended output from one chunk needs the chunk's full Output state, which the
                // chunk state produces on its own: the ~1.9 KB HasherState around it adds nothing.
                HashOneChunkXof(input, output);
            }
        }
        else if (input.Length <= Blake3Tree.MaxUsefulLength || degree == 1)
        {
#if NET8_0_OR_GREATER
            if (System.Runtime.Intrinsics.X86.Avx512F.VL.IsSupported
                && output.Length == Blake3.Managed.Hash.Size
                && input.Length > 3 * 1024 && input.Length <= 4 * 1024)
                Blake3Tree.HashFourChunkRoot32(input, output);
            else
#endif
                Blake3Tree.HashAllAtOnce(input, Blake3Constants.IV, 0, output);
        }
        else if (Blake3Tree.IsMidSize(input.Length))
        {
            Blake3Tree.HashMidSize(input, Blake3Constants.IV, 0, output, degree);
        }
        else
        {
            Blake3Core.HashLargeParallel(input, Blake3Constants.IV, 0, output,
                degree);
        }
    }

    /// <summary>
    /// Extended output from an input of at most one chunk, which is that chunk's root output.
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void HashOneChunkXof(ReadOnlySpan<byte> input, Span<byte> output)
    {
        if (BitConverter.IsLittleEndian)
        {
            // Absorb through a fused block loop (SSE, or scalar on ARM), then hand only the final
            // block to the Output: ChunkState.Update compresses through the generic span
            // compressor, one call per block with the chaining value round-tripping through memory.
            Span<uint> cv = stackalloc uint[8];
            int pos = CompressSse41.IsSupported
                ? CompressSse41.HashChunkPrefixIv(input, cv)
                : CompressScalar.HashChunkPrefix(Blake3Constants.IV, 0, 0, input, cv);
            int lastLen = input.Length - pos;

            Span<uint> block = stackalloc uint[16];
            if (lastLen == Blake3Constants.BlockLen)
            {
                MemoryMarshal.Cast<byte, uint>(input.Slice(pos)).CopyTo(block);
            }
            else
            {
                block.Clear();
                input.Slice(pos).CopyTo(MemoryMarshal.AsBytes(block));
            }

            uint flags = (pos == 0 ? Blake3Constants.ChunkStart : 0u) | Blake3Constants.ChunkEnd;
            Unsafe.SkipInit(out Blake3Core.Output root);
            root.Init(cv, block, 0, (uint)lastLen, flags);
            root.RootOutputBytes(output);
            return;
        }

        var chunk = new Blake3Core.ChunkState(Blake3Constants.IV, 0, 0);
        chunk.Update(input);
        chunk.CreateOutput().RootOutputBytes(output);
    }

    /// <summary>
    /// Releases the hasher and zeros any key material from memory.
    /// </summary>
    public void Dispose()
    {
        if (_initialized)
        {
            _state.Clear();
            _initialized = false;
        }
    }

    /// <summary>
    /// Reset the Hasher to its initial state.
    /// </summary>
    public void Reset()
    {
        if (!_initialized) ThrowNotInitialized();
        _state.Reset();
    }

    /// <summary>Bytes processed since creation or reset, including any restored prefix.</summary>
    /// <exception cref="OverflowException">The byte count exceeds <see cref="long.MaxValue"/>.</exception>
    public long Length
    {
        get
        {
            if (!_initialized) ThrowNotInitialized();
            return _state.Length;
        }
    }

    /// <summary>Upper bound in bytes for a saved hasher state.</summary>
    public static int MaxStateSize => Blake3Core.HasherState.MaxStateSize;

    /// <summary>
    /// Saves a portable checkpoint without changing the hasher. The result can contain
    /// input bytes and key-derived material. Store it securely.
    /// </summary>
    /// <exception cref="InvalidOperationException">The hasher is uninitialized or disposed.</exception>
    /// <exception cref="OverflowException">The byte count exceeds <see cref="long.MaxValue"/>.</exception>
    public byte[] SaveState()
    {
        if (!_initialized) ThrowNotInitialized();
        return _state.SaveState(default);
    }

    /// <summary>Writes the saved state without changing the hasher. Returns the bytes written.</summary>
    /// <exception cref="ArgumentException">The destination is too short.</exception>
    /// <exception cref="InvalidOperationException">The hasher is uninitialized or disposed.</exception>
    /// <exception cref="OverflowException">The byte count exceeds <see cref="long.MaxValue"/>.</exception>
    public int SaveState(Span<byte> destination)
    {
        if (!_initialized) ThrowNotInitialized();
        return _state.SaveState(destination, default);
    }

    /// <summary>
    /// Restores a trusted checkpoint made in the same mode with the same key or derivation
    /// context. Returns false without changing the hasher on invalid or incompatible data.
    /// </summary>
    /// <exception cref="InvalidOperationException">The hasher is uninitialized or disposed.</exception>
    public bool TryRestoreState(ReadOnlySpan<byte> state)
    {
        if (!_initialized) ThrowNotInitialized();
        return _state.TryRestoreState(state, default, long.MaxValue);
    }

    /// <summary>
    /// Add input bytes to the hash state. You can call this any number of times.
    /// </summary>
    /// <param name="data">The input data byte buffer to hash.</param>
    public void Update(ReadOnlySpan<byte> data)
    {
        if (!_initialized) ThrowNotInitialized();
        if (!_state.TryUpdateWithinChunk(data)) _state.Update(data);
    }

    /// <summary>
    /// Add input data to the hash state. You can call this any number of times.
    /// </summary>
    /// <typeparam name="T">Type of the data</typeparam>
    /// <param name="data">The data span to hash.</param>
    public void Update<T>(ReadOnlySpan<T> data) where T : unmanaged
    {
        if (!_initialized) ThrowNotInitialized();
        if (!_state.TryUpdateWithinChunk(MemoryMarshal.AsBytes(data))) _state.Update(MemoryMarshal.AsBytes(data));
    }

    /// <summary>
    /// Add input bytes to the hash state using parallel hashing for large inputs.
    /// </summary>
    /// <param name="data">The input byte buffer.</param>
    public void UpdateWithJoin(ReadOnlySpan<byte> data)
    {
        if (!_initialized) ThrowNotInitialized();
        if (!_state.TryUpdateWithinChunk(data)) _state.UpdateWithJoin(data);
    }

    /// <summary>
    /// Add input data span to the hash state using parallel hashing for large inputs.
    /// </summary>
    public void UpdateWithJoin<T>(ReadOnlySpan<T> data) where T : unmanaged
    {
        if (!_initialized) ThrowNotInitialized();
        if (!_state.TryUpdateWithinChunk(MemoryMarshal.AsBytes(data))) _state.UpdateWithJoin(MemoryMarshal.AsBytes(data));
    }

    /// <summary>
    /// Finalize the hash state and return the Hash of the input.
    /// </summary>
    /// <returns>The calculated 256-bit/32-byte hash.</returns>
    [SkipLocalsInit]
#pragma warning disable 465
    public Hash Finalize()
#pragma warning restore 465
    {
        if (!_initialized) ThrowNotInitialized();
        Unsafe.SkipInit(out Blake3.Managed.Hash hash);
        if (_state.TryFinalizeSingleChunk32(hash.AsSpan())) return hash;
        var output = _state.Finalize();
        output.RootOutputBytes(hash.AsSpan());
        return hash;
    }

    /// <summary>
    /// Finalize the hash state to the output span, which can supply any number of output bytes.
    /// </summary>
    /// <param name="hash">Output buffer.</param>
    public void Finalize(Span<byte> hash)
    {
        if (!_initialized) ThrowNotInitialized();
        if (hash.Length == Blake3.Managed.Hash.Size && _state.TryFinalizeSingleChunk32(hash)) return;
        if (hash.Length == Blake3Constants.BlockLen && _state.TryFinalizeSingleChunk64(hash)) return;
        var output = _state.Finalize();
        output.RootOutputBytes(hash);
    }

    /// <summary>
    /// Finalize the hash state starting at the given byte offset in the output stream.
    /// </summary>
    /// <param name="offset">Byte offset into the output stream.</param>
    /// <param name="hash">Output buffer.</param>
    public void Finalize(ulong offset, Span<byte> hash)
    {
        if (!_initialized) ThrowNotInitialized();
        var output = _state.Finalize();
        output.RootOutputBytesAt(offset, hash);
    }

    /// <summary>
    /// Finalize the hash state starting at the given byte offset in the output stream.
    /// </summary>
    /// <param name="offset">Byte offset into the output stream.</param>
    /// <param name="hash">Output buffer.</param>
    public void Finalize(long offset, Span<byte> hash)
    {
        if (offset < 0) throw new ArgumentOutOfRangeException(nameof(offset), "Offset must be non-negative.");
        Finalize((ulong)offset, hash);
    }

    /// <summary>
    /// Construct a new Hasher for the regular hash function.
    /// </summary>
    public static Hasher New()
    {
        return new Hasher(Blake3Constants.IV, 0);
    }

    /// <summary>
    /// Construct a new Hasher for the keyed hash function.
    /// </summary>
    /// <param name="key">A 32 byte key.</param>
    [SkipLocalsInit]
    public static Hasher NewKeyed(ReadOnlySpan<byte> key)
    {
        if (key.Length != 32) throw new ArgumentOutOfRangeException(nameof(key), "Expecting the key to be 32 bytes");

        Span<uint> keyWords = stackalloc uint[8];
        Blake3Core.WordsFromLeBytes(key, keyWords);
        return new Hasher(keyWords, Blake3Constants.KeyedHash);
    }

    /// <summary>
    /// Construct a new Hasher for the key derivation function.
    /// </summary>
    public static Hasher NewDeriveKey(string text)
    {
        return NewDeriveKey(Encoding.UTF8.GetBytes(text));
    }

    /// <summary>
    /// Construct a new Hasher for the key derivation function.
    /// </summary>
    [SkipLocalsInit]
    public static Hasher NewDeriveKey(ReadOnlySpan<byte> str)
    {
        var contextHasher = new Blake3Core.HasherState(Blake3Constants.IV, Blake3Constants.DeriveKeyContext);
        contextHasher.Update(str);
        var contextOutput = contextHasher.Finalize();
        Span<byte> contextBytes = stackalloc byte[Blake3Constants.KeyLen];
        contextOutput.RootOutputBytes(contextBytes);

        Span<uint> keyWords = stackalloc uint[8];
        Blake3Core.WordsFromLeBytes(contextBytes, keyWords);
        return new Hasher(keyWords, Blake3Constants.DeriveKeyMaterial);
    }

    /// <summary>
    /// Construct a new Hasher for the regular hash function directly in <paramref name="hasher"/>.
    /// </summary>
    /// <remarks>
    /// Same result as <c>hasher = Hasher.New()</c>, faster for short inputs. <see cref="Hasher"/>
    /// is a ~1.9 KB struct, and returning one by value makes the caller zero its local and then
    /// copy the whole state into it; building it in the caller's storage does neither. For a
    /// 64-byte New/Update/Finalize/Dispose that measured 0.58-0.79 of the time on ARM64 and 0.70
    /// on x86 (2026-09-25); from a few kilobytes up the difference disappears into the hashing.
    /// <para>
    /// Dispose it with <c>try</c>/<c>finally</c>, not <c>using (hasher)</c>: a <c>using</c>
    /// statement over an existing struct variable disposes a copy, so the key material in
    /// <paramref name="hasher"/> itself would not be cleared.
    /// </para>
    /// </remarks>
    /// <param name="hasher">Receives the new hasher.</param>
    public static void New(out Hasher hasher)
    {
        Construct(out hasher, Blake3Constants.IV, 0);
    }

    /// <summary>
    /// Construct a new Hasher for the keyed hash function directly in <paramref name="hasher"/>.
    /// See <see cref="New(out Hasher)"/> for when this is worth using.
    /// </summary>
    /// <param name="key">A 32 byte key.</param>
    /// <param name="hasher">Receives the new hasher.</param>
    [SkipLocalsInit]
    public static void NewKeyed(ReadOnlySpan<byte> key, out Hasher hasher)
    {
        if (key.Length != 32) throw new ArgumentOutOfRangeException(nameof(key), "Expecting the key to be 32 bytes");

        if (BitConverter.IsLittleEndian)
        {
            Construct(out hasher, MemoryMarshal.Cast<byte, uint>(key), Blake3Constants.KeyedHash);
            return;
        }

        Span<uint> keyWords = stackalloc uint[8];
        Blake3Core.WordsFromLeBytes(key, keyWords);
        Construct(out hasher, keyWords, Blake3Constants.KeyedHash);
    }

    /// <summary>
    /// Construct a new Hasher for the key derivation function directly in <paramref name="hasher"/>.
    /// See <see cref="New(out Hasher)"/> for when this is worth using.
    /// </summary>
    /// <param name="text">The context string.</param>
    /// <param name="hasher">Receives the new hasher.</param>
    public static void NewDeriveKey(string text, out Hasher hasher)
    {
        NewDeriveKey(Encoding.UTF8.GetBytes(text), out hasher);
    }

    /// <summary>
    /// Construct a new Hasher for the key derivation function directly in <paramref name="hasher"/>.
    /// See <see cref="New(out Hasher)"/> for when this is worth using.
    /// </summary>
    /// <param name="str">The context string, as bytes.</param>
    /// <param name="hasher">Receives the new hasher.</param>
    [SkipLocalsInit]
    public static void NewDeriveKey(ReadOnlySpan<byte> str, out Hasher hasher)
    {
        var contextHasher = new Blake3Core.HasherState(Blake3Constants.IV, Blake3Constants.DeriveKeyContext);
        contextHasher.Update(str);
        var contextOutput = contextHasher.Finalize();
        Span<byte> contextBytes = stackalloc byte[Blake3Constants.KeyLen];
        contextOutput.RootOutputBytes(contextBytes);

        Span<uint> keyWords = stackalloc uint[8];
        Blake3Core.WordsFromLeBytes(contextBytes, keyWords);
        Construct(out hasher, keyWords, Blake3Constants.DeriveKeyMaterial);
    }

    // The in-place counterpart of the private constructor: every field but the CV stack is
    // written (see HasherState.Initialize), and nothing is zeroed or copied.
    private static void Construct(out Hasher hasher, ReadOnlySpan<uint> key, uint flags)
    {
        Unsafe.SkipInit(out hasher);
        hasher._state.Initialize(key, flags, 0);
        hasher._initialized = true;
    }

    [DoesNotReturn]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ThrowNotInitialized()
    {
        throw new InvalidOperationException("The Hasher is not initialized. Use Hasher.New(), Hasher.NewKeyed(), or Hasher.NewDeriveKey() to create an instance.");
    }
}

using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace Blake3.Managed.Internal;

/// <summary>
/// All-at-once hashing for inputs whose length is known up front.
/// </summary>
/// <remarks>
/// The incremental hasher must assume more input may arrive, so it merges each chunk CV into a
/// stack as it goes and cannot use a wide parent kernel: at 64 KB that means 63 parent nodes
/// compressed one at a time, around a quarter of the total work at that size.
///
/// When the whole input is in hand the tree can instead be built with a wide frontier, keeping
/// many sibling CVs live so parents are compressed 8 at a time, and stopping at exactly two CVs
/// so the final parent can carry the ROOT flag. That last detail is why the incremental path
/// cannot do this: it merges the final pair into one CV without ROOT, and the information needed
/// to produce root output is gone by then.
///
/// This mirrors the reference implementation's compress_subtree_wide / compress_subtree_to_parent_node.
/// It is single-threaded by design; callers use the thread-pool path above the size where that wins.
/// </remarks>
internal static class Blake3Tree
{
    /// <summary>Chunks the best available kernel hashes at once.</summary>
    private static int SimdDegree =>
        HashManyAvx2.IsSupported ? 8
#if NET10_0_OR_GREATER
        : HashManySve2.IsSupported ? 8
#endif
        : HashManyNeon.IsSupported || HashManySse41.IsSupported ? 4
        : 1;

    /// <summary>
    /// Largest input the serial tree always handles. Above it a single caller on an idle
    /// machine gains from the thread-pool fan-out: four 16-chunk units measured 2-2.6x faster
    /// than one thread at 48-64 KB on two Zen 4 hosts (2026-09-15/16).
    /// </summary>
    internal const int MaxUsefulLength = 32 * Blake3Constants.ChunkLen;

    /// <summary>
    /// Up to this length the fan-out yields when enough other mid-size hashes are in flight.
    /// </summary>
    /// <remarks>
    /// The fan-out only pays when there are idle cores to absorb the units. With sixteen callers
    /// hashing 48-64 KB inputs concurrently, the serial tree sustained about 56 GB/s aggregate and
    /// the parallel path about 44 GB/s on a 16-thread Zen 4 (2026-09-16): every unit hand-off is
    /// pure overhead once the machine is saturated. Inputs in this band split into four units, so
    /// while fewer than ProcessorCount / 4 other hashes of this band are running, each fans out.
    ///
    /// The count covers both paths on purpose. Gating on running <em>parallel</em> hashes alone
    /// produced a mix of serial and parallel callers, and the mix measured worse than either
    /// extreme: admitting one parallel hash at a time cost 10% at eight callers, admitting four
    /// cost 8-11% at sixteen. Counting every caller switches the whole band together, so a load
    /// above the threshold runs all-serial, which matched the old cutoff within noise at eight
    /// and sixteen callers. Above this length the previous behaviour is kept unchanged; the same
    /// trade-off exists there and is a separate decision.
    /// </remarks>
    /// <remarks>
    /// Raised from 72 chunks once the 32-72 band's gate had been measured: the reason the gate
    /// pays has nothing to do with the band's width. The serial tree sustains more aggregate
    /// throughput than the fan-out whenever every core is already busy (about 56 GB/s against
    /// 44 GB/s on a 16-thread Zen 4), and that is a property of the machine, not of the input
    /// size, so the same trade-off exists at every size the fan-out serves.
    /// </remarks>
    internal const int LoadGatedLength = 256 * Blake3Constants.ChunkLen;

    /// <summary>
    /// How many hashes of this band may fan out at once before the rest take the serial tree.
    /// </summary>
    /// <remarks>
    /// <c>ProcessorCount / 4</c> because an input in this band splits into four units, so that
    /// many concurrent callers are enough to keep every core busy. The floor is 2, not 1, and
    /// the difference is not cosmetic: with one slot the *second* caller closes the gate for
    /// everyone, and on a machine small enough for the division to reach 1 that leaves cores
    /// idle rather than protecting a busy machine. Measured on four Cortex-A73 cores at 64 KiB,
    /// aggregate went 1,009 MB/s at one caller, **554 at two**, 1,106 at four -- a second caller
    /// nearly halving throughput, with two of the four cores doing nothing.
    ///
    /// The division is still right where it came from. Sixteen logical CPUs is eight physical
    /// cores with SMT, so eight concurrent serial callers already saturate the machine and four
    /// slots is the measured optimum there; the floor does not change that value and cannot
    /// disturb it.
    /// </remarks>
    private static readonly int s_fanOutSlots = Math.Max(2, Environment.ProcessorCount / 4);

    /// <summary>
    /// Slots for lengths above <see cref="LoadGatedLength"/>.
    /// </summary>
    /// <remarks>
    /// Wider than <see cref="s_fanOutSlots"/>, and it has to be. That count comes from an input
    /// in the band splitting into four units; above the band a 1 MiB input splits into far more,
    /// so reusing four leaves eight callers in the mixed regime -- four fanning out, four serial
    /// -- and measured 0.935 / 0.883 / 0.858 at 512 KiB, 1 MiB and 10 MiB, while sixteen callers
    /// ended up mostly serial and gained 19.1 / 13.8 / 4.5%. Eight callers want every hash
    /// parallel and sixteen want most of them serial, so the count belongs between the two.
    /// At <c>ProcessorCount / 2</c>, on a 16-thread Zen 4 host: 1.161 at 512 KiB and 1.134 at
    /// 1 MiB with sixteen callers, 1.029 at 10 MiB, eight callers 0.977-1.002, single callers
    /// 0.984-0.995, nothing losing more than 5%. Neutral on four Cortex-A73 cores (0.989-1.011),
    /// where the floor of 2 applies.
    /// </remarks>
    private static readonly int s_largeFanOutSlots = Math.Max(2, Environment.ProcessorCount / 2);

    private static int s_midSizeInFlight;

    /// <summary>
    /// Whether a one-shot hash of <paramref name="length"/> bytes needs the load-gated
    /// dispatch in <see cref="HashMidSize"/> rather than the serial tree.
    /// </summary>
    /// <remarks>
    /// Every length above the serial tree's range is gated, not just the 32-256 chunk band;
    /// <see cref="LoadGatedLength"/> now only selects which slot count applies. Lengths above it
    /// used to fan out unconditionally, and that was the worst cell measured against the Rust
    /// crate: 43,476 MB/s at 1 MiB with sixteen callers against its serial 66,025. The reason
    /// the gate pays -- the serial tree sustaining more aggregate throughput once every core is
    /// busy -- is a property of the machine, not of the band, so it does not stop at 256 KiB.
    /// </remarks>
    internal static bool IsMidSize(int length) =>
        length > MaxUsefulLength;

    /// <summary>
    /// Hashes a mid-size input (see <see cref="IsMidSize"/>) with the thread-pool tree while the
    /// process is lightly loaded and with the serial tree otherwise.
    /// </summary>
    /// <summary>
    /// Number of concurrent mid-size hashes allowed to fan out. Shared with
    /// <see cref="Blake3Core.HasherState.UpdateWithJoin"/>: the band must switch together, and
    /// counting only one of the two paths produced a mixed regime worse than either extreme.
    /// </summary>
    internal static int FanOutSlots => s_fanOutSlots;

    /// <summary>Slot count above <see cref="LoadGatedLength"/>, shared with <c>UpdateWithJoin</c>.</summary>
    internal static int LargeFanOutSlots => s_largeFanOutSlots;

    /// <summary>Registers a mid-size hash and returns how many others were already in flight.</summary>
    internal static int EnterMidSize() => Interlocked.Increment(ref s_midSizeInFlight) - 1;

    /// <summary>Deregisters a hash registered by <see cref="EnterMidSize"/>.</summary>
    internal static void LeaveMidSize() => Interlocked.Decrement(ref s_midSizeInFlight);

    internal static void HashMidSize(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key, uint flags,
        Span<byte> output, int maxDegreeOfParallelism)
    {
        int others = EnterMidSize();
        try
        {
            // One fixed slot count for the whole band, not one derived from the input size.
            // Scaling it per call -- ProcessorCount divided by the units this length would queue
            // -- is the rule the numbers seem to argue for, and it was tried: it measured 6-7.5%
            // worse at 64 KB with eight callers, reproducibly across three runs, even at sizes
            // where the formula produces exactly this value. Eight callers at that size is a
            // mixed regime where some fan out and some do not, and it is sensitive to how long
            // each caller holds the counter, so the arithmetic is not free. Left as measured.
            int slots = input.Length <= LoadGatedLength ? s_fanOutSlots : s_largeFanOutSlots;

            if (others < slots)
            {
                HashAllAtOnceParallel(input, key, flags, output, maxDegreeOfParallelism);
            }
            else
            {
                HashAllAtOnce(input, key, flags, output);
            }
        }
        finally
        {
            LeaveMidSize();
        }
    }

    /// <summary>
    /// Hashes <paramref name="input"/> (which must be longer than one chunk) and writes root
    /// output bytes, of any length, to <paramref name="output"/>.
    /// </summary>
    [SkipLocalsInit]
    internal static void HashAllAtOnce(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key, uint flags,
        Span<byte> output)
    {
        Span<uint> parentBlock = stackalloc uint[16];
        if (input.Length <= 2 * Blake3Constants.ChunkLen)
        {
            // Two chunks already are the root's two children. No frontier or parent
            // reduction is needed, even when the final chunk is partial.
            HashChunks(input, key, 0, flags, parentBlock);
        }
        else
        {
            CompressSubtreeToParentBlock(input, key, 0, flags, parentBlock, interleaveFullBatches: true);
        }

        if (output.Length == 32 && BitConverter.IsLittleEndian)
        {
            Blake3Core.CompressCv(key, parentBlock, 0, Blake3Constants.BlockLen,
                flags | Blake3Constants.Parent | Blake3Constants.Root,
                MemoryMarshal.Cast<byte, uint>(output));
            return;
        }

        // The root is the final parent node: two CVs as its message, with ROOT applied by Output.
        var rootOutput = new Blake3Core.Output();
        rootOutput.Init(key, parentBlock, 0, Blake3Constants.BlockLen, flags | Blake3Constants.Parent);
        rootOutput.RootOutputBytes(output);
    }


    /// <summary>
    /// Hashes a large input, splitting the tree across the thread pool.
    /// </summary>
    /// <remarks>
    /// The input is cut into equal power-of-two units so every unit is a canonical subtree and its
    /// chaining value needs no special casing. Every worker is queued to the pool up front and the
    /// units are claimed through one shared counter, with the calling thread working alongside.
    ///
    /// This replaced Parallel.For, which was 18-27% slower at every size from 128 KB to 10 MB in
    /// a same-run comparison. Parallel.For starts one task and lets each running replica queue
    /// the next, so on a job that lasts tens of microseconds most of the pool is still waking up
    /// when the work runs out. Queueing all the workers at once from the calling thread releases
    /// them together, and the shared counter keeps the balance dynamic. It also allocates about
    /// a hundred bytes per call instead of 4 KB.
    /// </remarks>
    [SkipLocalsInit]
    internal static unsafe void HashAllAtOnceParallel(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
        uint flags, Span<byte> output, int maxDegreeOfParallelism = -1)
    {
        const int chunkLen = Blake3Constants.ChunkLen;

        // A cap has to reach the unit sizing as well as the worker count. Capping only the workers
        // would still cut the input into ProcessorCount * 4 units and then push them through
        // fewer threads, paying the hand-off cost for parallelism that was asked not to happen.
        //
        // Clamped to the core count: a cap above it is a ceiling on threads, not a reason to cut
        // the input finer than the machine can actually run. It also keeps the arithmetic below
        // in range -- degree * 4 * 2 overflowed for very large caps, wrapping the loop bound
        // negative, growing units until the whole input was one unit, and then faulting in the
        // two-CV root fold.
        int degree = maxDegreeOfParallelism > 0
            ? Math.Min(maxDegreeOfParallelism, Environment.ProcessorCount)
            : Environment.ProcessorCount;

        // One flat fan-out, not a recursive split. Recursing with Parallel.Invoke blocks a pool
        // thread at every internal node waiting on its children, which starves the pool: it was
        // 2.4x slower than a flat schedule at 1 MB even though it balanced the leaves perfectly.
        int totalChunks = (input.Length + chunkLen - 1) / chunkLen;
        int targetUnits = Math.Max(2, degree * 4);

        // 16 chunks is the floor: 8-chunk units measured the same within noise, 4-chunk units
        // measured worse at 128-256 KB. All logical cores measured better than any smaller cap.
        int unitChunks = 16;

        // big.LITTLE, up to 1 MiB: cut the input much finer. With cores of two speeds the job
        // ends when the last unit on a slow core does, and coarse units made adding the slow
        // cores a loss -- on an ODROID N2+ (4x A73 + 2x A53) a 1 MiB hash took 776 us on all six
        // cores against 592 us on the four A73s alone (2026-09-25). Four-chunk units, 32 per
        // core, measured 0.47 / 0.67 / 0.72 / 0.82 / 0.75 of the time at 64 / 192 / 256 / 512
        // KiB / 1 MiB, but 1.06-1.08 at 128 KiB, where the old sizing's eight 16-chunk units
        // happen to balance four fast and two slow cores exactly. Above 1 MiB it was a tie at
        // 2 MiB and 9% / 6% worse at 4 / 10 MiB: the tail is then a small share of the job and
        // the extra units (per-unit parent tails, a serial fold of ~n parents) are not. Only
        // where the cores differ: on a uniform x86 host 4-chunk units measured slower. The ARM
        // check is a JIT-time constant, so other platforms compile as before.
        if (HashManyNeon.IsSupported && totalChunks <= 1024 && CoreTopology.IsHeterogeneous)
        {
            targetUnits = Math.Max(2, degree * 32);
            unitChunks = 4;
        }

        while (totalChunks / unitChunks > targetUnits * 2 && unitChunks < 4096)
        {
            unitChunks *= 2;
        }

        int unitBytes = unitChunks * chunkLen;
        int fullUnits = input.Length / unitBytes;
        int tailBytes = input.Length - fullUnits * unitBytes;
        int units = fullUnits + (tailBytes > 0 ? 1 : 0);

        uint[]? rented = units > 64 ? ArrayPool<uint>.Shared.Rent(units * 8) : null;
        Span<uint> stackCvs = rented is null ? stackalloc uint[64 * 8] : default;
        Span<uint> cvSpan = rented is not null
            ? rented.AsSpan(0, units * 8)
            : stackCvs.Slice(0, units * 8);
        try
        {
            fixed (byte* inputPtr = input)
            fixed (uint* keyPtr = key)
            fixed (uint* cvPtr = cvSpan)
            {
                var job = new SubtreeJob(units)
                {
                    InputAddr = (nint)inputPtr,
                    KeyAddr = (nint)keyPtr,
                    CvAddr = (nint)cvPtr,
                    Flags = flags,
                    UnitBytes = unitBytes,
                    UnitChunks = unitChunks,
                    FullUnits = fullUnits,
                    TailBytes = tailBytes,
                };

                job.RunOnPool(degree);
            }

            // Fold the unit chaining values left to right, carrying an odd one up unchanged. That
            // pairing reproduces BLAKE3's canonical tree for any number of units, and stopping at
            // two leaves exactly the root's children so the final parent can carry ROOT.
            Span<uint> scratch = stackalloc uint[32 * 8];

            int numCvs = units;
            while (numCvs > 2)
            {
                numCvs = CompressParentsGeneral(cvSpan, numCvs, key, flags, scratch, cvSpan);
            }

            if (output.Length == 32 && BitConverter.IsLittleEndian)
            {
                Blake3Core.CompressCv(key, cvSpan.Slice(0, 16), 0, Blake3Constants.BlockLen,
                    flags | Blake3Constants.Parent | Blake3Constants.Root,
                    MemoryMarshal.Cast<byte, uint>(output));
                return;
            }

            Span<uint> parentBlock = stackalloc uint[16];
            cvSpan.Slice(0, 16).CopyTo(parentBlock);

            var rootOutput = new Blake3Core.Output();
            rootOutput.Init(key, parentBlock, 0, Blake3Constants.BlockLen,
                flags | Blake3Constants.Parent);
            rootOutput.RootOutputBytes(output);
        }
        finally
        {
            if (rented is not null)
            {
                ArrayPool<uint>.Shared.Return(rented);
            }
        }
    }

    /// <summary>
    /// Whether this machine's cores run at clearly different speeds (big.LITTLE), read once from
    /// Linux sysfs: <c>cpu_capacity</c> where the kernel exposes it, else
    /// <c>cpufreq/cpuinfo_max_freq</c>. Anything unreadable counts as uniform.
    /// </summary>
    /// <remarks>
    /// A class of its own so the files are read on the first parallel hash that asks, not when
    /// <see cref="Blake3Tree"/> is first touched. Only the CPUs the process may run on count
    /// (<c>Cpus_allowed_list</c> at startup): pinned to the A73s alone, the finer units were a
    /// 6.6% loss at 1 MiB, because there is no slow core to wait for.
    /// </remarks>
    private static class CoreTopology
    {
        internal static readonly bool IsHeterogeneous = Detect();

        private static bool Detect()
        {
            try
            {
                if (!OperatingSystem.IsLinux()) return false;

                HashSet<int>? allowed = AllowedCpus();
                int min = int.MaxValue, max = 0;
                foreach (var dir in Directory.EnumerateDirectories("/sys/devices/system/cpu", "cpu*"))
                {
                    string name = Path.GetFileName(dir);
                    if (name.Length < 4 || !int.TryParse(name.AsSpan(3), out int cpu)) continue;
                    if (allowed is not null && !allowed.Contains(cpu)) continue;

                    int value = ReadInt(Path.Combine(dir, "cpu_capacity"));
                    if (value <= 0) value = ReadInt(Path.Combine(dir, "cpufreq", "cpuinfo_max_freq"));
                    if (value <= 0) continue;

                    min = Math.Min(min, value);
                    max = Math.Max(max, value);
                }

                // More than 10% apart: a real second core type, not two clusters of one design
                // whose frequency tables differ by a step.
                return max > 0 && max > min + min / 10;
            }
            catch
            {
                return false;
            }
        }

        private static int ReadInt(string path) =>
            File.Exists(path) && int.TryParse(File.ReadAllText(path).AsSpan().Trim(), out int value) ? value : 0;

        // "Cpus_allowed_list:\t0-1,4" -> {0, 1, 4}; null when absent or unparsable (all CPUs).
        private static HashSet<int>? AllowedCpus()
        {
            const string prefix = "Cpus_allowed_list:";
            foreach (string line in File.ReadLines("/proc/self/status"))
            {
                if (!line.StartsWith(prefix, StringComparison.Ordinal)) continue;

                var cpus = new HashSet<int>();
                foreach (string part in line.Substring(prefix.Length).Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
                {
                    int dash = part.IndexOf('-');
                    if (dash < 0)
                    {
                        if (!int.TryParse(part, out int single)) return null;
                        cpus.Add(single);
                    }
                    else
                    {
                        if (!int.TryParse(part.AsSpan(0, dash), out int from) || !int.TryParse(part.AsSpan(dash + 1), out int to)) return null;
                        for (int c = from; c <= to; c++) cpus.Add(c);
                    }
                }
                return cpus.Count > 0 ? cpus : null;
            }
            return null;
        }
    }

    /// <summary>
    /// A fixed number of independent work items, claimed through one shared counter by the
    /// calling thread plus pool workers that are all queued at once.
    /// </summary>
    /// <remarks>
    /// The pinned addresses the items read are valid only until <see cref="RunOnPool"/> returns.
    /// That is safe because it returns only after every item is done, and a worker scheduled
    /// late finds the counter exhausted and touches nothing but the counter.
    /// </remarks>
    internal abstract class FlatJob : IThreadPoolWorkItem
    {
        // Explicit layout guarantees Next (claimed by every worker) and Done/Waiting
        // (updated on completion / polled by WaitAll) live on separate 64-byte cache lines;
        // LayoutKind.Auto on a class reorders loose padding fields before int fields.
        [StructLayout(LayoutKind.Explicit, Size = 128)]
        private struct JobCounters
        {
            [FieldOffset(0)] public int Next;
            [FieldOffset(64)] public int Done;
            [FieldOffset(68)] public int Waiting;
        }

        private readonly int _items;
        private JobCounters _counters;
        private Exception? _exception;

        protected FlatJob(int items)
        {
            _items = items;
        }

        protected abstract void Process(int item);

        /// <summary>
        /// Runs every item and returns only once all of them are settled, whatever happens.
        /// </summary>
        /// <remarks>
        /// The pinned addresses the items read are valid only until this returns, so nothing
        /// may leave early: a failed enqueue or a throwing item still drains the remaining
        /// units and waits for the workers already running before the exception surfaces.
        /// </remarks>
        public void RunOnPool(int degree)
        {
            int workers = Math.Min(degree, _items) - 1;
            try
            {
                for (int w = 0; w < workers; w++)
                {
                    ThreadPool.UnsafeQueueUserWorkItem(this, preferLocal: false);
                }
            }
            catch (Exception ex)
            {
                Interlocked.CompareExchange(ref _exception, ex, null);
            }

            Execute();
            WaitAll();

            if (_exception is { } failure)
            {
                throw failure;
            }
        }

        public void Execute()
        {
            int completed = 0;
            while (true)
            {
                int i = Interlocked.Increment(ref _counters.Next) - 1;
                if (i >= _items) break;

                try
                {
                    Process(i);
                }
                catch (Exception ex)
                {
                    // Keep draining: every claimed item must be settled before the caller may
                    // release the memory the items point into.
                    Interlocked.CompareExchange(ref _exception, ex, null);
                }

                completed++;
            }

            if (completed > 0 && Interlocked.Add(ref _counters.Done, completed) == _items)
            {
                if (Volatile.Read(ref _counters.Waiting) != 0)
                {
                    lock (this)
                    {
                        Monitor.PulseAll(this);
                    }
                }
            }
        }

        /// <remarks>
        /// An interrupt must not cut the wait short. `Monitor.Wait` throws
        /// `ThreadInterruptedException` if the waiting thread is interrupted, and letting that
        /// escape would unwind the caller out of its `fixed` block and release the pooled CV
        /// buffer while a worker is still reading both -- the one way the drain guarantee could
        /// be broken without any item misbehaving. So the interrupt is absorbed, the wait is
        /// resumed, and the request is re-armed on the way out, which leaves the caller's own
        /// interrupt semantics intact without abandoning the workers.
        ///
        /// Using the object's monitor only on the slow path after spinning avoids allocating a
        /// <see cref="ManualResetEventSlim"/> on every parallel call.
        /// </remarks>
        private void WaitAll()
        {
            bool interrupted = false;
            try
            {
                // Spin through a ~35-step hybrid spin (matching ManualResetEventSlim's default
                // spin budget) before falling back to Monitor.Wait. Sub-100 us parallel jobs
                // finish well within this window and avoid kernel sleep/wake latency entirely.
                var spinner = new SpinWait();
                int spins = 0;
                while (Volatile.Read(ref _counters.Done) < _items)
                {
                    if (spins >= 35)
                    {
                        Volatile.Write(ref _counters.Waiting, 1);
                        try
                        {
                            lock (this)
                            {
                                while (Volatile.Read(ref _counters.Done) < _items)
                                {
                                    Monitor.Wait(this);
                                }
                            }
                        }
                        catch (ThreadInterruptedException)
                        {
                            interrupted = true;
                        }
                    }
                    else
                    {
                        try
                        {
                            spinner.SpinOnce(sleep1Threshold: -1);
                        }
                        catch (ThreadInterruptedException)
                        {
                            interrupted = true;
                        }
                        spins++;
                    }
                }
            }
            finally
            {
                if (interrupted)
                {
                    Thread.CurrentThread.Interrupt();
                }
            }
        }
    }

    private sealed unsafe class SubtreeJob : FlatJob
    {
        public nint InputAddr, KeyAddr, CvAddr;
        public uint Flags;
        public int UnitBytes, UnitChunks, FullUnits, TailBytes;

        public SubtreeJob(int units) : base(units)
        {
        }

        protected override void Process(int i)
        {
            int length = i < FullUnits ? UnitBytes : TailBytes;
            SubtreeCvSerial(
                new ReadOnlySpan<byte>((void*)(InputAddr + (nint)i * UnitBytes), length),
                new ReadOnlySpan<uint>((void*)KeyAddr, 8),
                (ulong)i * (ulong)UnitChunks, Flags,
                new Span<uint>((void*)(CvAddr + (nint)i * 8 * sizeof(uint)), 8));
        }
    }

    /// <summary>
    /// One parent level over an arbitrary number of chaining values, written back in place.
    /// </summary>
    /// <remarks>
    /// <see cref="CompressParents"/> requires 16-CV buffers so it can run the 8-way kernel over a
    /// short tail; here the count can be far larger, so batches of eight are done through the
    /// kernel and whatever remains through scratch or scalar compression.
    /// </remarks>
    private static int CompressParentsGeneral(Span<uint> cvs, int numChildren, ReadOnlySpan<uint> key,
        uint flags, Span<uint> scratch, Span<uint> outCvs)
    {
        uint parentFlags = flags | Blake3Constants.Parent;
        int numParents = numChildren / 2;
        int p = 0;

        if (HashManyAvx2.IsSupported)
        {
#if NET8_0_OR_GREATER
            if (HashManyAvx512.IsSupported)
            {
                for (; p + 16 <= numParents; p += 16)
                {
                    HashManyAvx512.HashParents16(cvs.Slice(p * 16, 256), key, parentFlags,
                        outCvs.Slice(p * 8, 128));
                }
            }
#endif
            for (; p + 8 <= numParents; p += 8)
            {
                // Copy the children out first: output overlaps input when folding in place.
                cvs.Slice(p * 16, 128).CopyTo(scratch);
                HashManyAvx2.HashParents8(scratch, key, parentFlags, outCvs.Slice(p * 8, 64));
            }
        }
        else if (HashManyNeon.IsSupported)
        {
            for (; p + 4 <= numParents; p += 4)
            {
                cvs.Slice(p * 16, 64).CopyTo(scratch);
                HashManyNeon.HashParents4(scratch, key, parentFlags, outCvs.Slice(p * 8, 32));
            }
        }

        if (HashTwoAvx2.IsSupported && numParents - p == 2)
        {
            cvs.Slice(p * 16, 32).CopyTo(scratch);
            HashTwoAvx2.HashParents2(scratch.Slice(0, 32), key, parentFlags, outCvs.Slice(p * 8, 16));
            p = numParents;
        }

        for (; p < numParents; p++)
        {
            cvs.Slice(p * 16, 16).CopyTo(scratch);
            Blake3Core.CompressCv(key, scratch.Slice(0, 16), 0, Blake3Constants.BlockLen,
                parentFlags, outCvs.Slice(p * 8, 8));
        }

        if ((numChildren & 1) != 0)
        {
            cvs.Slice(numParents * 16, 8).CopyTo(scratch);
            scratch.Slice(0, 8).CopyTo(outCvs.Slice(numParents * 8, 8));
            return numParents + 1;
        }

        return numParents;
    }

    /// <summary>
    /// Reduces a subtree to one chaining value on this thread, using the wide SIMD frontier.
    /// </summary>
    [SkipLocalsInit]
    private static void SubtreeCvSerial(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
        ulong chunkCounter, uint flags, Span<uint> outCv)
    {
        Span<uint> a = stackalloc uint[16 * 8];
        Span<uint> b = stackalloc uint[16 * 8];

        int numCvs = CompressSubtreeWide(input, key, chunkCounter, flags, a);

        bool inA = true;
        while (numCvs > 1)
        {
            numCvs = inA
                ? CompressParents(a, numCvs, key, flags, b)
                : CompressParents(b, numCvs, key, flags, a);
            inA = !inA;
        }

        (inA ? a : b).Slice(0, 8).CopyTo(outCv);
    }

    /// <summary>
    /// Reduces one canonical subtree to the description of its top node, rather than to a chaining
    /// value.
    /// </summary>
    /// <remarks>
    /// A chaining value is lossy: <see cref="Blake3Core.Output"/> retains the input CV, block,
    /// counter, block length and flags, and ROOT has to be applied when that node is compressed,
    /// not afterwards. Callers that may end up holding the root itself -- a single-subtree input --
    /// or that want extended output therefore need the node, not its CV. Fold several of these
    /// with <see cref="RootFromCvs"/>, taking each one's
    /// <see cref="Blake3Core.Output.ChainingValue"/>.
    ///
    /// <paramref name="chunkCounter"/> is the index of the subtree's first chunk in the whole
    /// input. The subtree must be canonical: a power-of-two number of chunks starting at a
    /// multiple of that count, or a short trailing subtree.
    /// </remarks>
    [SkipLocalsInit]
    internal static void SubtreeOutput(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
        ulong chunkCounter, uint flags, out Blake3Core.Output output)
    {
        if (input.Length <= Blake3Constants.ChunkLen)
        {
            // One chunk, whole or partial. The chunk state leaves the final block uncompressed,
            // which is exactly the state the output needs.
            var chunk = new Blake3Core.ChunkState(key, chunkCounter, flags);
            chunk.Update(input);
            output = chunk.CreateOutput();
            return;
        }

        Span<uint> parentBlock = stackalloc uint[16];
        CompressSubtreeToParentBlock(input, key, chunkCounter, flags, parentBlock);

        output = new Blake3Core.Output();
        output.Init(key, parentBlock, 0, Blake3Constants.BlockLen, flags | Blake3Constants.Parent);
    }

    /// <summary>
    /// Folds two or more subtree chaining values into root output bytes of any length, starting at
    /// <paramref name="seekOffset"/> in the output stream.
    /// </summary>
    /// <remarks>
    /// The same left-to-right fold <see cref="HashAllAtOnceParallel"/> applies to its unit CVs, so
    /// the digest matches a single-threaded hash of the same input. <paramref name="cvs"/> is
    /// consumed in place.
    /// </remarks>
    [SkipLocalsInit]
    internal static void RootFromCvs(Span<uint> cvs, int numCvs, ReadOnlySpan<uint> key, uint flags,
        ulong seekOffset, Span<byte> output)
    {
        Span<uint> scratch = stackalloc uint[16 * 8];

        while (numCvs > 2)
        {
            numCvs = CompressParentsGeneral(cvs, numCvs, key, flags, scratch, cvs);
        }

        Span<uint> parentBlock = stackalloc uint[16];
        cvs.Slice(0, 16).CopyTo(parentBlock);

        var rootOutput = new Blake3Core.Output();
        rootOutput.Init(key, parentBlock, 0, Blake3Constants.BlockLen, flags | Blake3Constants.Parent);
        rootOutput.RootOutputBytesAt(seekOffset, output);
    }

    /// <summary>
    /// Reduces the whole input to exactly two chaining values, returned as one 16-word parent block.
    /// </summary>
    /// <remarks>
    /// <paramref name="chunkCounter"/> is the index of the subtree's first chunk in the whole
    /// input; it is zero for a whole-input hash and non-zero only for a caller-supplied subtree.
    /// </remarks>
    [SkipLocalsInit]
    private static void CompressSubtreeToParentBlock(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
        ulong chunkCounter, uint flags, Span<uint> parentBlock, bool interleaveFullBatches = false)
    {
        // Two buffers ping-ponged rather than allocating per level. CompressSubtreeWide returns at
        // most 8 CVs, so this halves 8 -> 4 -> 2 and never runs more than twice.
        Span<uint> a = stackalloc uint[16 * 8];
        Span<uint> b = stackalloc uint[16 * 8];

        int numCvs = CompressSubtreeWide(input, key, chunkCounter, flags, a, interleaveFullBatches);

        bool inA = true;
        while (numCvs > 2)
        {
            if (numCvs <= 4)
            {
                // The last level yields exactly two CVs (one or two scalar parents, plus an odd
                // child): write them straight into the root's block instead of copying them there.
                CompressParents(inA ? a : b, numCvs, key, flags, parentBlock);
                return;
            }

            numCvs = inA
                ? CompressParents(a, numCvs, key, flags, b)
                : CompressParents(b, numCvs, key, flags, a);
            inA = !inA;
        }

        (inA ? a : b).Slice(0, 16).CopyTo(parentBlock);
    }

    /// <summary>
    /// Hashes a subtree and returns however many chaining values remain at its frontier, rather
    /// than collapsing to one. Keeping the frontier wide is what allows parents to be compressed
    /// in batches instead of individually.
    /// </summary>
    /// <returns>Number of CVs written to <paramref name="outCvs"/>; never more than 8.</returns>
    [SkipLocalsInit]
    private static int CompressSubtreeWide(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
        ulong chunkCounter, uint flags, Span<uint> outCvs, bool interleaveFullBatches = false)
    {
#if NET8_0_OR_GREATER
        if (HashManyAvx512.IsSupported)
        {
            if (input.Length == 16 * Blake3Constants.ChunkLen)
            {
                return CompressSubtree16(input, key, chunkCounter, flags, outCvs);
            }

            if (input.Length == 32 * Blake3Constants.ChunkLen
                || input.Length == 64 * Blake3Constants.ChunkLen
                || input.Length == 128 * Blake3Constants.ChunkLen)
            {
                return CompressSubtreeMulti16(input, key, chunkCounter, flags, outCvs);
            }

            // 12..15 chunks (the last may be partial) in one sixteen-lane pass instead of an
            // eight-chunk pass and a second one for the rest. The chunk CVs come out in the same
            // order, so the parent reduction below them is unchanged. Below twelve chunks the two
            // narrower passes measured faster (Zen 4, 2026-10-08: 9-10 chunks 2-4% slower this way,
            // 14-15 chunks 10% faster).
            if (input.Length > 11 * Blake3Constants.ChunkLen
                && input.Length < 16 * Blake3Constants.ChunkLen)
            {
                return CompressSubtreeRagged16(input, key, chunkCounter, flags, outCvs);
            }
        }
#endif
        // Floor of 2: with a scalar-only kernel the leaf case would return a single CV, and a
        // parent node needs two children.
        int degree = Math.Max(SimdDegree, 2);

        if (input.Length <= Blake3Constants.ChunkLen * degree)
        {
            return HashChunks(input, key, chunkCounter, flags, outCvs, interleaveFullBatches);
        }

        // BLAKE3 splits a subtree at the largest power-of-two chunk count strictly below the total,
        // so the left side is always a complete subtree and its CV is canonical.
        int leftLen = LeftSubtreeLength(input.Length);
        ulong rightCounter = chunkCounter + (ulong)(leftLen / Blake3Constants.ChunkLen);

        Span<uint> children = stackalloc uint[16 * 8];
        int leftN = CompressSubtreeWide(input.Slice(0, leftLen), key, chunkCounter, flags, children,
            interleaveFullBatches);
        int rightN = CompressSubtreeWide(input.Slice(leftLen), key, rightCounter, flags,
            children.Slice(leftN * 8), interleaveFullBatches);

        if (leftN == 1)
        {
            // Scalar kernel: one CV per side. Hand both up so the caller can form a parent.
            children.Slice(0, 16).CopyTo(outCvs);
            return 2;
        }

        return CompressParents(children, leftN + rightN, key, flags, outCvs);
    }

#if NET8_0_OR_GREATER
    /// <summary>
    /// A 16-chunk subtree in one AVX-512 call: its 16 chunk CVs, compressed into 8 parents --
    /// exactly what the two 8-chunk halves produce through the general path.
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int CompressSubtree16(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
        ulong chunkCounter, uint flags, Span<uint> outCvs)
    {
        Span<uint> children = stackalloc uint[16 * 8];
        HashManyAvx512.HashMany16(input, key, chunkCounter, flags, children);
        return CompressParents(children, 16, key, flags, outCvs);
    }

    /// <summary>
    /// Flat AVX-512 reduction for 32-, 64-, or 128-chunk power-of-two subtrees: hashes 16-chunk
    /// groups in a flat loop (preserving cross-group prefetching), reduces pairs 16-way with
    /// <see cref="HashManyAvx512.HashParents16"/> down to 16 CVs, and compresses the final 8
    /// parents into <paramref name="outCvs"/>.
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static int CompressSubtreeMulti16(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
        ulong chunkCounter, uint flags, Span<uint> outCvs)
    {
        const int chunkLen = Blake3Constants.ChunkLen;
        int chunks = input.Length / chunkLen;
        int groups = chunks / 16;
        Span<uint> cvsBuf = stackalloc uint[128 * 8];
        Span<uint> cvs = cvsBuf.Slice(0, chunks * 8);

        for (int g = 0; g < groups; g++)
        {
            // Pass the remaining tail so HashMany16 sees chunks.Length >= 32 KiB and prefetches
            // the opening blocks of group g + 1 while finishing group g.
            HashManyAvx512.HashMany16(input.Slice(g * 16 * chunkLen), key,
                chunkCounter + (ulong)(g * 16), flags, cvs.Slice(g * 128, 128));
        }

        uint parentFlags = flags | Blake3Constants.Parent;
        int numCvs = chunks;
        while (numCvs > 16)
        {
            int numParents = numCvs >> 1;
            for (int p = 0; p < numParents; p += 16)
            {
                HashManyAvx512.HashParents16(cvs.Slice(p * 16, 256), key, parentFlags,
                    cvs.Slice(p * 8, 128));
            }
            numCvs = numParents;
        }

        HashManyAvx2.HashParents8(cvs.Slice(0, 128), key, parentFlags, outCvs.Slice(0, 64));
        return 8;
    }
#endif

#if NET8_0_OR_GREATER
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int CompressSubtreeRagged16(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
        ulong chunkCounter, uint flags, Span<uint> outCvs)
    {
        Span<uint> children = stackalloc uint[16 * 8];
        HashManyAvx512.HashMany16Ragged(input, key, chunkCounter, flags, children);
        int chunks = (input.Length + Blake3Constants.ChunkLen - 1) / Blake3Constants.ChunkLen;
        return CompressParents(children, chunks, key, flags, outCvs);
    }
#endif

    /// <summary>
    /// Hashes the chunks of a leaf-sized subtree, using the widest kernel each remainder allows.
    /// The final chunk may be partial.
    /// </summary>
    [SkipLocalsInit]
    private static int HashChunks(ReadOnlySpan<byte> input, ReadOnlySpan<uint> key,
        ulong chunkCounter, uint flags, Span<uint> cvs, bool interleaveFullBatches = false)
    {
        const int chunkLen = Blake3Constants.ChunkLen;

        var remaining = input;
        ulong counter = chunkCounter;
        int n = 0;

#if NET10_0_OR_GREATER
        // SVE2: two interleaved 4-chunk batches (see HashManySve2.HashMany8).
        while (HashManySve2.IsSupported && remaining.Length >= chunkLen * 8)
        {
            HashManySve2.HashMany8(remaining.Slice(0, chunkLen * 8), key, counter, flags,
                cvs.Slice(n * 8, 64));
            remaining = remaining.Slice(chunkLen * 8);
            counter += 8;
            n += 8;
        }
#endif

        while (remaining.Length >= chunkLen * 8 && HashManyAvx2.IsSupported)
        {
            if (interleaveFullBatches)
                HashManyAvx2.HashManySerial(remaining, key, counter, flags,
                    cvs.Slice(n * 8, 64));
            else
                HashManyAvx2.HashMany(remaining, 8, key, counter, flags,
                    cvs.Slice(n * 8, 64));
            remaining = remaining.Slice(chunkLen * 8);
            counter += 8;
            n += 8;
        }

        // Whole chunks followed by a partial one: the partial chunk takes a spare lane of the
        // eight-way kernel instead of running afterwards. Five or more whole chunks use this
        // kernel anyway; four only pay for it when the partial chunk is long and AVX-512 VL is
        // present. Three lost 23-33% on Haswell against the pair kernel plus a serial chunk
        // (2026-10-08).
        if (HashManyAvx2.IsSupported && remaining.Length < chunkLen * 8 && remaining.Length % chunkLen != 0
            && (remaining.Length > chunkLen * 5
                || (HashManyAvx2.HasAvx512Vl && remaining.Length > chunkLen * 4 + 7 * Blake3Constants.BlockLen)))
        {
            int fullChunks = remaining.Length / chunkLen;
            HashManyAvx2.HashManyPartialTail(remaining, fullChunks, key, counter, flags,
                cvs.Slice(n * 8, 64));
            remaining = default;
            counter += (ulong)fullChunks + 1;
            n += fullChunks + 1;
        }

        if (HashManyAvx2.IsSupported && remaining.Length >= chunkLen * 5)
        {
            int fullChunks = remaining.Length / chunkLen;
            HashManyAvx2.HashManyPartial(remaining, fullChunks, key, counter, flags,
                cvs.Slice(n * 8, 64));
            remaining = remaining.Slice(fullChunks * chunkLen);
            counter += (ulong)fullChunks;
            n += fullChunks;
        }

        // Three whole chunks and a partial one, or two and a partial one of more than two
        // blocks: the partial chunk rides in the two-chain kernel instead of running afterwards.
        // Below three blocks the pair kernel plus the short serial tail is cheaper.
        if (HashFourAvx2.IsSupported && remaining.Length < chunkLen * 4
            && remaining.Length > chunkLen * 2 + 2 * Blake3Constants.BlockLen
            && remaining.Length % chunkLen != 0)
        {
            int fullChunks = remaining.Length / chunkLen;
            HashFourAvx2.HashFourPartial(remaining, fullChunks, key, counter, flags, cvs.Slice(n * 8, (fullChunks + 1) * 8));
            remaining = default;
            counter += (ulong)fullChunks + 1;
            n += fullChunks + 1;
        }

        // Three or four whole chunks: two interleaved latency-bound chains, ahead of the
        // 128-bit four-way kernel, which is throughput-equivalent but leaves the pipeline idle.
        if (HashFourAvx2.IsSupported && remaining.Length >= chunkLen * 3)
        {
            int fullChunks = Math.Min(4, remaining.Length / chunkLen);
            HashFourAvx2.HashFour(remaining, fullChunks, key, counter, flags, cvs.Slice(n * 8, fullChunks * 8));
            remaining = remaining.Slice(fullChunks * chunkLen);
            counter += (ulong)fullChunks;
            n += fullChunks;
        }

        while (remaining.Length >= chunkLen * 4
               && (HashManyNeon.IsSupported || HashManySse41.IsSupported))
        {
            var batch = remaining.Slice(0, chunkLen * 4);
            var into = cvs.Slice(n * 8, 32);

            if (HashManyNeon.IsSupported)
                HashManyNeon.HashMany(batch, 4, key, counter, flags, into);
            else
                HashManySse41.HashMany(batch, 4, key, counter, flags, into);

            remaining = remaining.Slice(chunkLen * 4);
            counter += 4;
            n += 4;
        }

#if NET10_0_OR_GREATER
#pragma warning disable SYSLIB5003
        if (System.Runtime.Intrinsics.Arm.Sve2.IsSupported
            && remaining.Length >= 3 * chunkLen + 512 && remaining.Length < 4 * chunkLen)
#pragma warning restore SYSLIB5003
        {
            HashManySve2.HashThreeWithPartial(remaining, key, counter, flags, cvs.Slice(n * 8, 32));
            remaining = default;
            counter += 4;
            n += 4;
        }
#endif

        // Two or three whole chunks and a partial one on ARM (not SVE2): the partial chunk takes
        // a lane of the 4-way NEON kernel instead of running on the scalar path afterwards. With
        // two whole chunks a lane is wasted, so the partial chunk must be long enough to pay.
        if (HashManyNeon.IsSupportedWithoutSve2 && !ArmTuning.UseScalarNeonTails && remaining.Length < chunkLen * 4
            && remaining.Length % chunkLen != 0
            && remaining.Length > chunkLen * 2 + 6 * Blake3Constants.BlockLen)
        {
            int fullChunks = remaining.Length / chunkLen;
            HashManyNeon.HashManyPartialTail(remaining, fullChunks, key, counter, flags,
                cvs.Slice(n * 8, (fullChunks + 1) * 8));
            remaining = default;
            counter += (ulong)fullChunks + 1;
            n += fullChunks + 1;
        }

        // Exactly three whole chunks on ARM: the 4-way NEON kernel with the spare lane pointed at
        // chunk zero. Three is the only remainder worth padding, because the kernel always pays
        // for four lanes: with the 2026-09-25 kernel three chunks take 0.78 of the scalar time on
        // Cortex-A73 and 0.67 on Neoverse-V1, while two would still lose on the A73 (~1.18x).
        if (HashManyNeon.IsSupported && !ArmTuning.UseScalarNeonTails && remaining.Length >= chunkLen * 3)
        {
            HashManyNeon.HashManyPartial(remaining, 3, key, counter, flags,
                cvs.Slice(n * 8, 24));
            remaining = remaining.Slice(3 * chunkLen);
            counter += 3;
            n += 3;
        }

        if (HashTwoAvx2.IsSupported && remaining.Length >= chunkLen * 2)
        {
            HashTwoAvx2.HashTwo(remaining, key, counter, flags, cvs.Slice(n * 8, 16));
            remaining = remaining.Slice(chunkLen * 2);
            counter += 2;
            n += 2;
        }

        // One whole chunk and a partial one (the pair above leaves less than two chunks): the
        // partial chunk rides in the pair kernel's spare lane instead of running afterwards.
        if (HashTwoAvx2.IsSupported && remaining.Length > chunkLen)
        {
            HashTwoAvx2.HashOneAndPartial(remaining, key, counter, flags, cvs.Slice(n * 8, 16));
            remaining = default;
            counter += 2;
            n += 2;
        }

#if NET10_0_OR_GREATER
        // With SVE2 two chunks are worth padding too: the XAR kernel does four chunks in 0.75 of
        // the scalar time for two (Graviton4, 2026-09-23). Kept as a separate block after
        // the others: a variable count in the NEON block, or this block placed next to it, changed
        // the x86 and Cortex-A73 code for this method.
        if (HashManySve2.IsSupported && remaining.Length >= chunkLen * 2)
        {
            HashManyNeon.HashManyPartial(remaining, 2, key, counter, flags,
                cvs.Slice(n * 8, 16));
            remaining = remaining.Slice(2 * chunkLen);
            counter += 2;
            n += 2;
        }
#endif

        while (remaining.Length > 0)
        {
            int take = Math.Min(chunkLen, remaining.Length);
            HashChunkCv(key, remaining.Slice(0, take), counter, flags, cvs.Slice(n * 8, 8));
            remaining = remaining.Slice(take);
            counter++;
            n++;
        }

        return n;
    }

    /// <summary>
    /// Chaining value of one chunk of any length from 1 to 1024 bytes. Unlike
    /// <see cref="Blake3Core.HashChunkCv"/> this tolerates a partial final block.
    /// </summary>
    [SkipLocalsInit]
    private static void HashChunkCv(ReadOnlySpan<uint> key, ReadOnlySpan<byte> chunk,
        ulong chunkCounter, uint flags, Span<uint> cv)
    {
        if (CompressSse41.IsSupported)
        {
            CompressSse41.HashChunkCv(key, chunk, chunkCounter, flags, cv);
            return;
        }

        if (BitConverter.IsLittleEndian)
        {
            CompressScalar.HashChunk(key, chunkCounter, flags, false, chunk, cv);
            return;
        }

        key[..8].CopyTo(cv);

        int pos = 0;
        int blocksCompressed = 0;

        while (pos + Blake3Constants.BlockLen < chunk.Length)
        {
            ReadOnlySpan<uint> blockWords =
                MemoryMarshal.Cast<byte, uint>(chunk.Slice(pos, Blake3Constants.BlockLen));
            uint blockFlags = flags | (blocksCompressed == 0 ? Blake3Constants.ChunkStart : 0u);
            Blake3Core.CompressCv(cv, blockWords, chunkCounter, Blake3Constants.BlockLen, blockFlags, cv);
            pos += Blake3Constants.BlockLen;
            blocksCompressed++;
        }

        Span<byte> lastBlock = stackalloc byte[Blake3Constants.BlockLen];
        lastBlock.Clear();
        int lastLen = chunk.Length - pos;
        chunk.Slice(pos, lastLen).CopyTo(lastBlock);

        uint lastFlags = flags | Blake3Constants.ChunkEnd
                         | (blocksCompressed == 0 ? Blake3Constants.ChunkStart : 0u);
        Blake3Core.CompressCv(cv, MemoryMarshal.Cast<byte, uint>(lastBlock), chunkCounter,
            (uint)lastLen, lastFlags, cv);
    }

    /// <summary>
    /// Compresses a level of the tree, 8 parents per kernel call where possible. An odd child is
    /// carried up unchanged, as the reference implementation does.
    /// </summary>
    private static int CompressParents(ReadOnlySpan<uint> children, int numChildren,
        ReadOnlySpan<uint> key, uint flags, Span<uint> outCvs)
    {
        uint parentFlags = flags | Blake3Constants.Parent;
        int numParents = numChildren / 2;
        int p = 0;

        if (HashManyAvx2.IsSupported)
        {
            for (; p + 8 <= numParents; p += 8)
            {
                HashManyAvx2.HashParents8(children.Slice(p * 16, 128), key, parentFlags,
                    outCvs.Slice(p * 8, 64));
            }

            // A tail of 3..7 parents still goes through the 8-way kernel, computing lanes we then
            // ignore. One vector compression beats three or more scalar ones even with the waste,
            // and this is the common case: at 8 KB the tree has 8 children, so four parents, which
            // previously fell through to scalar and cost more than the chunk hashing it followed.
            //
            // Safe without staging because every caller's CV buffer holds 16 CVs (128 words) and a
            // tail can only occur at p == 0, since numParents never exceeds 8 here.
            if (numParents - p >= 3 && children.Length >= 128 && outCvs.Length >= 64)
            {
                HashManyAvx2.HashParents8(children.Slice(p * 16, 128), key, parentFlags,
                    outCvs.Slice(p * 8, 64));
                p = numParents;
            }
        }
        else if (HashManyNeon.IsSupported)
        {
            for (; p + 4 <= numParents; p += 4)
            {
                HashManyNeon.HashParents4(children.Slice(p * 16, 64), key, parentFlags,
                    outCvs.Slice(p * 8, 32));
            }

#if NET10_0_OR_GREATER
#pragma warning disable SYSLIB5003
            if (System.Runtime.Intrinsics.Arm.Sve2.IsSupported && numParents - p == 3)
#pragma warning restore SYSLIB5003
            {
                HashManySve2.HashParentsPartial(children.Slice(p * 16, 3 * 16),
                    3, key, parentFlags, outCvs.Slice(p * 8, 3 * 8));
                p = numParents;
            }
#endif
        }

        if (HashTwoAvx2.IsSupported && numParents - p == 2)
        {
            HashTwoAvx2.HashParents2(children.Slice(p * 16, 32), key, parentFlags,
                outCvs.Slice(p * 8, 16));
            p = numParents;
        }

        for (; p < numParents; p++)
        {
            Blake3Core.CompressCv(key, children.Slice(p * 16, 16), 0, Blake3Constants.BlockLen,
                parentFlags, outCvs.Slice(p * 8, 8));
        }

        if ((numChildren & 1) != 0)
        {
            children.Slice(numParents * 16, 8).CopyTo(outCvs.Slice(numParents * 8, 8));
            return numParents + 1;
        }

        return numParents;
    }

    /// <summary>
    /// Length of the left subtree: the largest power-of-two number of chunks strictly less than
    /// the input's chunk count, in bytes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int LeftSubtreeLength(int inputLength)
    {
        // -1 so an exact power-of-two chunk count splits in half rather than putting everything left.
        int fullChunks = (inputLength - 1) / Blake3Constants.ChunkLen;
        return RoundDownToPowerOfTwo(fullChunks) * Blake3Constants.ChunkLen;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int RoundDownToPowerOfTwo(int value)
    {
        int result = 1;
        while (result <= value >> 1)
        {
            result <<= 1;
        }
        return result;
    }

    /// <summary>Unkeyed one-shot root for four chunks, allowing a partial final chunk.</summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    internal static void HashFourChunkRoot32(ReadOnlySpan<byte> input, Span<byte> output)
    {
        Span<uint> children = stackalloc uint[32];
        Span<uint> parents = stackalloc uint[16];
        HashChunks(input, Blake3Constants.IV, 0, 0, children, interleaveFullBatches: true);
        HashTwoAvx2.HashParents2(children, Blake3Constants.IV, Blake3Constants.Parent, parents);
        Blake3Core.CompressCv(Blake3Constants.IV, parents, 0, Blake3Constants.BlockLen,
            Blake3Constants.Parent | Blake3Constants.Root, MemoryMarshal.Cast<byte, uint>(output));
    }
}

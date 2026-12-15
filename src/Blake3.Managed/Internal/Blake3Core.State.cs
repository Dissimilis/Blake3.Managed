using System.Buffers.Binary;
using System.Numerics;
using System.Security.Cryptography;
using static Blake3.Managed.Internal.Blake3Constants;

namespace Blake3.Managed.Internal;

internal static partial class Blake3Core
{
    // A zero piece size identifies a whole-input hasher. Unknown total length is -1.
    internal readonly record struct StateScope(int PieceIndex, long PieceSize, long TotalLength);

    internal partial struct ChunkState
    {
        internal ReadOnlySpan<byte> BufferedBytes => BlockSpan[.._blockLen];
        internal ReadOnlySpan<uint> CompressedCv => _blocksCompressed == 0 ? default : CvSpan;
    }

    internal partial struct HasherState
    {
        // V1, little endian. Header: magic, version, mode, pending level + 1 (0 if none),
        // stack depth, relative byte count, piece index, piece size, total length.
        // Payload: stack CVs, optional pending CV, optional compressed chunk CV, buffered
        // bytes. A 32-byte check covers the entire header and payload. The initial chunk
        // CV is the key itself, so it must always be reconstructed from the receiver.
        private const int HeaderSize = 36;
        private const int CheckSize = OutLen;
        internal const int MaxStateSize = HeaderSize + MaxDepth * OutLen + OutLen + BlockLen + CheckSize;

        internal long Length
        {
            get
            {
                ulong chunks = _chunkState.ChunkCounter - _chunkBase;
                return checked((long)chunks * ChunkLen + _chunkState.Len);
            }
        }

        private int StateSize => HeaderSize + (_cvStackLen + (_hasPendingCv ? 1 : 0)) * OutLen
            + _chunkState.CompressedCv.Length * sizeof(uint) + _chunkState.BufferedBytes.Length + CheckSize;

        internal byte[] SaveState(StateScope scope)
        {
            var bytes = new byte[StateSize];
            SaveState(bytes, scope);
            return bytes;
        }

        internal int SaveState(Span<byte> destination, StateScope scope)
        {
            int size = StateSize;
            if (destination.Length < size)
                throw new ArgumentException("Destination is too short for the saved state.", nameof(destination));

            long length = Length;
            Span<byte> body = destination[..(size - CheckSize)];
            "B3MS"u8.CopyTo(body);
            body[4] = 1;
            body[5] = (byte)_flags;
            body[6] = _hasPendingCv ? (byte)(_pendingShift + 1) : (byte)0;
            body[7] = _cvStackLen;
            BinaryPrimitives.WriteInt64LittleEndian(body[8..], length);
            BinaryPrimitives.WriteInt32LittleEndian(body[16..], scope.PieceIndex);
            BinaryPrimitives.WriteInt64LittleEndian(body[20..], scope.PieceSize);
            BinaryPrimitives.WriteInt64LittleEndian(body[28..], scope.TotalLength);

            int slots = _cvStackLen + (_hasPendingCv ? 1 : 0);
            WriteWords(CvStackSpan[..(slots * 8)], body[HeaderSize..]);
            WriteWords(_chunkState.CompressedCv, body[(HeaderSize + slots * OutLen)..]);
            var buffered = _chunkState.BufferedBytes;
            buffered.CopyTo(body[^buffered.Length..]);
            ComputeCheck(body, destination[body.Length..size]);
            return size;
        }

        internal bool TryRestoreState(ReadOnlySpan<byte> state, StateScope scope, long limit)
        {
            if (state.Length < HeaderSize + CheckSize || state.Length > MaxStateSize
                || !state[..4].SequenceEqual("B3MS"u8) || state[4] != 1 || state[5] != _flags
                || BinaryPrimitives.ReadInt32LittleEndian(state[16..]) != scope.PieceIndex
                || BinaryPrimitives.ReadInt64LittleEndian(state[20..]) != scope.PieceSize
                || BinaryPrimitives.ReadInt64LittleEndian(state[28..]) != scope.TotalLength)
                return false;

            long length = BinaryPrimitives.ReadInt64LittleEndian(state[8..]);
            if (length < 0 || length > limit) return false;

            // Normally the last block (even if full) is buffered. SIMD and parallel
            // updates can instead defer a complete right subtree with an empty chunk.
            // In that case the stack covers only the chunks to its left.
            int pending = state[6];
            int chunkBytes = length == 0 || pending != 0 ? 0 : (int)((length - 1) % ChunkLen) + 1;
            ulong chunks = (ulong)(length - chunkBytes) / ChunkLen;
            ulong stacked = chunks;
            if (pending != 0)
            {
                if (pending > MaxDepth || length % ChunkLen != 0) return false;
                ulong width = 1UL << (pending - 1);
                if (chunks <= width || chunks % width != 0) return false;
                stacked -= width;
            }

            int depth = BitOperations.PopCount(stacked);
            int slots = depth + (pending != 0 ? 1 : 0);
            if (state[7] != depth || slots > MaxDepth) return false;

            int blocks = chunkBytes == 0 ? 0 : (chunkBytes - 1) / BlockLen;
            int buffered = chunkBytes - blocks * BlockLen;
            int cvBytes = (slots + (blocks > 0 ? 1 : 0)) * OutLen;
            var body = state[..^CheckSize];
            if (body.Length != HeaderSize + cvBytes + buffered) return false;

            Span<byte> check = stackalloc byte[CheckSize];
            ComputeCheck(body, check);
            if (!CryptographicOperations.FixedTimeEquals(check, state[^CheckSize..])) return false;

            // All validation precedes mutation. Clear the old stack before moving the
            // counter backwards, since Dispose uses the counter to bound its wipe.
            ClearUsedCvStack();
            _cvStackLen = (byte)depth;
            _hasPendingCv = pending != 0;
            _pendingShift = (byte)Math.Max(0, pending - 1);
            var payload = body[HeaderSize..];
            for (int i = 0; i < slots; i++)
                WordsFromLeBytes(payload[(i * OutLen)..], CvStackSpan[(i * 8)..]);

            _chunkState = new ChunkState(KeySpan, _chunkBase + chunks, _flags);
            if (blocks > 0)
            {
                Span<uint> cv = stackalloc uint[8];
                WordsFromLeBytes(payload[(slots * OutLen)..], cv);
                _chunkState.SetPrefix(cv, blocks, payload[cvBytes..]);
            }
            else
            {
                _chunkState.Update(payload[cvBytes..]);
            }
            return true;
        }

        private static void WriteWords(ReadOnlySpan<uint> words, Span<byte> destination)
        {
            for (int i = 0; i < words.Length; i++)
                BinaryPrimitives.WriteUInt32LittleEndian(destination[(i * sizeof(uint))..], words[i]);
        }

        private void ComputeCheck(ReadOnlySpan<byte> body, Span<byte> check)
        {
            if (_flags == 0)
            {
                Hasher.Hash(body, check);
                return;
            }

            // Bind the checkpoint to the configured key without exposing it or using
            // the application's normal keyed digest as a checkpoint tag.
            Span<byte> key = stackalloc byte[KeyLen];
            try
            {
                WriteWords(KeySpan, key);
                using var kdf = Hasher.NewDeriveKey("Blake3.Managed checkpoint v1"u8);
                kdf.Update(key);
                kdf.Finalize(key);
                using var mac = Hasher.NewKeyed(key);
                mac.Update(body);
                mac.Finalize(check);
            }
            finally
            {
                CryptographicOperations.ZeroMemory(key);
            }
        }
    }
}

namespace ChessEval.Training;

/// <summary>Fixed-memory, probabilistic duplicate detector. Positive results may include false positives.</summary>
internal sealed class DuplicateBloomFilter
{
    private readonly byte[] _bits;
    private readonly ulong _mask;
    private readonly int _hashCount;
    private long _insertions;

    public DuplicateBloomFilter(int bitCountPower = 30, int hashCount = 7)
    {
        if (bitCountPower is < 10 or > 33) throw new ArgumentOutOfRangeException(nameof(bitCountPower));
        if (hashCount is < 1 or > 16) throw new ArgumentOutOfRangeException(nameof(hashCount));
        var byteCount = 1L << (bitCountPower - 3);
        if (byteCount > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(bitCountPower));
        _bits = new byte[(int)byteCount];
        _mask = (1UL << bitCountPower) - 1;
        _hashCount = hashCount;
    }

    public long Insertions => _insertions;

    public bool MightContainThenAdd(string value)
    {
        var first = 14695981039346656037UL;
        foreach (var character in value)
        {
            first ^= character;
            first *= 1099511628211UL;
        }
        var second = Mix(first ^ 0x9E3779B97F4A7C15UL) | 1UL;
        var maybePresent = true;
        for (var i = 0; i < _hashCount; i++)
        {
            var bit = (first + (ulong)i * second) & _mask;
            var index = (int)(bit >> 3);
            var flag = (byte)(1 << (int)(bit & 7));
            if ((_bits[index] & flag) == 0) maybePresent = false;
            _bits[index] |= flag;
        }
        _insertions++;
        return maybePresent;
    }

    public double EstimatedFalsePositiveRate
    {
        get
        {
            var bitCount = (double)_bits.Length * 8;
            return Math.Pow(1 - Math.Exp(-_hashCount * (double)_insertions / bitCount), _hashCount);
        }
    }

    private static ulong Mix(ulong value)
    {
        value ^= value >> 30;
        value *= 0xBF58476D1CE4E5B9UL;
        value ^= value >> 27;
        value *= 0x94D049BB133111EBUL;
        return value ^ (value >> 31);
    }
}

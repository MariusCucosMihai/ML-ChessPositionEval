namespace ChessEval.Training;

public enum DatasetPartition
{
    Training,
    Validation,
    Test
}

public static class DatasetPartitioner
{
    public const int DefaultSampleDivisor = 1;
    private const ulong SplitSalt = 0xD6E8FEB86659FD93UL;
    private const ulong SampleSalt = 0xA0761D6478BD642FUL;

    public static DatasetPartition GetPartition(long sourceRowIndex, int seed)
    {
        var bucket = Hash(sourceRowIndex, seed, SplitSalt) % 10;
        return bucket < 8 ? DatasetPartition.Training
            : bucket == 8 ? DatasetPartition.Validation
            : DatasetPartition.Test;
    }

    public static ulong GetTrainingPriority(long sourceRowIndex, int seed) =>
        Hash(sourceRowIndex, seed, SampleSalt);

    public static ulong GetPriorityCutoff(long populationCount, long requestedCount)
    {
        if (populationCount < 0) throw new ArgumentOutOfRangeException(nameof(populationCount));
        if (requestedCount < 0 || requestedCount > populationCount)
            throw new ArgumentOutOfRangeException(nameof(requestedCount));
        if (requestedCount == populationCount) return ulong.MaxValue;
        if (requestedCount == 0) return 0;
        var exclusiveUpperBound = (((UInt128)ulong.MaxValue + 1) * (ulong)requestedCount) / (ulong)populationCount;
        return (ulong)(exclusiveUpperBound - 1);
    }

    public static bool IsIncludedInSample(ulong priority, ulong cutoff, bool includeCutoff = true) =>
        includeCutoff ? priority <= cutoff : priority < cutoff;

    private static ulong Hash(long index, int seed, ulong salt)
    {
        var value = unchecked((ulong)index + (ulong)(uint)seed * 0x9E3779B97F4A7C15UL + salt);
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBUL;
        return value ^ (value >> 31);
    }
}

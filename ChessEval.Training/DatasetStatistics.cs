namespace ChessEval.Training;

public sealed class DatasetStatistics
{
    private readonly int[] _reservoir;
    private readonly Random _random;
    private long _sampleSeen;
    private double _mean;
    private double _m2;

    public DatasetStatistics(int percentileSampleCapacity = 100_000, int randomSeed = 42)
    {
        if (percentileSampleCapacity <= 0) throw new ArgumentOutOfRangeException(nameof(percentileSampleCapacity));
        _reservoir = new int[percentileSampleCapacity];
        _random = new Random(randomSeed);
    }

    public long NumericCount { get; private set; }
    public int? Minimum { get; private set; }
    public int? Maximum { get; private set; }
    public long ExtremeCount { get; private set; }
    public long PositiveCount { get; private set; }
    public long NegativeCount { get; private set; }
    public double Mean => _mean;
    public double StandardDeviation => NumericCount == 0 ? 0 : Math.Sqrt(_m2 / NumericCount);
    public IReadOnlyDictionary<string, long> Buckets => _buckets;
    public int PercentileSampleCount => (int)Math.Min(_sampleSeen, _reservoir.Length);

    private readonly Dictionary<string, long> _buckets = new()
    {
        ["<= -1000"] = 0, ["-999 .. -500"] = 0, ["-499 .. -100"] = 0,
        ["-99 .. -1"] = 0, ["0"] = 0, ["1 .. 99"] = 0,
        ["100 .. 499"] = 0, ["500 .. 999"] = 0, [">= 1000"] = 0
    };

    public void Add(int value)
    {
        NumericCount++;
        if (value > 0) PositiveCount++;
        else if (value < 0) NegativeCount++;
        Minimum = Minimum is null ? value : Math.Min(Minimum.Value, value);
        Maximum = Maximum is null ? value : Math.Max(Maximum.Value, value);
        if (Math.Abs((long)value) >= 1000) ExtremeCount++;
        var delta = value - _mean;
        _mean += delta / NumericCount;
        _m2 += delta * (value - _mean);
        var bucket = value switch
        {
            <= -1000 => "<= -1000", <= -500 => "-999 .. -500", <= -100 => "-499 .. -100",
            < 0 => "-99 .. -1", 0 => "0", < 100 => "1 .. 99", < 500 => "100 .. 499",
            < 1000 => "500 .. 999", _ => ">= 1000"
        };
        _buckets[bucket]++;

        _sampleSeen++;
        if (_sampleSeen <= _reservoir.Length) _reservoir[(int)_sampleSeen - 1] = value;
        else
        {
            var replacement = _random.NextInt64(_sampleSeen);
            if (replacement < _reservoir.Length) _reservoir[(int)replacement] = value;
        }
    }

    public double? ApproximatePercentile(double percentile)
    {
        if (percentile is < 0 or > 100) throw new ArgumentOutOfRangeException(nameof(percentile));
        var length = PercentileSampleCount;
        if (length == 0) return null;
        var sorted = _reservoir.AsSpan(0, length).ToArray();
        Array.Sort(sorted);
        var rank = percentile / 100 * (length - 1);
        var lower = (int)Math.Floor(rank);
        var upper = (int)Math.Ceiling(rank);
        return sorted[lower] + (sorted[upper] - (double)sorted[lower]) * (rank - lower);
    }
}

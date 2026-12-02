using ChessEval.Core;

namespace ChessEval.Training;

public readonly record struct DatasetProgress(long Rows, long BytesRead, long FileBytes);

public sealed class DatasetInspectionResult
{
    public long RowsRead { get; internal set; }
    public long InvalidRows { get; internal set; }
    public long InvalidCsvRows { get; internal set; }
    public long InvalidLabels { get; internal set; }
    public long ValidFens { get; internal set; }
    public long InvalidFens { get; internal set; }
    public long PositionsMissingAtLeastOneKing { get; internal set; }
    public long PositionsMissingBothKings { get; internal set; }
    public long WhiteToMove { get; internal set; }
    public long BlackToMove { get; internal set; }
    public long EnPassantPresent { get; internal set; }
    public long EnPassantAbsent { get; internal set; }
    public long PawnsOnBackRank { get; internal set; }
    public IReadOnlyDictionary<string, long> CastlingDistribution => _castlingDistribution;
    public DatasetStatistics Centipawns { get; }
    public DatasetStatistics WhiteToMoveCentipawns { get; }
    public DatasetStatistics BlackToMoveCentipawns { get; }
    public long MateCount { get; internal set; }
    public long PositiveMates { get; internal set; }
    public long NegativeMates { get; internal set; }
    public long ZeroMates { get; internal set; }
    public long? MinimumMateDistance { get; internal set; }
    public long? MaximumMateDistance { get; internal set; }
    public IReadOnlyDictionary<string, long> MateDistanceDistribution => _mateDistanceDistribution;
    public long ProbableDuplicateFens { get; internal set; }
    public double BloomEstimatedFalsePositiveRate { get; internal set; }
    public List<string> InvalidExamples { get; } = [];
    public List<string> ExtremeExamples { get; } = [];
    public List<string> MateExamples { get; } = [];
    public List<string> MateZeroExamples { get; } = [];
    public List<string> ExtremeMateExamples { get; } = [];

    private readonly Dictionary<string, long> _castlingDistribution = new(StringComparer.Ordinal);
    private readonly Dictionary<string, long> _mateDistanceDistribution = new()
    {
        ["0"] = 0, ["1-3"] = 0, ["4-7"] = 0, ["8-15"] = 0, ["16-31"] = 0, ["32+"] = 0
    };

    internal DatasetInspectionResult(int percentileSampleCapacity, int randomSeed)
    {
        Centipawns = new DatasetStatistics(percentileSampleCapacity, randomSeed);
        WhiteToMoveCentipawns = new DatasetStatistics(percentileSampleCapacity, randomSeed);
        BlackToMoveCentipawns = new DatasetStatistics(percentileSampleCapacity, randomSeed);
        foreach (var right in new[] { "-", "K", "Q", "k", "q", "KQ", "Kk", "Kq", "Qk", "Qq", "kq", "KQk", "KQq", "Kkq", "Qkq", "KQkq" })
            _castlingDistribution[right] = 0;
    }

    internal void AddCastling(string rights) => _castlingDistribution[rights]++;

    internal void AddMate(int mate)
    {
        MateCount++;
        var distance = Math.Abs((long)mate);
        if (mate > 0) PositiveMates++;
        else if (mate < 0) NegativeMates++;
        else ZeroMates++;
        if (distance > 0)
        {
            MinimumMateDistance = MinimumMateDistance is null ? distance : Math.Min(MinimumMateDistance.Value, distance);
            MaximumMateDistance = MaximumMateDistance is null ? distance : Math.Max(MaximumMateDistance.Value, distance);
        }
        _mateDistanceDistribution[distance switch
        {
            0 => "0", <= 3 => "1-3", <= 7 => "4-7", <= 15 => "8-15", <= 31 => "16-31", _ => "32+"
        }]++;
    }
}

public static class DatasetInspector
{
    private const int DefaultSampleCapacity = 100_000;
    private const int ExampleLimit = 5;

    /// <param name="maxRows">Null scans to EOF. A finite value limits data rows, excluding the header.</param>
    public static DatasetInspectionResult Inspect(string path, long? maxRows = 100_000,
        int percentileSampleCapacity = DefaultSampleCapacity, int randomSeed = 42,
        Action<DatasetProgress>? progress = null, CancellationToken cancellationToken = default,
        int duplicateFilterPower = 30)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (!File.Exists(path)) throw new FileNotFoundException($"Dataset non trovato: {path}", path);
        if (maxRows < 0) throw new ArgumentOutOfRangeException(nameof(maxRows));

        var info = new FileInfo(path);
        var result = new DatasetInspectionResult(percentileSampleCapacity, randomSeed);
        // 2^30 bits / 7 hashes uses 128 MiB and has an estimated FPR below 0.1% at ~16M entries.
        var duplicateFilter = new DuplicateBloomFilter(duplicateFilterPower);
        using var reader = DatasetReader.Open(path);
        string? line;
        while ((!maxRows.HasValue || result.RowsRead < maxRows.Value) && (line = reader.ReadLine()) is not null)
        {
            cancellationToken.ThrowIfCancellationRequested();
            result.RowsRead++;
            var invalid = false;
            if (!DatasetReader.TryParseRow(line, out var row))
            {
                result.InvalidCsvRows++;
                invalid = true;
                AddExample(result.InvalidExamples, line);
            }
            else
            {
                var labelIsValid = EvaluationParser.TryParse(row.Evaluation, out var label);
                if (!labelIsValid)
                {
                    result.InvalidLabels++;
                    invalid = true;
                    AddExample(result.InvalidExamples, $"Etichetta '{row.Evaluation}' | {row.Fen}");
                }
                else if (label.Kind == EvaluationKind.Centipawn)
                {
                    result.Centipawns.Add(label.Value);
                    if (Math.Abs((long)label.Value) >= 1000)
                        AddExample(result.ExtremeExamples, $"{label.Value} CP | {row.Fen}");
                }
                else
                {
                    result.AddMate(label.Value);
                    if (result.MateExamples.Count < ExampleLimit) result.MateExamples.Add($"{row.Evaluation} | {row.Fen}");
                    if (label.Kind == EvaluationKind.MateZero) AddExample(result.MateZeroExamples, $"{row.Evaluation} | {row.Fen}");
                    if (Math.Abs((long)label.Value) >= 32) AddExample(result.ExtremeMateExamples, $"{row.Evaluation} | {row.Fen}");
                }

                try
                {
                    var position = FenParser.Parse(row.Fen);
                    result.ValidFens++;
                    if (duplicateFilter.MightContainThenAdd(row.Fen)) result.ProbableDuplicateFens++;
                    if (position.SideToMove == PieceColor.White) result.WhiteToMove++; else result.BlackToMove++;
                    if (labelIsValid && label.Kind == EvaluationKind.Centipawn)
                    {
                        if (position.SideToMove == PieceColor.White) result.WhiteToMoveCentipawns.Add(label.Value);
                        else result.BlackToMoveCentipawns.Add(label.Value);
                    }
                    if (position.EnPassantSquare.HasValue) result.EnPassantPresent++; else result.EnPassantAbsent++;
                    result.AddCastling(ToCastlingString(position.CastlingRights));
                    var whiteKing = false;
                    var blackKing = false;
                    var backRankPawn = false;
                    for (var square = 0; square < 64; square++)
                    {
                        var piece = position.GetPieceAt(square);
                        if (piece?.Type == PieceType.King)
                        {
                            if (piece.Color == PieceColor.White) whiteKing = true; else blackKing = true;
                        }
                        if (piece?.Type == PieceType.Pawn && square / 8 is 0 or 7) backRankPawn = true;
                    }
                    if (!whiteKing || !blackKing) result.PositionsMissingAtLeastOneKing++;
                    if (!whiteKing && !blackKing) result.PositionsMissingBothKings++;
                    if (backRankPawn) result.PawnsOnBackRank++;
                }
                catch (FormatException)
                {
                    result.InvalidFens++;
                    invalid = true;
                    AddExample(result.InvalidExamples, $"FEN non valida | {row.Fen} | {row.Evaluation}");
                }
            }
            if (invalid) result.InvalidRows++;
            if (result.RowsRead % 1_000_000 == 0)
                progress?.Invoke(new DatasetProgress(result.RowsRead, reader.BaseStream.Position, info.Length));
        }
        result.BloomEstimatedFalsePositiveRate = duplicateFilter.EstimatedFalsePositiveRate;
        progress?.Invoke(new DatasetProgress(result.RowsRead, reader.BaseStream.Position, info.Length));
        return result;
    }

    private static void AddExample(List<string> examples, string example)
    {
        if (examples.Count < ExampleLimit) examples.Add(example);
    }

    private static string ToCastlingString(CastlingRights rights)
    {
        if (rights == CastlingRights.None) return "-";
        var value = "";
        if (rights.HasFlag(CastlingRights.WhiteKingSide)) value += "K";
        if (rights.HasFlag(CastlingRights.WhiteQueenSide)) value += "Q";
        if (rights.HasFlag(CastlingRights.BlackKingSide)) value += "k";
        if (rights.HasFlag(CastlingRights.BlackQueenSide)) value += "q";
        return value;
    }
}

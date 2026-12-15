using ChessEval.Training;
using Xunit;

namespace ChessEval.Core.Tests;

public class DatasetAnalysisTests
{
    [Theory]
    [InlineData("-150", EvaluationKind.Centipawn, -150)]
    [InlineData("+45", EvaluationKind.Centipawn, 45)]
    [InlineData("0", EvaluationKind.Centipawn, 0)]
    [InlineData("#+6", EvaluationKind.MatePositive, 6)]
    [InlineData("#-19", EvaluationKind.MateNegative, -19)]
    [InlineData("#+0", EvaluationKind.MateZero, 0)]
    public void ParsesEvaluationLabels(string text, EvaluationKind kind, int value)
    {
        Assert.True(EvaluationParser.TryParse(text, out var label));
        Assert.Equal(kind, label.Kind);
        Assert.Equal(value, label.Value);
    }

    [Theory]
    [InlineData("")]
    [InlineData("#")]
    [InlineData("#x")]
    [InlineData("++5")]
    [InlineData("2147483648")]
    [InlineData("#-2147483649")]
    public void RejectsInvalidEvaluationLabels(string text) => Assert.False(EvaluationParser.TryParse(text, out _));

    [Fact]
    public void CsvReaderSplitsAtFirstCommaAndRejectsMalformedRows()
    {
        const string fen = "8/8/8/8/8/8/8/8 w - - 0 1";
        Assert.True(DatasetReader.TryParseRow($"{fen},#+5", out var row));
        Assert.Equal(fen, row.Fen);
        Assert.Equal("#+5", row.Evaluation);
        Assert.True(DatasetReader.TryParseRow($"{fen},-25,e2e4", out row));
        Assert.Equal("-25", row.Evaluation);
        Assert.False(DatasetReader.TryParseRow("no comma", out _));
        Assert.False(DatasetReader.TryParseRow($"{fen},", out _));
    }

    [Fact]
    public void StatisticsCalculateExactMomentsBucketsAndApproximateQuantiles()
    {
        var stats = new DatasetStatistics(percentileSampleCapacity: 10);
        foreach (var value in new[] { -1000, -100, 0, 100, 1000 }) stats.Add(value);
        Assert.Equal(-1000, stats.Minimum);
        Assert.Equal(1000, stats.Maximum);
        Assert.Equal(0, stats.Mean, 12);
        Assert.Equal(2, stats.ExtremeCount);
        Assert.Equal(0, stats.ApproximatePercentile(50));
        Assert.Equal(1L, stats.Buckets["100 .. 499"]);
        Assert.Equal(1L, stats.Buckets[">= 1000"]);
        Assert.Equal(Math.Sqrt(404000), stats.StandardDeviation, 6);
    }

    [Fact]
    public void HandlesMinimumIntegerAsAnExtremeWithoutOverflow()
    {
        var stats = new DatasetStatistics(percentileSampleCapacity: 2);
        stats.Add(int.MinValue);
        Assert.Equal(1, stats.ExtremeCount);
        Assert.Equal(int.MinValue, stats.Minimum);
    }

    [Fact]
    public void InspectorCountsInvalidFenLabelsMateAndDuplicateCandidates()
    {
        var path = Path.Combine(Path.GetTempPath(), $"chess-evals-{Guid.NewGuid():N}.csv");
        const string valid = "4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1";
        try
        {
            File.WriteAllLines(path, new[]
            {
                "FEN,Evaluation", $"{valid},+1000", $"{valid},-10", $"{valid},#-2", $"{valid},#+64",
                "8/8/8/8/8/8/8/8 w - - 0 1,#+0", "not-a-fen,+20", $"{valid},wat"
            });
            var report = DatasetInspector.Inspect(path, maxRows: null, percentileSampleCapacity: 10, duplicateFilterPower: 10);
            Assert.Equal(7, report.RowsRead);
            Assert.Equal(1, report.InvalidLabels);
            Assert.Equal(2, report.InvalidRows);
            Assert.Equal(1, report.InvalidFens);
            Assert.Equal(6, report.ValidFens);
            Assert.Equal(4, report.ProbableDuplicateFens);
            Assert.Equal(1, report.Centipawns.ExtremeCount);
            Assert.Equal(3, report.MateCount);
            Assert.Equal(1, report.PositiveMates);
            Assert.Equal(1, report.NegativeMates);
            Assert.Equal(1, report.ZeroMates);
            Assert.Single(report.MateZeroExamples);
            Assert.Single(report.ExtremeMateExamples);
            Assert.Equal(64, report.MaximumMateDistance);
        }
        finally
        {
            File.Delete(path);
        }
    }
}

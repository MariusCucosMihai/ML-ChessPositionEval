using ChessEval.ML;

namespace ChessEval.Training;

public sealed class TrainingConfiguration
{
    public string ExperimentName { get; init; } = "v4";
    public string ModelVersion { get; init; } = "1.0.0";
    public FeatureSchemaVersion FeatureSchemaVersion { get; init; } = FeatureSchemaVersion.FullV4;
    public int NumberOfIterations { get; init; } = 300;
    public int NumberOfLeaves { get; init; } = 31;
    public int MinimumExampleCountPerLeaf { get; init; } = 100;
    public double LearningRate { get; init; } = 0.05;
    public double FeatureFraction { get; init; } = 1.0;
    public int NumberOfThreads { get; init; } = 4;
    public int Seed { get; init; } = 42;

    public void Validate()
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(ExperimentName);
        if (!System.Text.RegularExpressions.Regex.IsMatch(ModelVersion, @"^\d+\.\d+\.\d+$"))
            throw new ArgumentException("Model version must use stable major.minor.patch format (for example 1.0.0).", nameof(ModelVersion));
        _ = FeatureExtractor.GetFeatureCount(FeatureSchemaVersion);
        if (NumberOfIterations <= 0) throw new ArgumentOutOfRangeException(nameof(NumberOfIterations));
        if (NumberOfLeaves < 2) throw new ArgumentOutOfRangeException(nameof(NumberOfLeaves));
        if (MinimumExampleCountPerLeaf <= 0) throw new ArgumentOutOfRangeException(nameof(MinimumExampleCountPerLeaf));
        if (!double.IsFinite(LearningRate) || LearningRate <= 0 || LearningRate > 1)
            throw new ArgumentOutOfRangeException(nameof(LearningRate));
        if (!double.IsFinite(FeatureFraction) || FeatureFraction <= 0 || FeatureFraction > 1)
            throw new ArgumentOutOfRangeException(nameof(FeatureFraction));
        if (NumberOfThreads <= 0) throw new ArgumentOutOfRangeException(nameof(NumberOfThreads));
        if (Seed < 0) throw new ArgumentOutOfRangeException(nameof(Seed));
    }
}

public class RegressionMetrics
{
    public long Count { get; init; }
    public double MeanAbsoluteError { get; init; }
    public double RootMeanSquaredError { get; init; }
    public double RSquared { get; init; }
    public double MeanSignedError { get; init; }
}

public sealed class ValidationMetrics : RegressionMetrics
{
    public required IReadOnlyDictionary<string, RegressionMetrics> ByAbsoluteCpRange { get; init; }
}

public sealed class ExperimentReport
{
    public required string ExperimentId { get; init; }
    public required string DatasetFingerprint { get; init; }
    public required int FeatureSchemaVersion { get; init; }
    public required int FeatureCount { get; init; }
    public required int Seed { get; init; }
    public required int NumberOfIterations { get; init; }
    public required int NumberOfLeaves { get; init; }
    public required int MinimumExampleCountPerLeaf { get; init; }
    public required double LearningRate { get; init; }
    public required double FeatureFraction { get; init; }
    public required int NumberOfThreads { get; init; }
    public required long RequestedTrainingRecords { get; init; }
    public required long TrainingRecords { get; init; }
    public required long ValidationRecords { get; init; }
    public required long TrainingDurationMilliseconds { get; init; }
    public required long PreprocessingDurationMilliseconds { get; init; }
    public required long PeakWorkingSetBytes { get; init; }
    public required long ModelArchiveBytes { get; init; }
    public long EstimatedAdditionalStorageBytes { get; init; }
    public required long EstimatedPeakWorkingSetBytes { get; init; }
    public required double RelativeMaeImprovementVsPreviousV4Percent { get; init; }
    public required double RelativeRmseImprovementVsPreviousV4Percent { get; init; }
    public required ValidationMetrics ValidationMetrics { get; init; }
}

public sealed record TrainingResult(
    string ModelPath,
    string ModelSchemaPath,
    string ModelManifestPath,
    string TrainingConfigurationPath,
    string ExperimentReportPath,
    ExperimentReport Report);

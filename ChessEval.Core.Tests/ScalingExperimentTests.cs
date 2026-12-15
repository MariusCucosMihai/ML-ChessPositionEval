using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using ChessEval.ML;
using ChessEval.Training;
using Xunit;

namespace ChessEval.Core.Tests;

public sealed class ScalingExperimentTests
{
    private const int Seed = 42;
    private const string InitialFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    private const string KingsFen = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";

    [Fact]
    public void NestedSamplesAreReproducibleAndValidationPartitionIsStable()
    {
        var root = CreateTemporaryDirectory();
        try
        {
            var rawPath = CreateFixture(root, 2_000);
            var first = DatasetPreprocessor.Process(rawPath, new DatasetPreprocessingOptions
            {
                Seed = Seed,
                OutputRoot = Path.Combine(root, "first")
            });
            var second = DatasetPreprocessor.Process(rawPath, new DatasetPreprocessingOptions
            {
                Seed = Seed,
                OutputRoot = Path.Combine(root, "second")
            });

            var smallCutoff = DatasetPartitioner.GetPriorityCutoff(first.Manifest.TrainingRecords, first.Manifest.TrainingRecords / 4);
            var largeCutoff = DatasetPartitioner.GetPriorityCutoff(first.Manifest.TrainingRecords, first.Manifest.TrainingRecords / 2);
            Assert.True(smallCutoff <= largeCutoff);
            for (var index = 0; index < 2_000; index++)
            {
                var priority = DatasetPartitioner.GetTrainingPriority(index, Seed);
                var isSmall = DatasetPartitioner.IsIncludedInSample(priority, smallCutoff);
                var isLarge = DatasetPartitioner.IsIncludedInSample(priority, largeCutoff);
                Assert.False(isSmall && !isLarge);
                Assert.Equal(DatasetPartitioner.GetPartition(index, Seed), DatasetPartitioner.GetPartition(index, Seed));
            }

            Assert.Equal(
                File.ReadAllBytes(Path.Combine(first.DatasetDirectory, first.Manifest.TrainingFile)),
                File.ReadAllBytes(Path.Combine(second.DatasetDirectory, second.Manifest.TrainingFile)));
            Assert.Equal(
                File.ReadAllBytes(Path.Combine(first.DatasetDirectory, first.Manifest.ValidationFile)),
                File.ReadAllBytes(Path.Combine(second.DatasetDirectory, second.Manifest.ValidationFile)));
            Assert.Equal(first.Manifest.ValidationRecords, second.Manifest.ValidationRecords);

            var validationBeforeSamples = File.ReadAllBytes(Path.Combine(first.DatasetDirectory, first.Manifest.ValidationFile));
            var requestedSmall = Math.Max(1, first.Manifest.TrainingRecords / 4);
            var requestedLarge = Math.Max(requestedSmall + 1, first.Manifest.TrainingRecords / 2);
            var actualSmall = ModelTrainer.GetSampleTrainingCount(first.DatasetDirectory, requestedSmall);
            var actualLarge = ModelTrainer.GetSampleTrainingCount(first.DatasetDirectory, requestedLarge);
            Assert.InRange(actualSmall, 1, actualLarge);
            Assert.Equal(validationBeforeSamples, File.ReadAllBytes(Path.Combine(first.DatasetDirectory, first.Manifest.ValidationFile)));

            var partitions = Enumerable.Range(0, 2_000)
                .GroupBy(index => DatasetPartitioner.GetPartition(index, Seed))
                .ToDictionary(group => group.Key, group => group.ToHashSet());
            Assert.Empty(partitions[DatasetPartition.Training].Intersect(partitions[DatasetPartition.Validation]));
            Assert.Empty(partitions[DatasetPartition.Training].Intersect(partitions[DatasetPartition.Test]));
            Assert.Empty(partitions[DatasetPartition.Validation].Intersect(partitions[DatasetPartition.Test]));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void TestPartitionLabelsAreNotParsedAndManifestFingerprintAndCountsAreAccurate()
    {
        var root = CreateTemporaryDirectory();
        try
        {
            const int rows = 500;
            var rawPath = CreateFixture(root, rows, invalidTestLabels: true);
            var expectedFingerprint = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(rawPath)));
            var result = DatasetPreprocessor.Process(rawPath, new DatasetPreprocessingOptions
            {
                Seed = Seed,
                OutputRoot = Path.Combine(root, "processed")
            });

            Assert.Equal(expectedFingerprint, result.Manifest.DatasetFingerprint);
            Assert.Equal(rows, result.Manifest.RowsRead);
            Assert.Equal(0, result.Manifest.InvalidLabels);
            Assert.Equal(0, result.Manifest.MalformedCsvRecords);
            Assert.Equal(Enumerable.Range(0, rows).Count(i => DatasetPartitioner.GetPartition(i, Seed) == DatasetPartition.Test),
                result.Manifest.TestSourceRowsIsolated);
            Assert.Equal(Enumerable.Range(0, rows).Count(i => DatasetPartitioner.GetPartition(i, Seed) == DatasetPartition.Validation),
                result.Manifest.ValidationRecords);
            Assert.Equal(Enumerable.Range(0, rows).Count(i => DatasetPartitioner.GetPartition(i, Seed) == DatasetPartition.Training),
                result.Manifest.TrainingRecords);

            var loaded = DatasetPreprocessor.LoadManifest(result.DatasetDirectory);
            Assert.Equal(1, loaded.FormatVersion);
            Assert.Equal(Seed, loaded.Seed);
            Assert.Equal(expectedFingerprint, loaded.DatasetFingerprint);
            Assert.True(File.Exists(Path.Combine(result.DatasetDirectory, loaded.TrainingFile)));
            Assert.True(File.Exists(Path.Combine(result.DatasetDirectory, loaded.ValidationFile)));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void PreprocessorCombinesEvaluationCsvsWithOptionalMoveColumn()
    {
        var root = CreateTemporaryDirectory();
        try
        {
            var firstPath = Path.Combine(root, "first.csv");
            var secondPath = Path.Combine(root, "tactics.csv");
            File.WriteAllLines(firstPath, ["FEN,Evaluation", $"{InitialFen},+25"]);
            File.WriteAllLines(secondPath, ["FEN,Evaluation,Move", $"{KingsFen},-10,e1e2"]);

            var result = DatasetPreprocessor.Process(
                [firstPath, secondPath],
                new DatasetPreprocessingOptions { Seed = Seed, OutputRoot = Path.Combine(root, "processed") });

            Assert.Equal(2, result.Manifest.RowsRead);
            Assert.Equal("first.csv;tactics.csv", result.Manifest.SourceFileName);
            Assert.Equal(2, result.Manifest.TrainingRecords +
                           result.Manifest.ValidationRecords +
                           result.Manifest.TestSourceRowsIsolated);
            Assert.Equal(0, result.Manifest.MalformedCsvRecords);
            Assert.Equal(0, result.Manifest.InvalidLabels);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void ExperimentAndModelSchemaMetadataMatchTheTrainedRun()
    {
        var root = CreateTemporaryDirectory();
        try
        {
            var rawPath = CreateFixture(root, 4_000);
            var dataset = DatasetPreprocessor.Process(rawPath, new DatasetPreprocessingOptions
            {
                Seed = Seed,
                OutputRoot = Path.Combine(root, "processed")
            });
            var configuration = new TrainingConfiguration
            {
                ExperimentName = "metadata-test",
                FeatureSchemaVersion = FeatureSchemaVersion.FullV4,
                NumberOfIterations = 2,
                NumberOfLeaves = 3,
                MinimumExampleCountPerLeaf = 2,
                LearningRate = 0.05,
                FeatureFraction = 1,
                NumberOfThreads = 1,
                Seed = Seed
            };

            var result = ModelTrainer.Train(
                dataset.DatasetDirectory,
                configuration,
                Path.Combine(root, "models"),
                Path.Combine(root, "experiments"),
                requestedTrainingRecords: 500);
            var savedReport = JsonSerializer.Deserialize<ExperimentReport>(File.ReadAllText(result.ExperimentReportPath))!;
            var schema = JsonSerializer.Deserialize<ModelTrainer.ModelSchemaMetadata>(File.ReadAllText(result.ModelSchemaPath))!;

            Assert.Equal(result.Report.ExperimentId, savedReport.ExperimentId);
            Assert.Equal(dataset.Manifest.DatasetFingerprint, savedReport.DatasetFingerprint);
            Assert.Equal(Seed, savedReport.Seed);
            Assert.Equal(500, savedReport.RequestedTrainingRecords);
            Assert.True(savedReport.TrainingRecords > 0);
            Assert.Equal(dataset.Manifest.ValidationRecords, savedReport.ValidationRecords);
            Assert.Equal(FeatureExtractor.FullV4FeatureCount, savedReport.FeatureCount);
            Assert.Equal(FeatureExtractor.FullV4FeatureCount, schema.FeatureCount);
            Assert.Equal(savedReport.FeatureSchemaVersion, schema.FeatureSchemaVersion);
            Assert.Equal(savedReport.DatasetFingerprint, schema.DatasetFingerprint);
            Assert.Equal(savedReport.ModelArchiveBytes, new FileInfo(result.ModelPath).Length);
            Assert.True(savedReport.ValidationMetrics.ByAbsoluteCpRange.ContainsKey("|CP| >= 1000"));
            Assert.True(float.IsFinite(ModelPredictor.Load(result.ModelPath).PredictFen(InitialFen)));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void PartitionAndTrainingPriorityAreDeterministicForSeedAndRecordIndex()
    {
        for (var index = 0; index < 10_000; index++)
        {
            Assert.Equal(DatasetPartitioner.GetPartition(index, Seed), DatasetPartitioner.GetPartition(index, Seed));
            Assert.Equal(DatasetPartitioner.GetTrainingPriority(index, Seed), DatasetPartitioner.GetTrainingPriority(index, Seed));
        }
        Assert.Contains(Enumerable.Range(0, 100), index =>
            DatasetPartitioner.GetPartition(index, Seed) != DatasetPartitioner.GetPartition(index, Seed + 1));
        Assert.NotEqual(DatasetPartitioner.GetTrainingPriority(17, Seed), DatasetPartitioner.GetTrainingPriority(17, Seed + 1));
    }

    private static string CreateFixture(string root, int rows, bool invalidTestLabels = false)
    {
        var path = Path.Combine(root, "fixture.csv");
        using var writer = new StreamWriter(path, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        writer.WriteLine("FEN,Evaluation");
        for (var index = 0; index < rows; index++)
        {
            var partition = DatasetPartitioner.GetPartition(index, Seed);
            var label = invalidTestLabels && partition == DatasetPartition.Test ? "not-a-label" : (index % 2 == 0 ? $"+{index % 500}" : $"-{index % 500}");
            var fen = index % 2 == 0 ? InitialFen : KingsFen;
            writer.WriteLine($"{fen},{label}");
        }
        return path;
    }

    private static string CreateTemporaryDirectory()
    {
        var path = Path.Combine(Path.GetTempPath(), $"chess-scale-tests-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }
}

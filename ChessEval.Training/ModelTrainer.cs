using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using ChessEval.Core;
using ChessEval.ML;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace ChessEval.Training;

public static class ModelTrainer
{
    private const int ModelInputVectorLength = FeatureExtractor.FullV4FeatureCount;
    private const long FixedMemoryAllowanceBytes = 512L * 1024 * 1024;
    public const long EstimatedAdditionalStorageBytes = 257L * 1024 * 1024;
    private const double EstimatedBytesPerBinnedFeature = 1.0;
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };

    public static long EstimatePeakWorkingSetBytes(long trainingRecords, int featureCount)
    {
        if (trainingRecords < 0) throw new ArgumentOutOfRangeException(nameof(trainingRecords));
        if (featureCount <= 0) throw new ArgumentOutOfRangeException(nameof(featureCount));
        return checked(FixedMemoryAllowanceBytes +
            (long)Math.Ceiling(trainingRecords * (double)featureCount * EstimatedBytesPerBinnedFeature));
    }

    public static long GetSafeMemoryBudgetBytes()
    {
        var memory = GC.GetGCMemoryInfo();
        var available = Math.Max(0, memory.TotalAvailableMemoryBytes - memory.MemoryLoadBytes);
        return (long)(available * 0.8);
    }

    public static long GetSampleTrainingCount(string datasetDirectory, long requestedTrainingRecords)
    {
        var manifest = DatasetPreprocessor.LoadManifest(datasetDirectory);
        if (requestedTrainingRecords <= 0 || requestedTrainingRecords > manifest.TrainingRecords)
            throw new ArgumentOutOfRangeException(nameof(requestedTrainingRecords));
        var cutoff = DatasetPartitioner.GetPriorityCutoff(manifest.TrainingRecords, requestedTrainingRecords);
        return CountTrainingRecords(datasetDirectory, manifest, cutoff, requestedTrainingRecords == manifest.TrainingRecords);
    }

    public static TrainingResult Train(
        string datasetDirectory,
        TrainingConfiguration configuration,
        string modelRoot = "artifacts/models",
        string experimentRoot = "artifacts/experiments",
        long? requestedTrainingRecords = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(datasetDirectory);
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelRoot);
        ArgumentException.ThrowIfNullOrWhiteSpace(experimentRoot);
        configuration.Validate();

        var manifest = DatasetPreprocessor.LoadManifest(datasetDirectory);
        if (configuration.Seed != manifest.Seed)
            throw new ArgumentException($"Training seed {configuration.Seed} differs from dataset partition seed {manifest.Seed}.", nameof(configuration));
        var requested = requestedTrainingRecords ?? manifest.TrainingRecords;
        if (requested <= 0 || requested > manifest.TrainingRecords)
            throw new ArgumentOutOfRangeException(nameof(requestedTrainingRecords), $"Requested sample must be between 1 and {manifest.TrainingRecords}.");

        var featureCount = FeatureExtractor.GetFeatureCount(configuration.FeatureSchemaVersion);
        var cutoff = DatasetPartitioner.GetPriorityCutoff(manifest.TrainingRecords, requested);
        var actualTrainingRecords = CountTrainingRecords(datasetDirectory, manifest, cutoff, requested == manifest.TrainingRecords);
        if (actualTrainingRecords == 0) throw new InvalidOperationException("The deterministic training sample is empty.");
        var estimatedPeak = EstimatePeakWorkingSetBytes(actualTrainingRecords, featureCount);
        var memoryBudget = GetSafeMemoryBudgetBytes();
        if (estimatedPeak > memoryBudget)
            throw new TrainingResourceLimitException(estimatedPeak, memoryBudget);
        var experimentId = CreateExperimentId(configuration.ExperimentName);
        var modelDirectory = Path.GetFullPath(modelRoot);
        var reportDirectory = Path.GetFullPath(Path.Combine(experimentRoot, experimentId));
        modelDirectory = Path.Combine(modelDirectory, configuration.ModelVersion);
        Directory.CreateDirectory(modelDirectory);
        Directory.CreateDirectory(Path.GetDirectoryName(reportDirectory)!);
        Directory.CreateDirectory(reportDirectory);

        var modelPath = Path.Combine(modelDirectory, $"{experimentId}.zip");
        var schemaPath = modelPath + ".schema.json";
        var modelManifestPath = modelPath + ".manifest.json";
        var configurationPath = Path.Combine(reportDirectory, "configuration.json");
        var reportPath = Path.Combine(reportDirectory, "report.json");
        WriteJsonCreateNew(configurationPath, configuration);
        var trainingTimestampUtc = DateTimeOffset.UtcNow;
        var mlContext = new MLContext(seed: configuration.Seed);
        var inputData = mlContext.Data.LoadFromEnumerable(
            ReadTrainingRecords(datasetDirectory, manifest, cutoff, requested == manifest.TrainingRecords, configuration.FeatureSchemaVersion));
        var trainerOptions = new Microsoft.ML.Trainers.LightGbm.LightGbmRegressionTrainer.Options
        {
            LabelColumnName = nameof(ModelInput.Label),
            FeatureColumnName = nameof(ModelInput.Features),
            NumberOfIterations = configuration.NumberOfIterations,
            NumberOfLeaves = configuration.NumberOfLeaves,
            MinimumExampleCountPerLeaf = configuration.MinimumExampleCountPerLeaf,
            LearningRate = (float)configuration.LearningRate,
            NumberOfThreads = configuration.NumberOfThreads,
            Seed = configuration.Seed,
            Booster = new Microsoft.ML.Trainers.LightGbm.GradientBooster.Options
            {
                FeatureFraction = (float)configuration.FeatureFraction
            }
        };
        var stopwatch = Stopwatch.StartNew();
        using var memorySampler = new PeakWorkingSetSampler();
        var model = mlContext.Regression.Trainers.LightGbm(trainerOptions).Fit(inputData);
        stopwatch.Stop();

        var validationData = mlContext.Data.LoadFromEnumerable(
            ReadValidationRecords(datasetDirectory, manifest, configuration.FeatureSchemaVersion));
        var validationPredictions = model.Transform(validationData);
        var metrics = CalculateMetrics(mlContext.Data.CreateEnumerable<PredictionRow>(validationPredictions, reuseRowObject: false));
        var archiveBytes = SaveModel(mlContext, model, inputData.Schema, modelPath);

        var report = new ExperimentReport
        {
            ExperimentId = experimentId,
            DatasetFingerprint = manifest.DatasetFingerprint,
            FeatureSchemaVersion = (int)configuration.FeatureSchemaVersion,
            FeatureCount = featureCount,
            Seed = configuration.Seed,
            NumberOfIterations = configuration.NumberOfIterations,
            NumberOfLeaves = configuration.NumberOfLeaves,
            MinimumExampleCountPerLeaf = configuration.MinimumExampleCountPerLeaf,
            LearningRate = configuration.LearningRate,
            FeatureFraction = configuration.FeatureFraction,
            NumberOfThreads = configuration.NumberOfThreads,
            RequestedTrainingRecords = requested,
            TrainingRecords = actualTrainingRecords,
            ValidationRecords = metrics.Count,
            TrainingDurationMilliseconds = stopwatch.ElapsedMilliseconds,
            PreprocessingDurationMilliseconds = manifest.PreprocessingDurationMilliseconds,
            PeakWorkingSetBytes = memorySampler.PeakWorkingSetBytes,
            ModelArchiveBytes = archiveBytes,
            EstimatedAdditionalStorageBytes = EstimatedAdditionalStorageBytes,
            EstimatedPeakWorkingSetBytes = estimatedPeak,
            RelativeMaeImprovementVsPreviousV4Percent = (249.46 - metrics.MeanAbsoluteError) / 249.46 * 100d,
            RelativeRmseImprovementVsPreviousV4Percent = (632.32 - metrics.RootMeanSquaredError) / 632.32 * 100d,
            ValidationMetrics = metrics
        };
        WriteJsonCreateNew(reportPath, report);
        WriteJsonCreateNew(schemaPath, new ModelSchemaMetadata(
            experimentId,
            report.FeatureSchemaVersion,
            report.FeatureCount,
            GetFeatureNames(configuration.FeatureSchemaVersion),
            manifest.DatasetFingerprint,
            configuration.Seed));
        WriteJsonCreateNew(modelManifestPath, new ModelArtifactManifest(
            configuration.ModelVersion,
            report.FeatureSchemaVersion,
            report.FeatureCount,
            manifest.DatasetFingerprint,
            configuration,
            trainingTimestampUtc,
            Path.GetFileName(modelPath),
            GetSha256(modelPath)));
        return new TrainingResult(modelPath, schemaPath, modelManifestPath, configurationPath, reportPath, report);
    }

    private static long CountTrainingRecords(string datasetDirectory, DatasetManifest manifest, ulong cutoff, bool all)
    {
        long count = 0;
        using var reader = new DatasetPreprocessor.DatasetBinaryReader(Path.Combine(datasetDirectory, manifest.TrainingFile), hasPriority: true);
        while (reader.TryRead(out var priority, out _, out _))
            if (all || priority <= cutoff) count++;
        return count;
    }

    private static IEnumerable<ModelInput> ReadTrainingRecords(
        string datasetDirectory,
        DatasetManifest manifest,
        ulong cutoff,
        bool all,
        FeatureSchemaVersion schemaVersion)
    {
        using var reader = new DatasetPreprocessor.DatasetBinaryReader(Path.Combine(datasetDirectory, manifest.TrainingFile), hasPriority: true);
        while (reader.TryRead(out var priority, out var label, out var fen))
        {
            if (!all && priority > cutoff) continue;
            yield return CreateInput(fen, label, schemaVersion);
        }
    }

    private static IEnumerable<ModelInput> ReadValidationRecords(
        string datasetDirectory,
        DatasetManifest manifest,
        FeatureSchemaVersion schemaVersion)
    {
        using var reader = new DatasetPreprocessor.DatasetBinaryReader(Path.Combine(datasetDirectory, manifest.ValidationFile), hasPriority: false);
        while (reader.TryRead(out _, out var label, out var fen))
            yield return CreateInput(fen, label, schemaVersion);
    }

    private static ModelInput CreateInput(string fen, int label, FeatureSchemaVersion schemaVersion)
    {
        var extracted = FeatureExtractor.Extract(FenParser.Parse(fen), schemaVersion);
        var features = extracted.Length == ModelInputVectorLength
            ? extracted
            : new float[ModelInputVectorLength];
        if (extracted.Length != features.Length) Array.Copy(extracted, features, extracted.Length);
        return new ModelInput { Label = label, Features = features };
    }

    private static ValidationMetrics CalculateMetrics(IEnumerable<PredictionRow> predictions)
    {
        var overall = new MetricAccumulator();
        var ranges = new Dictionary<string, MetricAccumulator>(StringComparer.Ordinal)
        {
            ["|CP| < 100"] = new(),
            ["100 <= |CP| < 500"] = new(),
            ["500 <= |CP| < 1000"] = new(),
            ["|CP| >= 1000"] = new()
        };

        foreach (var row in predictions)
        {
            overall.Add(row.Label, row.Score);
            var absoluteCp = Math.Abs((long)row.Label);
            var range = absoluteCp < 100 ? "|CP| < 100"
                : absoluteCp < 500 ? "100 <= |CP| < 500"
                : absoluteCp < 1000 ? "500 <= |CP| < 1000"
                : "|CP| >= 1000";
            ranges[range].Add(row.Label, row.Score);
        }

        var all = overall.ToMetrics();
        return new ValidationMetrics
        {
            Count = all.Count,
            MeanAbsoluteError = all.MeanAbsoluteError,
            RootMeanSquaredError = all.RootMeanSquaredError,
            RSquared = all.RSquared,
            MeanSignedError = all.MeanSignedError,
            ByAbsoluteCpRange = ranges.ToDictionary(pair => pair.Key, pair => pair.Value.ToMetrics(), StringComparer.Ordinal)
        };
    }

    private static long SaveModel(MLContext mlContext, ITransformer model, DataViewSchema schema, string path)
    {
        using var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        mlContext.Model.Save(model, schema, file);
        file.Flush(flushToDisk: true);
        return file.Length;
    }

    public static IReadOnlyList<string> GetFeatureNames(FeatureSchemaVersion version)
    {
        var names = new List<string>(FeatureExtractor.GetFeatureCount(version));
        var pieceTypes = new[] { "pawn", "knight", "bishop", "rook", "queen", "king" };
        var colors = new[] { "white", "black" };
        for (var piece = 0; piece < 6; piece++)
            for (var color = 0; color < 2; color++)
                for (var square = 0; square < 64; square++)
                    names.Add($"board.{colors[color]}.{pieceTypes[piece]}.square_{square}");
        names.AddRange(["side_to_move.white", "castling.white_king", "castling.white_queen", "castling.black_king", "castling.black_queen"]);
        for (var file = 0; file < 8; file++) names.Add($"en_passant.file_{(char)('a' + file)}");
        names.Add("halfmove_clock.normalized");
        if (version == FeatureSchemaVersion.BaselineV1) return names;
        foreach (var color in colors)
            foreach (var piece in pieceTypes)
                names.Add($"material.count.{color}.{piece}");
        foreach (var piece in pieceTypes.Take(5)) names.Add($"material.balance.white_minus_black.{piece}");
        if (version == FeatureSchemaVersion.MaterialV2) return names;

        foreach (var color in colors)
            for (var file = 0; file < 8; file++)
                names.Add($"pawns.{color}.file_{(char)('a' + file)}");
        names.AddRange(["pawns.white.doubled", "pawns.black.doubled"]);
        foreach (var color in colors)
        {
            names.Add($"pawns.{color}.isolated");
            names.Add($"pawns.{color}.passed");
            names.Add($"pawns.{color}.connected");
        }
        if (version == FeatureSchemaVersion.PawnStructureV3) return names;

        foreach (var color in colors)
            foreach (var piece in pieceTypes)
                names.Add($"mobility.geometric.{color}.{piece}");
        foreach (var color in colors)
            foreach (var piece in pieceTypes)
                names.Add($"centralization.{color}.{piece}");
        names.AddRange(["rooks.white.open_files", "rooks.white.semi_open_files", "rooks.black.open_files", "rooks.black.semi_open_files"]);
        names.AddRange(["king_shield.white.immediate_pawns", "king_shield.white.distant_pawns", "king_shield.black.immediate_pawns", "king_shield.black.distant_pawns"]);
        names.AddRange(["game_phase.middlegame", "game_phase.endgame"]);
        if (names.Count != FeatureExtractor.GetFeatureCount(version))
            throw new InvalidOperationException("Feature name count does not match the feature schema.");
        return names;
    }

    private static void WriteJsonCreateNew<T>(string path, T value)
    {
        using var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        JsonSerializer.Serialize(file, value, JsonOptions);
    }

    private static string GetSha256(string path)
    {
        using var file = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(file));
    }

    private static string CreateExperimentId(string name)
    {
        var slug = new string(name.Trim().ToLowerInvariant().Select(character =>
            char.IsAsciiLetterOrDigit(character) ? character : '-').ToArray()).Trim('-');
        if (slug.Length == 0) slug = "experiment";
        if (slug.Length > 40) slug = slug[..40].TrimEnd('-');
        return $"{slug}-{DateTimeOffset.UtcNow:yyyyMMddTHHmmssfffZ}-{Guid.NewGuid():N}";
    }

    public sealed class ModelInput
    {
        [ColumnName("Label")]
        public float Label { get; set; }

        [VectorType(ModelInputVectorLength)]
        [ColumnName("Features")]
        public float[] Features { get; set; } = [];
    }

    public sealed class PredictionRow
    {
        [ColumnName("Label")]
        public float Label { get; set; }

        [ColumnName("Score")]
        public float Score { get; set; }
    }

    public sealed record ModelSchemaMetadata(
        string ExperimentId,
        int FeatureSchemaVersion,
        int FeatureCount,
        IReadOnlyList<string> FeatureNames,
        string DatasetFingerprint,
        int Seed);

    private sealed class MetricAccumulator
    {
        private double _absoluteError;
        private double _squaredError;
        private double _signedError;
        private double _sumLabels;
        private double _sumSquaredLabels;
        public long Count { get; private set; }

        public void Add(float label, float score)
        {
            var error = score - label;
            Count++;
            _absoluteError += Math.Abs(error);
            _squaredError += error * error;
            _signedError += error;
            _sumLabels += label;
            _sumSquaredLabels += (double)label * label;
        }

        public RegressionMetrics ToMetrics()
        {
            if (Count == 0) return new RegressionMetrics();
            var totalVariance = _sumSquaredLabels - _sumLabels * _sumLabels / Count;
            return new RegressionMetrics
            {
                Count = Count,
                MeanAbsoluteError = _absoluteError / Count,
                RootMeanSquaredError = Math.Sqrt(_squaredError / Count),
                RSquared = totalVariance <= 0 ? 0 : 1 - _squaredError / totalVariance,
                MeanSignedError = _signedError / Count
            };
        }
    }

    private sealed class PeakWorkingSetSampler : IDisposable
    {
        private readonly Process _process = Process.GetCurrentProcess();
        private readonly Timer _timer;
        private long _peakBytes;

        public PeakWorkingSetSampler()
        {
            Sample();
            _timer = new Timer(_ => Sample(), null, TimeSpan.Zero, TimeSpan.FromMilliseconds(200));
        }

        public long PeakWorkingSetBytes => Interlocked.Read(ref _peakBytes);

        private void Sample()
        {
            try
            {
                _process.Refresh();
                var current = _process.WorkingSet64;
                long previous;
                do
                {
                    previous = Interlocked.Read(ref _peakBytes);
                    if (current <= previous) return;
                } while (Interlocked.CompareExchange(ref _peakBytes, current, previous) != previous);
            }
            catch (InvalidOperationException)
            {
            }
        }

        public void Dispose()
        {
            _timer.Dispose();
            _process.Dispose();
        }
    }
}

public sealed class TrainingResourceLimitException(long estimatedPeakBytes, long safeBudgetBytes)
    : InvalidOperationException($"Estimated peak working set {estimatedPeakBytes / 1024d / 1024d / 1024d:N1} GiB exceeds the {safeBudgetBytes / 1024d / 1024d / 1024d:N1} GiB safe budget.")
{
    public long EstimatedPeakBytes { get; } = estimatedPeakBytes;
    public long SafeBudgetBytes { get; } = safeBudgetBytes;
}

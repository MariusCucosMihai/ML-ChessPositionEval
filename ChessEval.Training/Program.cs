using System.Globalization;
using ChessEval.ML;
using ChessEval.Training;

var explicitCommand = args.Length > 0 && args[0] is "inspect" or "preprocess" or "train" or "cleanup";
var command = explicitCommand ? args[0] : "inspect";

using var cancellation = new CancellationTokenSource();
Console.CancelKeyPress += (_, eventArgs) =>
{
    eventArgs.Cancel = true;
    cancellation.Cancel();
    Console.Error.WriteLine("Interruption requested; stopping after the current record...");
};

try
{
    return command switch
    {
        "preprocess" => Preprocess(args.Skip(1).ToArray(), cancellation.Token),
        "train" => Train(args.Skip(1).ToArray()),
        "cleanup" => Cleanup(args.Skip(1).ToArray()),
        _ => Inspect(explicitCommand ? args.Skip(1).ToArray() : args, cancellation.Token)
    };
}
catch (OperationCanceledException)
{
    Console.Error.WriteLine("Operation cancelled; partial output was removed.");
    return 130;
}
catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or FormatException or ArgumentException)
{
    Console.Error.WriteLine($"Error: {exception.Message}");
    return 1;
}

static int Preprocess(string[] arguments, CancellationToken cancellationToken)
{
    var inputPath = arguments.Length > 0 ? arguments[0] : Path.Combine("data", "raw", "chessData.csv");
    var seed = arguments.Length > 1 ? ParseInt(arguments[1], "seed") : 42;
    var divisor = arguments.Length > 2 ? ParseInt(arguments[2], "sample divisor") : DatasetPartitioner.DefaultSampleDivisor;
    var result = DatasetPreprocessor.Process(inputPath, new DatasetPreprocessingOptions
    {
        Seed = seed,
        SampleDivisor = divisor,
        OutputRoot = arguments.Length > 3 ? arguments[3] : Path.Combine("data", "processed")
    }, progress: PrintProgress, cancellationToken);

    var manifest = result.Manifest;
    Console.WriteLine($"Processed: {result.DatasetDirectory}");
    Console.WriteLine($"Fingerprint: {manifest.DatasetFingerprint}");
    Console.WriteLine($"Rows read: {manifest.RowsRead:N0}; valid CP: {manifest.ValidCentipawnRecords:N0}; mates excluded: {manifest.MateLabelsExcluded:N0}");
    Console.WriteLine($"Malformed CSV: {manifest.MalformedCsvRecords:N0}; invalid labels: {manifest.InvalidLabels:N0}; invalid FEN: {manifest.InvalidFens:N0}");
    Console.WriteLine($"Stored records: train {manifest.TrainingRecords:N0}, validation {manifest.ValidationRecords:N0}, test {manifest.TestRecords:N0}");
    Console.WriteLine($"Preprocessing: {TimeSpan.FromMilliseconds(manifest.PreprocessingDurationMilliseconds)}; peak working set {manifest.PeakWorkingSetBytes / 1024d / 1024d:N1} MiB");
    return 0;
}

static int Train(string[] arguments)
{
    if (arguments.Length == 0)
    {
        Console.Error.WriteLine("Usage: train <processed-dataset-directory> [--name NAME] [--features baseline|material|pawns|full] [--iterations N] [--leaves N] [--min-leaf N] [--learning-rate VALUE] [--feature-fraction VALUE] [--threads N] [--seed N] [--model-root PATH] [--experiment-root PATH]");
        return 2;
    }

    var datasetDirectory = arguments[0];
    var manifest = DatasetPreprocessor.LoadManifest(datasetDirectory);
    var configuration = new TrainingConfiguration { Seed = manifest.Seed };
    var modelRoot = "artifacts/models";
    var experimentRoot = "artifacts/experiments";
    for (var index = 1; index < arguments.Length; index++)
    {
        if (index + 1 >= arguments.Length) throw new ArgumentException($"Missing value for option '{arguments[index]}'.");
        var value = arguments[++index];
        switch (arguments[index - 1])
        {
            case "--name": configuration = Copy(configuration, experimentName: value); break;
            case "--features": configuration = Copy(configuration, featureSchemaVersion: ParseFeatureSchema(value)); break;
            case "--iterations": configuration = Copy(configuration, iterations: ParseInt(value, "iterations")); break;
            case "--leaves": configuration = Copy(configuration, leaves: ParseInt(value, "leaves")); break;
            case "--min-leaf": configuration = Copy(configuration, minimumExampleCountPerLeaf: ParseInt(value, "minimum leaf count")); break;
            case "--learning-rate": configuration = Copy(configuration, learningRate: ParseDouble(value, "learning rate")); break;
            case "--feature-fraction": configuration = Copy(configuration, featureFraction: ParseDouble(value, "feature fraction")); break;
            case "--threads": configuration = Copy(configuration, numberOfThreads: ParseInt(value, "thread count")); break;
            case "--seed": configuration = Copy(configuration, seed: ParseInt(value, "seed")); break;
            case "--model-root": modelRoot = value; break;
            case "--experiment-root": experimentRoot = value; break;
            default: throw new ArgumentException($"Unknown training option '{arguments[index - 1]}'.");
        }
    }

    var result = ModelTrainer.Train(datasetDirectory, configuration, modelRoot, experimentRoot);
    var metrics = result.Report.ValidationMetrics;

    Console.WriteLine($"Model: {result.ModelPath}");
    Console.WriteLine($"Experiment: {result.ExperimentReportPath}");
    Console.WriteLine($"Feature schema: v{result.Report.FeatureSchemaVersion} {result.Report.FeatureSchemaName} ({result.Report.FeatureCount} features)");
    Console.WriteLine($"Training records: {result.Report.TrainingRecords:N0}; validation records: {result.Report.ValidationRecords:N0}");
    Console.WriteLine($"Training time: {TimeSpan.FromMilliseconds(result.Report.TrainingDurationMilliseconds)}");
    Console.WriteLine($"Validation MAE: {metrics.MeanAbsoluteError:N2} CP; RMSE: {metrics.RootMeanSquaredError:N2} CP; R²: {metrics.RSquared:N4}; mean signed error: {metrics.MeanSignedError:N2} CP");
    var calibrated = result.Report.CalibratedValidationMetrics;
    Console.WriteLine($"Training-fitted calibration (slope {result.Report.TrainingCalibration.Slope:N4}, intercept {result.Report.TrainingCalibration.Intercept:N2}): MAE {calibrated.MeanAbsoluteError:N2} CP; RMSE {calibrated.RootMeanSquaredError:N2} CP; R² {calibrated.RSquared:N4}; signed {calibrated.MeanSignedError:N2} CP");
    foreach (var range in metrics.ByAbsoluteCpRange)
    {
        var values = range.Value;
        Console.WriteLine($"{range.Key}: n={values.Count:N0}, MAE={Format(values.MeanAbsoluteError)}, RMSE={Format(values.RootMeanSquaredError)}, signed={Format(values.MeanSignedError)}");
    }
    Console.WriteLine($"Peak working set: {result.Report.PeakWorkingSetBytes / 1024d / 1024d:N1} MiB (measured process peak)");
    return 0;
}

static int Cleanup(string[] arguments)
{
    if (arguments.Length != 1)
    {
        Console.Error.WriteLine("Usage: cleanup <processed-dataset-directory>");
        return 2;
    }

    var processedRoot = Path.GetFullPath(Path.Combine("data", "processed"));
    var target = Path.GetFullPath(arguments[0]);
    var prefix = processedRoot.TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
    if (!target.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) ||
        !File.Exists(Path.Combine(target, "manifest.json")))
        throw new ArgumentException("Cleanup is limited to generated dataset folders under data/processed with a manifest.");

    Directory.Delete(target, recursive: true);
    Console.WriteLine($"Removed generated data: {target}");
    return 0;
}

static int Inspect(string[] arguments, CancellationToken cancellationToken)
{
    var path = arguments.Length > 0 ? arguments[0] : Path.Combine("data", "raw", "chessData.csv");
    long? maxRows = 100_000;
    if (arguments.Length > 1)
    {
        if (string.Equals(arguments[1], "all", StringComparison.OrdinalIgnoreCase)) maxRows = null;
        else if (!long.TryParse(arguments[1], NumberStyles.None, CultureInfo.InvariantCulture, out var parsed) || parsed < 0)
        {
            Console.Error.WriteLine("The second argument must be 'all' or a non-negative row count.");
            return 2;
        }
        else maxRows = parsed;
    }

    var file = new FileInfo(path);
    Console.WriteLine("Streaming Chess Evaluations dataset inspection");
    Console.WriteLine($"File: {file.FullName}");
    Console.WriteLine($"Size: {file.Length / 1024d / 1024d:N1} MiB");
    Console.WriteLine(maxRows.HasValue ? $"Limit: {maxRows.Value:N0} rows" : "Limit: entire file");
    var report = DatasetInspector.Inspect(path, maxRows, progress: PrintProgress, cancellationToken: cancellationToken);
    PrintReport(report);
    return 0;
}

static int ParseInt(string value, string name) =>
    int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsed)
        ? parsed
        : throw new ArgumentException($"Invalid {name}: '{value}'.");

static double ParseDouble(string value, string name) =>
    double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var parsed) && double.IsFinite(parsed)
        ? parsed
        : throw new ArgumentException($"Invalid {name}: '{value}'.");

static FeatureSchemaVersion ParseFeatureSchema(string value) =>
    value.ToLowerInvariant() switch
    {
        "baseline" => FeatureSchemaVersion.BaselineV1,
        "material" => FeatureSchemaVersion.MaterialV2,
        "pawns" => FeatureSchemaVersion.PawnStructureV3,
        "full" => FeatureSchemaVersion.FullV4,
        _ => throw new ArgumentException($"Unknown feature schema '{value}'.")
    };

static TrainingConfiguration Copy(
    TrainingConfiguration source,
    string? experimentName = null,
    FeatureSchemaVersion? featureSchemaVersion = null,
    int? iterations = null,
    int? leaves = null,
    int? minimumExampleCountPerLeaf = null,
    double? learningRate = null,
    double? featureFraction = null,
    int? numberOfThreads = null,
    int? seed = null) => new()
{
    ExperimentName = experimentName ?? source.ExperimentName,
    FeatureSchemaVersion = featureSchemaVersion ?? source.FeatureSchemaVersion,
    NumberOfIterations = iterations ?? source.NumberOfIterations,
    NumberOfLeaves = leaves ?? source.NumberOfLeaves,
    MinimumExampleCountPerLeaf = minimumExampleCountPerLeaf ?? source.MinimumExampleCountPerLeaf,
    LearningRate = learningRate ?? source.LearningRate,
    FeatureFraction = featureFraction ?? source.FeatureFraction,
    NumberOfThreads = numberOfThreads ?? source.NumberOfThreads,
    Seed = seed ?? source.Seed
};

static string Format(double? value) => value?.ToString("N2", CultureInfo.InvariantCulture) ?? "n/a";

static void PrintProgress(DatasetProgress progress)
{
    var percent = progress.FileBytes == 0 ? 100 : progress.BytesRead * 100d / progress.FileBytes;
    Console.WriteLine($"Progress: {progress.Rows:N0} rows ({percent:N1}%)");
}

static void PrintReport(DatasetInspectionResult result)
{
    static string Number(double? value) => value?.ToString("N2", CultureInfo.InvariantCulture) ?? "n/a";
    var rows = Math.Max(1L, result.RowsRead);
    Console.WriteLine("\n== Quality and counts ==");
    Console.WriteLine($"Rows analyzed: {result.RowsRead:N0}");
    Console.WriteLine($"CP evaluations: {result.Centipawns.NumericCount:N0}");
    Console.WriteLine($"Mate evaluations: {result.MateCount:N0}");
    Console.WriteLine($"Rows with CSV/label/FEN issue: {result.InvalidRows:N0}");
    Console.WriteLine($"Malformed CSV: {result.InvalidCsvRows:N0}; invalid labels: {result.InvalidLabels:N0}");
    Console.WriteLine($"Structurally valid FEN: {result.ValidFens:N0} ({result.ValidFens * 100d / rows:N3}%)");
    Console.WriteLine($"Structurally invalid FEN: {result.InvalidFens:N0}");
    Console.WriteLine($"Positions missing at least one king: {result.PositionsMissingAtLeastOneKing:N0}; missing both: {result.PositionsMissingBothKings:N0}");
    Console.WriteLine($"Pawns on first/eighth rank: {result.PawnsOnBackRank:N0}");
    Console.WriteLine($"Probable duplicate FENs (Bloom estimate): {result.ProbableDuplicateFens:N0}; estimated FPR {result.BloomEstimatedFalsePositiveRate:E2}");

    Console.WriteLine("\n== Turn and FEN state (structurally valid positions) ==");
    Console.WriteLine($"White to move: {result.WhiteToMove:N0}; Black to move: {result.BlackToMove:N0}");
    Console.WriteLine($"En-passant present: {result.EnPassantPresent:N0}; absent: {result.EnPassantAbsent:N0}");
    Console.WriteLine("Castling rights:");
    foreach (var pair in result.CastlingDistribution.Where(pair => pair.Value > 0))
        Console.WriteLine($"  {pair.Key}: {pair.Value:N0}");

    Console.WriteLine("\n== CP labels ==");
    var cp = result.Centipawns;
    Console.WriteLine($"Exact min/max: {cp.Minimum?.ToString(CultureInfo.InvariantCulture) ?? "n/a"} / {cp.Maximum?.ToString(CultureInfo.InvariantCulture) ?? "n/a"}");
    Console.WriteLine($"Exact mean: {Number(cp.NumericCount == 0 ? null : cp.Mean)} CP");
    Console.WriteLine($"Population standard deviation: {Number(cp.NumericCount == 0 ? null : cp.StandardDeviation)} CP");
    Console.WriteLine($"Median and percentiles: reservoir estimates ({cp.PercentileSampleCount:N0} samples)");
    foreach (var percentile in new[] { 1, 5, 25, 50, 75, 95, 99 })
        Console.WriteLine($"  P{percentile}: {Number(cp.ApproximatePercentile(percentile))} CP");
    Console.WriteLine($"|CP| >= 1000: {cp.ExtremeCount:N0}");
    foreach (var bucket in cp.Buckets) Console.WriteLine($"  {bucket.Key}: {bucket.Value:N0}");
    Console.WriteLine("CP grouped by side to move:");
    PrintSideStats("White", result.WhiteToMoveCentipawns);
    PrintSideStats("Black", result.BlackToMoveCentipawns);

    Console.WriteLine("\n== Mate labels ==");
    Console.WriteLine($"Positive: {result.PositiveMates:N0}; negative: {result.NegativeMates:N0}; zero: {result.ZeroMates:N0}");
    Console.WriteLine($"Non-zero mate distance min/max: {result.MinimumMateDistance?.ToString(CultureInfo.InvariantCulture) ?? "n/a"} / {result.MaximumMateDistance?.ToString(CultureInfo.InvariantCulture) ?? "n/a"}");
    Console.WriteLine("Mate distance distribution:");
    foreach (var pair in result.MateDistanceDistribution) Console.WriteLine($"  {pair.Key}: {pair.Value:N0}");
    PrintExamples("Invalid examples", result.InvalidExamples);
    PrintExamples("Extreme CP examples", result.ExtremeExamples);
    PrintExamples("Mate examples", result.MateExamples);
    PrintExamples("Mate zero examples", result.MateZeroExamples);
    PrintExamples("Extreme mate examples", result.ExtremeMateExamples);
}

static void PrintSideStats(string side, DatasetStatistics stats)
{
    var mean = stats.NumericCount == 0 ? "n/a" : stats.Mean.ToString("N2", CultureInfo.InvariantCulture);
    var median = stats.ApproximatePercentile(50)?.ToString("N2", CultureInfo.InvariantCulture) ?? "n/a";
    Console.WriteLine($"  {side}: n={stats.NumericCount:N0}, mean={mean} CP, positive={stats.PositiveCount:N0}, negative={stats.NegativeCount:N0}, median≈{median} CP");
}

static void PrintExamples(string title, IReadOnlyList<string> examples)
{
    Console.WriteLine($"{title}:");
    if (examples.Count == 0) Console.WriteLine("  (none)");
    else foreach (var example in examples) Console.WriteLine($"  {example}");
}

using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Net;
using ChessEval.Core;
using ChessEval.ML;
using ChessEval.Training;
using Xunit;

namespace ChessEval.Core.Tests;

public sealed class ModelArtifactTests
{
    private const int Seed = 42;
    private const string InitialFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    private const string KingsFen = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";

    [Fact]
    public void MissingModelHasActionableErrorAndDoesNotRetrain()
    {
        var root = CreateTemporaryDirectory();
        try
        {
            var exception = Assert.Throws<FileNotFoundException>(() =>
                ModelPredictor.Load(Path.Combine(root, "missing.zip")));
            Assert.Contains("Download the model ZIP", exception.Message);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void InvalidModelChecksumIsRejectedBeforeLoading()
    {
        var root = CreateTemporaryDirectory();
        try
        {
            var result = TrainFixture(root);
            var manifest = JsonSerializer.Deserialize<ModelArtifactManifest>(File.ReadAllText(result.ModelManifestPath))!;
            File.WriteAllText(result.ModelManifestPath, JsonSerializer.Serialize(manifest with
            {
                ModelSha256 = new string('0', 64)
            }));

            var exception = Assert.Throws<InvalidDataException>(() => ModelPredictor.Load(result.ModelPath));
            Assert.Contains("checksum mismatch", exception.Message, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void IncompatibleFeatureSchemaIsRejectedBeforeLoading()
    {
        var root = CreateTemporaryDirectory();
        try
        {
            var result = TrainFixture(root);
            var manifest = JsonSerializer.Deserialize<ModelArtifactManifest>(File.ReadAllText(result.ModelManifestPath))!;
            File.WriteAllText(result.ModelManifestPath, JsonSerializer.Serialize(manifest with
            {
                FeatureSchemaVersion = 99
            }));

            var exception = Assert.Throws<InvalidDataException>(() => ModelPredictor.Load(result.ModelPath));
            Assert.Contains("feature schema is incompatible", exception.Message, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void ValidModelIsVerifiedAndLoadsForPrediction()
    {
        var root = CreateTemporaryDirectory();
        try
        {
            var result = TrainFixture(root);
            var verified = ModelArtifactManager.Verify(result.ModelPath);
            var model = ModelPredictor.Load(result.ModelPath);

            Assert.Equal("1.0.0", verified.Manifest.ModelVersion);
            Assert.Equal(FeatureExtractor.FullV4FeatureCount, verified.Manifest.FeatureCount);
            Assert.Equal(4, verified.Manifest.FeatureSchemaVersion);
            Assert.Equal(Path.GetFileName(result.ModelPath), verified.Manifest.ModelFilename);
            Assert.Equal(result.Report.DatasetFingerprint, verified.Manifest.TrainingDatasetFingerprint);
            Assert.Equal(Seed, verified.Manifest.TrainingConfiguration.Seed);
            Assert.Equal(2, verified.Manifest.TrainingConfiguration.NumberOfIterations);
            Assert.Equal(TimeSpan.Zero, verified.Manifest.TrainingTimestampUtc.Offset);
            Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(result.ModelPath))), verified.Manifest.ModelSha256);
            Assert.True(float.IsFinite(model.PredictFen(InitialFen)));
            using var evaluator = PositionEvaluator.Load(result.ModelPath);
            var startPosition = FenParser.Parse(InitialFen);
            var bestMove = evaluator.GetBestMove(startPosition);
            Assert.NotNull(bestMove);
            Assert.Contains(bestMove!.Move, startPosition.GetLegalMoves());
            Assert.Null(evaluator.GetBestMove(FenParser.Parse("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")));
            Assert.True(File.Exists(result.TrainingConfigurationPath));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public async Task LoadsAndCachesModelFromStableGitHubRelease()
    {
        var root = CreateTemporaryDirectory();
        try
        {
            var source = TrainFixture(root);
            var modelBytes = await File.ReadAllBytesAsync(source.ModelPath);
            var manifestBytes = await File.ReadAllBytesAsync(source.ModelManifestPath);
            var schemaBytes = await File.ReadAllBytesAsync(source.ModelSchemaPath);
            var modelName = Path.GetFileName(source.ModelPath);
            var downloads = new Dictionary<string, byte[]>(StringComparer.Ordinal)
            {
                [$"https://github.com/releases/download/v1.0.0/{modelName}"] = modelBytes,
                [$"https://github.com/releases/download/v1.0.0/{modelName}.manifest.json"] = manifestBytes,
                [$"https://github.com/releases/download/v1.0.0/{modelName}.schema.json"] = schemaBytes
            };
            var releaseJson = JsonSerializer.Serialize(new
            {
                tag_name = "v1.0.0",
                draft = false,
                prerelease = false,
                assets = downloads.Keys.Select(url => new
                {
                    name = Path.GetFileName(new Uri(url).AbsolutePath),
                    browser_download_url = url
                })
            });
            using var client = new HttpClient(new ReleaseHandler(releaseJson, downloads));
            var cacheRoot = Path.Combine(root, "release-cache");

            var predictor = await ModelPredictor.LoadFromGitHubReleaseAsync(
                "1.0.0", cacheRoot, "test-owner", "test-repository", client);

            Assert.Equal("1.0.0", predictor.Manifest.ModelVersion);
            Assert.True(float.IsFinite(predictor.PredictFen(InitialFen)));
            var cachedPath = Path.Combine(cacheRoot, "1.0.0", modelName);
            Assert.True(File.Exists(cachedPath));
            Assert.True(File.Exists(ModelArtifactManager.GetManifestPath(cachedPath)));
            Assert.True(File.Exists(ModelArtifactManager.GetSchemaPath(cachedPath)));
            Assert.Equal(modelBytes, await File.ReadAllBytesAsync(cachedPath));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static TrainingResult TrainFixture(string root)
    {
        var rawPath = Path.Combine(root, "fixture.csv");
        using (var writer = new StreamWriter(rawPath, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false)))
        {
            writer.WriteLine("FEN,Evaluation");
            for (var index = 0; index < 4_000; index++)
                writer.WriteLine($"{(index % 2 == 0 ? InitialFen : KingsFen)},{(index % 2 == 0 ? "+" : "-")}{index % 500}");
        }

        var dataset = DatasetPreprocessor.Process(rawPath, new DatasetPreprocessingOptions
        {
            Seed = Seed,
            OutputRoot = Path.Combine(root, "processed")
        });
        return ModelTrainer.Train(
            dataset.DatasetDirectory,
            new TrainingConfiguration
            {
                ExperimentName = "artifact-test",
                ModelVersion = "1.0.0",
                NumberOfIterations = 2,
                NumberOfLeaves = 3,
                MinimumExampleCountPerLeaf = 2,
                NumberOfThreads = 1,
                Seed = Seed
            },
            Path.Combine(root, "models"),
            Path.Combine(root, "experiments"),
            requestedTrainingRecords: 500);
    }

    private static string CreateTemporaryDirectory()
    {
        var path = Path.Combine(Path.GetTempPath(), $"chess-model-artifacts-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private sealed class ReleaseHandler(string releaseJson, IReadOnlyDictionary<string, byte[]> downloads) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            if (request.RequestUri?.AbsolutePath.EndsWith("/releases/tags/v1.0.0", StringComparison.Ordinal) == true)
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(releaseJson, Encoding.UTF8, "application/json")
                });

            if (request.RequestUri is not null && downloads.TryGetValue(request.RequestUri.ToString(), out var bytes))
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new ByteArrayContent(bytes)
                });

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
        }
    }
}

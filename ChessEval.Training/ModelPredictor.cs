using ChessEval.Core;
using ChessEval.ML;
using Microsoft.ML;

namespace ChessEval.Training;

public sealed class ModelPredictor
{
    private readonly MLContext _mlContext;
    private readonly ITransformer _model;
    private readonly FeatureSchemaVersion _schemaVersion;
    public ModelArtifactManifest Manifest { get; }

    private ModelPredictor(MLContext mlContext, ITransformer model, FeatureSchemaVersion schemaVersion, ModelArtifactManifest manifest)
    {
        _mlContext = mlContext;
        _model = model;
        _schemaVersion = schemaVersion;
        Manifest = manifest;
    }

    public static ModelPredictor Load(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        var artifact = ModelArtifactManager.Verify(modelPath);
        var mlContext = new MLContext(seed: artifact.Manifest.TrainingConfiguration.Seed);
        var model = mlContext.Model.Load(artifact.ModelPath, out _);
        return new ModelPredictor(mlContext, model, (FeatureSchemaVersion)artifact.Manifest.FeatureSchemaVersion, artifact.Manifest);
    }

    public static async Task<ModelPredictor> LoadFromGitHubReleaseAsync(
        string versionOrLatest,
        string cacheRoot = "artifacts/models",
        string owner = GitHubReleaseModelLoader.DefaultOwner,
        string repository = GitHubReleaseModelLoader.DefaultRepository,
        HttpClient? httpClient = null,
        CancellationToken cancellationToken = default)
    {
        var modelPath = await GitHubReleaseModelLoader.EnsureModelDownloadedAsync(
            versionOrLatest, cacheRoot, owner, repository, httpClient, cancellationToken);
        return Load(modelPath);
    }

    public float PredictFen(string fen)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(fen);
        var vector = FeatureExtractor.Extract(FenParser.Parse(fen), _schemaVersion);
        if (vector.Length != FeatureExtractor.FullV4FeatureCount)
        {
            var padded = new float[FeatureExtractor.FullV4FeatureCount];
            Array.Copy(vector, padded, vector.Length);
            vector = padded;
        }

        var input = new[] { new ModelTrainer.ModelInput { Label = 0, Features = vector } };
        var data = _mlContext.Data.LoadFromEnumerable(input);
        var prediction = _model.Transform(data);
        return _mlContext.Data.CreateEnumerable<ModelTrainer.PredictionRow>(prediction, reuseRowObject: false).Single().Score;
    }

}

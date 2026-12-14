using ChessEval.Core;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace ChessEval.ML;

public sealed class PositionEvaluator : IDisposable
{
    private readonly PredictionEngine<ModelInput, ModelOutput> _predictionEngine;
    private readonly object _predictionLock = new();

    public string ModelPath { get; }
    public string ModelFileName => Path.GetFileName(ModelPath);
    public string Checksum { get; }
    public int FeatureCount => FeatureExtractor.FeatureCount;

    private PositionEvaluator(string modelPath, string checksum,
        PredictionEngine<ModelInput, ModelOutput> predictionEngine)
    {
        ModelPath = modelPath;
        Checksum = checksum;
        _predictionEngine = predictionEngine;
    }

    public static PositionEvaluator Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var fullPath = Path.GetFullPath(path);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException("The selected model file was not found.", fullPath);

        var context = new MLContext();
        var model = context.Model.Load(fullPath, out _);
        var predictionEngine = context.Model.CreatePredictionEngine<ModelInput, ModelOutput>(model);

        try
        {
            var sampleResult = predictionEngine.Predict(new ModelInput
            {
                Features = new float[FeatureExtractor.FeatureCount]
            });
            if (!float.IsFinite(sampleResult.Score))
                throw new InvalidDataException("The model returned a non-finite score for the expected feature vector.");
        }
        catch
        {
            predictionEngine.Dispose();
            throw;
        }

        using var stream = File.OpenRead(fullPath);
        var checksum = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(stream));
        return new PositionEvaluator(fullPath, checksum, predictionEngine);
    }

    public float PredictCentipawns(ChessPosition position)
    {
        ArgumentNullException.ThrowIfNull(position);
        lock (_predictionLock)
        {
            var output = _predictionEngine.Predict(new ModelInput
            {
                Features = FeatureExtractor.Extract(position)
            });
            if (!float.IsFinite(output.Score))
                throw new InvalidDataException("The model returned a non-finite centipawn prediction.");
            return output.Score;
        }
    }

    public void Dispose() => _predictionEngine.Dispose();
}

public sealed class ModelInput
{
    [VectorType(FeatureExtractor.FeatureCount)]
    public float[] Features { get; set; } = [];
}

public sealed class ModelOutput
{
    [ColumnName("Score")]
    public float Score { get; set; }
}

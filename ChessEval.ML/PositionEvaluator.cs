using ChessEval.Core;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace ChessEval.ML;

public sealed class PositionEvaluator : IDisposable
{
    private readonly IModelPredictionEngine _predictionEngine;
    private readonly object _predictionLock = new();
    private bool _disposed;

    public string ModelPath { get; }
    public string ModelFileName => Path.GetFileName(ModelPath);
    public string Checksum { get; }
    public FeatureSchemaVersion SchemaVersion { get; }
    public int FeatureCount => FeatureExtractor.GetFeatureCount(SchemaVersion);

    private PositionEvaluator(string modelPath, string checksum,
        FeatureSchemaVersion schemaVersion, IModelPredictionEngine predictionEngine)
    {
        ModelPath = modelPath;
        Checksum = checksum;
        SchemaVersion = schemaVersion;
        _predictionEngine = predictionEngine;
    }

    public static PositionEvaluator Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var fullPath = Path.GetFullPath(path);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException("The selected model file was not found.", fullPath);

        var context = new MLContext();
        var model = context.Model.Load(fullPath, out var inputSchema);
        var featuresColumnIndex = -1;
        for (var index = 0; index < inputSchema.Count; index++)
        {
            if (inputSchema[index].Name != nameof(ModelInput.Features)) continue;
            featuresColumnIndex = index;
            break;
        }

        if (featuresColumnIndex < 0 ||
            inputSchema[featuresColumnIndex].Type is not VectorDataViewType { Size: > 0 } featuresType)
            throw new InvalidDataException("The model must have a fixed-size Features vector input.");

        var schemaVersion = GetSchemaVersion(featuresType.Size);
        var predictionEngine = CreatePredictionEngine(context, model, schemaVersion);

        try
        {
            if (!float.IsFinite(predictionEngine.Predict(new float[FeatureExtractor.GetFeatureCount(schemaVersion)])))
                throw new InvalidDataException("The model returned a non-finite score for the expected feature vector.");

            using var stream = File.OpenRead(fullPath);
            var checksum = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(stream));
            return new PositionEvaluator(fullPath, checksum, schemaVersion, predictionEngine);
        }
        catch
        {
            predictionEngine.Dispose();
            throw;
        }
    }

    public float PredictCentipawns(ChessPosition position)
    {
        ArgumentNullException.ThrowIfNull(position);
        lock (_predictionLock)
            return PredictCentipawnsLocked(position);
    }

    public PositionAnalysis AnalyzePosition(ChessPosition position, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(position);
        cancellationToken.ThrowIfCancellationRequested();
        var candidates = FindBestMoves(position, cancellationToken);
        var mate = MateFinder.FindForcedMate(position, cancellationToken: cancellationToken);
        return new PositionAnalysis(candidates, mate);
    }

    public MoveCandidate? GetBestMove(ChessPosition position, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(position);
        cancellationToken.ThrowIfCancellationRequested();
        return FindBestMoves(position, cancellationToken).FirstOrDefault();
    }

    public void Dispose()
    {
        lock (_predictionLock)
        {
            if (_disposed) return;
            _predictionEngine.Dispose();
            _disposed = true;
        }
    }

    private IReadOnlyList<MoveCandidate> FindBestMoves(ChessPosition position, CancellationToken cancellationToken)
    {
        lock (_predictionLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var legalMoves = position.GetLegalMoves();
            var candidates = new List<MoveCandidate>(legalMoves.Count);
            foreach (var move in legalMoves)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var afterMove = position.ApplyMove(move);
                var replies = afterMove.GetLegalMoves();
                if (replies.Count == 0)
                {
                    var terminalScore = afterMove.IsInCheck()
                        ? afterMove.SideToMove == PieceColor.White ? -100_000f : 100_000f
                        : 0f;
                    candidates.Add(new MoveCandidate(move, terminalScore));
                    continue;
                }

                var bestReplyScore = position.SideToMove == PieceColor.White
                    ? float.PositiveInfinity
                    : float.NegativeInfinity;
                foreach (var reply in replies)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var afterReply = afterMove.ApplyMove(reply);
                    var replyMoves = afterReply.GetLegalMoves();
                    float score;
                    if (replyMoves.Count == 0)
                    {
                        score = afterReply.IsInCheck()
                            ? afterReply.SideToMove == PieceColor.White ? -100_000f : 100_000f
                            : 0f;
                    }
                    else
                    {
                        score = PredictCentipawnsLocked(afterReply);
                    }

                    bestReplyScore = position.SideToMove == PieceColor.White
                        ? Math.Min(bestReplyScore, score)
                        : Math.Max(bestReplyScore, score);
                }

                candidates.Add(new MoveCandidate(move, bestReplyScore));
            }

            var ordered = position.SideToMove == PieceColor.White
                ? candidates.OrderByDescending(candidate => candidate.ScoreCentipawns)
                : candidates.OrderBy(candidate => candidate.ScoreCentipawns);
            return ordered.Take(3).ToArray();
        }
    }

    private float PredictCentipawnsLocked(ChessPosition position)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var score = _predictionEngine.Predict(FeatureExtractor.Extract(position, SchemaVersion));
        if (!float.IsFinite(score))
            throw new InvalidDataException("The model returned a non-finite centipawn prediction.");
        return score;
    }

    private static FeatureSchemaVersion GetSchemaVersion(int featureCount) => featureCount switch
    {
        FeatureExtractor.FeatureCount => FeatureSchemaVersion.BaselineV1,
        FeatureExtractor.MaterialV2FeatureCount => FeatureSchemaVersion.MaterialV2,
        FeatureExtractor.PawnStructureV3FeatureCount => FeatureSchemaVersion.PawnStructureV3,
        FeatureExtractor.FullV4FeatureCount => FeatureSchemaVersion.FullV4,
        _ => throw new InvalidDataException(
            $"The model requires {featureCount} features, but ChessEval supports 782, 799, 823, or 857.")
    };

    private static IModelPredictionEngine CreatePredictionEngine(MLContext context, ITransformer model,
        FeatureSchemaVersion schemaVersion) => schemaVersion switch
    {
        FeatureSchemaVersion.BaselineV1 => new ModelPredictionEngine<ModelInput>(
            context.Model.CreatePredictionEngine<ModelInput, ModelOutput>(model), features => new ModelInput { Features = features }),
        FeatureSchemaVersion.MaterialV2 => new ModelPredictionEngine<ModelInput799>(
            context.Model.CreatePredictionEngine<ModelInput799, ModelOutput>(model), features => new ModelInput799 { Features = features }),
        FeatureSchemaVersion.PawnStructureV3 => new ModelPredictionEngine<ModelInput823>(
            context.Model.CreatePredictionEngine<ModelInput823, ModelOutput>(model), features => new ModelInput823 { Features = features }),
        FeatureSchemaVersion.FullV4 => new ModelPredictionEngine<ModelInput857>(
            context.Model.CreatePredictionEngine<ModelInput857, ModelOutput>(model), features => new ModelInput857 { Features = features }),
        _ => throw new ArgumentOutOfRangeException(nameof(schemaVersion))
    };
}

public sealed record MoveCandidate(ChessMove Move, float ScoreCentipawns);
public sealed record PositionAnalysis(IReadOnlyList<MoveCandidate> BestMoves, MateSearchResult MateSearch);

internal interface IModelPredictionEngine : IDisposable
{
    float Predict(float[] features);
}

internal sealed class ModelPredictionEngine<TInput>(
    PredictionEngine<TInput, ModelOutput> engine,
    Func<float[], TInput> inputFactory) : IModelPredictionEngine
    where TInput : class
{
    public float Predict(float[] features) => engine.Predict(inputFactory(features)).Score;
    public void Dispose() => engine.Dispose();
}

public sealed class ModelInput
{
    [VectorType(FeatureExtractor.FeatureCount)]
    public float[] Features { get; set; } = [];
}

public sealed class ModelInput799
{
    [VectorType(FeatureExtractor.MaterialV2FeatureCount)]
    public float[] Features { get; set; } = [];
}

public sealed class ModelInput823
{
    [VectorType(FeatureExtractor.PawnStructureV3FeatureCount)]
    public float[] Features { get; set; } = [];
}

public sealed class ModelInput857
{
    [VectorType(FeatureExtractor.FullV4FeatureCount)]
    public float[] Features { get; set; } = [];
}

public sealed class ModelOutput
{
    [ColumnName("Score")]
    public float Score { get; set; }
}

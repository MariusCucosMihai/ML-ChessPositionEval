using System.Text;
using ChessEval.Core;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace ChessEval.ML;

public sealed class PositionEvaluator : IDisposable
{
    // shortcut: fixed depth and node budget, increase after measuring latency on target devices.
    private const int SearchNodeLimit = 20_000;
    private const int SearchDepthLimit = 3;
    private const float MateScore = 100_000f;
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
            var context = new SearchContext(SearchNodeLimit, cancellationToken);
            var positionPath = new Dictionary<string, int>(StringComparer.Ordinal);
            var rootKey = GetSearchKey(position);
            positionPath[rootKey] = 1;
            IReadOnlyList<MoveCandidate> completed = [];

            for (var depth = 1; depth <= SearchDepthLimit; depth++)
            {
                var legalMoves = OrderMoves(position, position.GetLegalMoves());
                if (legalMoves.Count == 0)
                    return [];
                var candidates = new List<MoveCandidate>(legalMoves.Count);
                foreach (var move in legalMoves)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (!context.Visit()) break;
                    var child = position.ApplyMove(move);
                    var key = GetSearchKey(child);
                    positionPath.TryGetValue(key, out var repetitions);
                    positionPath[key] = repetitions + 1;
                    if (!Search(child, depth - 1, 1, float.NegativeInfinity, float.PositiveInfinity,
                            positionPath, context, out var score))
                    {
                        RemoveSearchKey(positionPath, key, repetitions);
                        break;
                    }
                    RemoveSearchKey(positionPath, key, repetitions);
                    candidates.Add(new MoveCandidate(move, score));
                }

                if (context.Exhausted) break;
                completed = candidates
                    .OrderByDescending(candidate => position.SideToMove == PieceColor.White
                        ? candidate.ScoreCentipawns
                        : -candidate.ScoreCentipawns)
                    .Take(3)
                    .ToArray();
            }

            return completed;
        }
    }

    private bool Search(ChessPosition position, int depth, int ply, float alpha, float beta,
        Dictionary<string, int> path, SearchContext context, out float score)
    {
        score = 0;
        if (!context.Visit()) return false;
        context.CancellationToken.ThrowIfCancellationRequested();
        var moves = OrderMoves(position, position.GetLegalMoves());
        if (moves.Count == 0)
        {
            score = !position.IsInCheck() ? 0 :
                position.SideToMove == PieceColor.White ? -MateScore + ply : MateScore - ply;
            return true;
        }

        var key = GetSearchKey(position);
        if (position.HalfmoveClock >= 100 || path.GetValueOrDefault(key) >= 3)
            return true;
        if (depth == 0)
        {
            score = PredictCentipawnsLocked(position);
            return true;
        }

        var maximizing = position.SideToMove == PieceColor.White;
        score = maximizing ? float.NegativeInfinity : float.PositiveInfinity;
        foreach (var move in moves)
        {
            var child = position.ApplyMove(move);
            var childKey = GetSearchKey(child);
            path.TryGetValue(childKey, out var repetitions);
            path[childKey] = repetitions + 1;
            var completed = Search(child, depth - 1, ply + 1, alpha, beta, path, context, out var childScore);
            RemoveSearchKey(path, childKey, repetitions);
            if (!completed) return false;

            if (maximizing)
            {
                score = Math.Max(score, childScore);
                alpha = Math.Max(alpha, score);
            }
            else
            {
                score = Math.Min(score, childScore);
                beta = Math.Min(beta, score);
            }
            if (alpha >= beta) break;
        }

        return true;
    }

    private static IReadOnlyList<ChessMove> OrderMoves(ChessPosition position, IReadOnlyList<ChessMove> moves) =>
        moves.OrderByDescending(move =>
        {
            var target = position.GetPieceAt(move.To);
            var attacker = position.GetPieceAt(move.From);
            var capture = target is null ? 0 : PieceValue(target.Type) * 10 - PieceValue(attacker!.Type);
            if (target is null && attacker?.Type == PieceType.Pawn && position.EnPassantSquare == move.To)
                capture = PieceValue(PieceType.Pawn) * 10 - PieceValue(PieceType.Pawn);
            return capture + (move.Promotion is { } promotion ? 10_000 + PieceValue(promotion) : 0);
        }).ToArray();

    private static int PieceValue(PieceType type) => type switch
    {
        PieceType.Pawn => 100,
        PieceType.Knight or PieceType.Bishop => 300,
        PieceType.Rook => 500,
        PieceType.Queen => 900,
        _ => 0
    };

    private static string GetSearchKey(ChessPosition position)
    {
        var key = new StringBuilder(70);
        for (var square = 0; square < 64; square++)
        {
            var piece = position.GetPieceAt(square);
            key.Append(piece is null ? '.' : (char)('A' + (int)piece.Type + (piece.Color == PieceColor.Black ? 6 : 0)));
        }
        return key.Append((int)position.SideToMove).Append((int)position.CastlingRights)
            .Append(position.EnPassantSquare ?? -1).ToString();
    }

    private static void RemoveSearchKey(Dictionary<string, int> path, string key, int occurrences)
    {
        if (occurrences == 0) path.Remove(key);
        else path[key] = occurrences;
    }

    private sealed class SearchContext(int nodeLimit, CancellationToken cancellationToken)
    {
        public CancellationToken CancellationToken { get; } = cancellationToken;
        public bool Exhausted { get; private set; }
        private int Nodes { get; set; }

        public bool Visit()
        {
            CancellationToken.ThrowIfCancellationRequested();
            if (++Nodes <= nodeLimit) return true;
            Exhausted = true;
            return false;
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

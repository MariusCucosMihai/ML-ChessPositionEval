using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace ChessEval.Core;

public sealed record ChessMovePolicyRecommendation(
    ChessMove Move,
    double SuccessRate,
    double SampleWeight,
    int Observations);

public sealed class ChessMovePolicy
{
    private readonly Dictionary<PolicyKey, MoveStatistics> _moves = [];
    private readonly double[] _featureScores = new double[FeatureCount];
    private const int FeatureCount = 12;

    public long ObservationCount { get; private set; }
    public int GameCount { get; private set; }

    public void ObserveGame(string moveSequence, PieceColor? winner)
    {
        ArgumentNullException.ThrowIfNull(moveSequence);
        var position = FenParser.Parse("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        var observations = new List<(ChessPosition Position, ChessMove Move, double Score)>();

        foreach (var token in ChessOpeningBook.GetMoveTokens(moveSequence))
        {
            var move = ChessOpeningBook.ParseSan(position, token);
            var score = winner is null ? 0.5
                : winner == position.SideToMove ? 1d
                : 0d;
            observations.Add((position, move, score));
            position = position.ApplyMove(move);
        }

        if (observations.Count == 0) return;
        foreach (var observation in observations)
        {
            Observe(observation.Position, observation.Move, observation.Score, 1d, trainTraits: false);
            LearnObservedChoice(observation.Position, observation.Move,
                winner is null ? 1d : winner == observation.Position.SideToMove ? 1.05d : 0.95d);
        }
        GameCount++;
    }

    public void Observe(ChessPosition position, ChessMove move, double successRate, double weight = 1d)
        => Observe(position, move, successRate, weight, trainTraits: true);

    private void Observe(ChessPosition position, ChessMove move, double successRate, double weight, bool trainTraits)
    {
        ArgumentNullException.ThrowIfNull(position);
        if (!double.IsFinite(successRate) || successRate is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(successRate));
        if (!double.IsFinite(weight) || weight <= 0)
            throw new ArgumentOutOfRangeException(nameof(weight));
        if (!position.GetLegalMoves(move.From).Contains(move))
            throw new ArgumentException("The policy move is not legal in this position.", nameof(move));

        var key = new PolicyKey(GetPositionHash(position), move);
        _moves.TryGetValue(key, out var statistics);
        statistics.Add(successRate, weight);
        _moves[key] = statistics;
        ObservationCount++;

        // Learn move traits across positions so the policy can rank unseen boards.
        if (trainTraits)
        {
            var features = GetMoveFeatures(position, move);
            for (var i = 0; i < features.Length; i++)
                _featureScores[i] += (successRate - 0.5) * weight * features[i];
        }
    }

    public IReadOnlyList<ChessMovePolicyRecommendation> Recommend(
        ChessPosition position,
        int maximumCount = 5)
    {
        ArgumentNullException.ThrowIfNull(position);
        if (maximumCount <= 0) throw new ArgumentOutOfRangeException(nameof(maximumCount));
        var positionHash = GetPositionHash(position);
        return position.GetLegalMoves()
            .Select(move => (Move: move, Found: _moves.TryGetValue(new PolicyKey(positionHash, move), out var statistics), Statistics: statistics,
                Score: GetMoveFeatures(position, move).Select((value, index) => value * _featureScores[index]).Sum()))
            .Where(candidate => candidate.Found || candidate.Score != 0)
            .Select(candidate =>
            {
                return new ChessMovePolicyRecommendation(
                    candidate.Move,
                    candidate.Found ? candidate.Statistics.WeightedSuccessRate : 0.5 + Math.Tanh(candidate.Score / Math.Max(1, ObservationCount)) * 0.25,
                    candidate.Found ? candidate.Statistics.Weight : 0,
                    candidate.Found ? candidate.Statistics.Observations : 0);
            })
            .OrderByDescending(recommendation => recommendation.SampleWeight > 0)
            .ThenByDescending(recommendation => recommendation.SuccessRate)
            .ThenByDescending(recommendation => recommendation.SampleWeight)
            .ThenBy(recommendation => recommendation.Move.From)
            .ThenBy(recommendation => recommendation.Move.To)
            .Take(maximumCount)
            .ToArray();
    }

    private static double[] GetMoveFeatures(ChessPosition position, ChessMove move)
    {
        var piece = position.GetPieceAt(move.From)!;
        var target = position.GetPieceAt(move.To);
        Func<int, int> center = square => 7 - Math.Abs(2 * (square % 8) - 7) - Math.Abs(2 * (square / 8) - 7);
        return [
            piece.Type == PieceType.Pawn ? 1 : 0, piece.Type == PieceType.Knight ? 1 : 0,
            piece.Type == PieceType.Bishop ? 1 : 0, piece.Type == PieceType.Rook ? 1 : 0,
            piece.Type == PieceType.Queen ? 1 : 0, piece.Type == PieceType.King ? 1 : 0,
            target is null ? 0 : 1, move.Promotion is null ? 0 : 1,
            center(move.To) / 7d, (piece.Color == PieceColor.White ? 1 : -1) * (move.To / 8 - move.From / 8) / 7d,
            move.From % 8 == 4 && (move.To % 8 == 2 || move.To % 8 == 6) && piece.Type == PieceType.King ? 1 : 0,
            0
        ];
    }

    private void LearnObservedChoice(ChessPosition position, ChessMove chosenMove, double weight)
    {
        var alternatives = position.GetLegalMoves();
        if (alternatives.Count < 2) return;
        var chosen = GetMoveFeatures(position, chosenMove);
        var average = new double[FeatureCount];
        foreach (var move in alternatives.Where(move => move != chosenMove))
        {
            var features = GetMoveFeatures(position, move);
            for (var index = 0; index < FeatureCount; index++) average[index] += features[index];
        }

        var count = alternatives.Count - 1;
        for (var index = 0; index < FeatureCount; index++)
            _featureScores[index] += 0.02 * weight * (chosen[index] - average[index] / count);
    }

    public static bool TryParseUciMove(string value, out ChessMove move)
    {
        move = default;
        if (value.Length is not (4 or 5) ||
            value[0] is < 'a' or > 'h' ||
            value[1] is < '1' or > '8' ||
            value[2] is < 'a' or > 'h' ||
            value[3] is < '1' or > '8')
            return false;

        PieceType? promotion = value.Length == 5
            ? char.ToLowerInvariant(value[4]) switch
            {
                'q' => PieceType.Queen,
                'r' => PieceType.Rook,
                'b' => PieceType.Bishop,
                'n' => PieceType.Knight,
                _ => null
            }
            : null;
        if (value.Length == 5 && promotion is null) return false;

        var from = (value[1] - '1') * 8 + value[0] - 'a';
        var to = (value[3] - '1') * 8 + value[2] - 'a';
        move = new ChessMove(from, to, promotion);
        return true;
    }

    private struct MoveStatistics
    {
        public double WeightedScore;
        public double Weight;
        public int Observations;
        public readonly double WeightedSuccessRate => (WeightedScore + 1d) / (Weight + 2d);

        public void Add(double successRate, double weight)
        {
            WeightedScore += successRate * weight;
            Weight += weight;
            Observations++;
        }
    }

    private static PositionHash GetPositionHash(ChessPosition position)
    {
        var bytes = SHA256.HashData(Encoding.UTF8.GetBytes(ChessOpeningBook.GetPositionKey(position)));
        return new PositionHash(
            BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(0, 8)),
            BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(8, 8)),
            BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(16, 8)),
            BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(24, 8)));
    }

    private readonly record struct PositionHash(ulong A, ulong B, ulong C, ulong D);
    private readonly record struct PolicyKey(PositionHash Position, ChessMove Move);
}

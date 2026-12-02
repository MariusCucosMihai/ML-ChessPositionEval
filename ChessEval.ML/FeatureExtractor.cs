using ChessEval.Core;

namespace ChessEval.ML;

public static class FeatureExtractor
{
    public const int FeatureCount = 782;
    private const int PieceFeatures = 12 * 64;

    public static float[] Extract(ChessPosition position)
    {
        ArgumentNullException.ThrowIfNull(position);
        var features = new float[FeatureCount];
        var board = position.GetBoardCopy();
        for (var square = 0; square < 64; square++)
        {
            var piece = board[square];
            if (piece is null) continue;
            var channel = (int)piece.Type * 2 + (int)piece.Color;
            features[channel * 64 + square] = 1f;
        }
        var index = PieceFeatures;
        features[index++] = position.SideToMove == PieceColor.White ? 1f : 0f;
        foreach (var right in new[] { CastlingRights.WhiteKingSide, CastlingRights.WhiteQueenSide, CastlingRights.BlackKingSide, CastlingRights.BlackQueenSide })
            features[index++] = (position.CastlingRights & right) != 0 ? 1f : 0f;
        if (position.EnPassantSquare is int ep) features[index + ep % 8] = 1f;
        index += 8;
        features[index] = Math.Min(position.HalfmoveClock, 100) / 100f;
        return features;
    }
}

using ChessEval.Core;

namespace ChessEval.ML;

public enum FeatureSchemaVersion
{
    BaselineV1 = 1,
    MaterialV2 = 2,
    PawnStructureV3 = 3,
    FullV4 = 4
}

public static class FeatureExtractor
{
    public const int FeatureCount = 782;
    public const int MaterialV2FeatureCount = 799;
    public const int PawnStructureV3FeatureCount = 823;
    public const int FullV4FeatureCount = 857;
    private const int PieceFeatures = 12 * 64;
    private static readonly (int File, int Rank)[] WhitePawnAttacks = [(-1, 1), (1, 1)];
    private static readonly (int File, int Rank)[] BlackPawnAttacks = [(-1, -1), (1, -1)];
    private static readonly (int File, int Rank)[] KnightAttacks =
        [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)];
    private static readonly (int File, int Rank)[] KingAttacks =
        [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];
    private static readonly (int File, int Rank)[] SlidingDirections =
        [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];
    private static readonly int[] PhaseWeights = [0, 1, 1, 2, 4, 0];

    public static float[] Extract(ChessPosition position) => Extract(position, FeatureSchemaVersion.BaselineV1);

    public static float[] Extract(ChessPosition position, FeatureSchemaVersion version)
    {
        ArgumentNullException.ThrowIfNull(position);
        if (!Enum.IsDefined(version)) throw new ArgumentOutOfRangeException(nameof(version));

        var featureCount = GetFeatureCount(version);
        var features = new float[featureCount];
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
        features[index++] = Math.Min(position.HalfmoveClock, 100) / 100f;
        if (version == FeatureSchemaVersion.BaselineV1) return features;

        Span<int> pieceCounts = stackalloc int[12];
        pieceCounts.Clear();
        for (var square = 0; square < 64; square++)
        {
            if (board[square] is { } piece)
                pieceCounts[(int)piece.Color * 6 + (int)piece.Type]++;
        }

        for (var color = 0; color < 2; color++)
            for (var piece = 0; piece < 6; piece++)
                features[index++] = pieceCounts[color * 6 + piece];
        for (var piece = 0; piece < 5; piece++)
            features[index++] = pieceCounts[(int)PieceColor.White * 6 + piece] - pieceCounts[(int)PieceColor.Black * 6 + piece];
        if (version == FeatureSchemaVersion.MaterialV2) return features;

        AddPawnStructureFeatures(board, features, ref index);
        if (version == FeatureSchemaVersion.PawnStructureV3) return features;

        AddMobilityAndCentralizationFeatures(board, features, ref index);
        AddRookFileFeatures(board, features, ref index);
        AddKingShieldFeatures(board, features, ref index);
        AddGamePhaseFeatures(pieceCounts, features, ref index);
        return features;
    }

    public static int GetFeatureCount(FeatureSchemaVersion version) => version switch
    {
        FeatureSchemaVersion.BaselineV1 => FeatureCount,
        FeatureSchemaVersion.MaterialV2 => MaterialV2FeatureCount,
        FeatureSchemaVersion.PawnStructureV3 => PawnStructureV3FeatureCount,
        FeatureSchemaVersion.FullV4 => FullV4FeatureCount,
        _ => throw new ArgumentOutOfRangeException(nameof(version))
    };

    private static void AddPawnStructureFeatures(ChessPiece?[] board, float[] features, ref int index)
    {
        Span<int> pawns = stackalloc int[16];
        pawns.Clear();
        for (var square = 0; square < 64; square++)
        {
            if (board[square] is { Type: PieceType.Pawn } pawn)
                pawns[(int)pawn.Color * 8 + square % 8]++;
        }

        for (var color = 0; color < 2; color++)
            for (var file = 0; file < 8; file++)
                features[index++] = pawns[color * 8 + file];

        for (var color = 0; color < 2; color++)
        {
            var doubled = 0;
            for (var file = 0; file < 8; file++)
                doubled += Math.Max(0, pawns[color * 8 + file] - 1);
            features[index++] = doubled;
        }

        for (var color = 0; color < 2; color++)
        {
            var isolated = 0;
            var passed = 0;
            var connected = 0;
            for (var square = 0; square < 64; square++)
            {
                if (board[square] is not { Type: PieceType.Pawn } pawn || (int)pawn.Color != color) continue;
                var file = square % 8;
                var rank = square / 8;
                if ((file == 0 || pawns[color * 8 + file - 1] == 0) && (file == 7 || pawns[color * 8 + file + 1] == 0))
                    isolated++;
                if (IsPassedPawn(board, file, rank, pawn.Color))
                    passed++;
                if (HasFriendlyPawn(board, file - 1, rank - 1, pawn.Color) ||
                    HasFriendlyPawn(board, file - 1, rank + 1, pawn.Color) ||
                    HasFriendlyPawn(board, file + 1, rank - 1, pawn.Color) ||
                    HasFriendlyPawn(board, file + 1, rank + 1, pawn.Color))
                    connected++;
            }
            features[index++] = isolated;
            features[index++] = passed;
            features[index++] = connected;
        }
    }

    private static void AddMobilityAndCentralizationFeatures(ChessPiece?[] board, float[] features, ref int index)
    {
        Span<int> mobility = stackalloc int[12];
        Span<float> centralization = stackalloc float[12];
        mobility.Clear();
        centralization.Clear();
        for (var square = 0; square < 64; square++)
        {
            if (board[square] is not { } piece) continue;
            var feature = (int)piece.Color * 6 + (int)piece.Type;
            mobility[feature] += CountGeometricAttacks(board, square, piece);
            var file = square % 8;
            var rank = square / 8;
            centralization[feature] +=
                1f - (Math.Abs(file - 3.5f) + Math.Abs(rank - 3.5f)) / 7f;
        }

        for (var color = 0; color < 2; color++)
            for (var piece = 0; piece < 6; piece++)
                features[index++] = mobility[color * 6 + piece];
        for (var color = 0; color < 2; color++)
            for (var piece = 0; piece < 6; piece++)
                features[index++] = centralization[color * 6 + piece];
    }

    private static void AddRookFileFeatures(ChessPiece?[] board, float[] features, ref int index)
    {
        for (var color = 0; color < 2; color++)
        {
            var open = 0;
            var semiOpen = 0;
            for (var file = 0; file < 8; file++)
            {
                var hasRook = false;
                var ownPawn = false;
                var enemyPawn = false;
                for (var rank = 0; rank < 8; rank++)
                {
                    if (board[rank * 8 + file] is not { } piece) continue;
                    if ((int)piece.Color == color && piece.Type == PieceType.Rook) hasRook = true;
                    if (piece.Type == PieceType.Pawn)
                    {
                        if ((int)piece.Color == color) ownPawn = true;
                        else enemyPawn = true;
                    }
                }
                if (!hasRook) continue;
                if (!ownPawn && !enemyPawn) open++;
                else if (!ownPawn) semiOpen++;
            }
            features[index++] = open;
            features[index++] = semiOpen;
        }
    }

    private static void AddKingShieldFeatures(ChessPiece?[] board, float[] features, ref int index)
    {
        for (var color = 0; color < 2; color++)
        {
            var kingSquare = -1;
            for (var square = 0; square < 64; square++)
            {
                if (board[square] is { Type: PieceType.King } king && (int)king.Color == color)
                {
                    kingSquare = square;
                    break;
                }
            }
            var immediate = 0;
            var distant = 0;
            if (kingSquare >= 0)
            {
                var file = kingSquare % 8;
                var rank = kingSquare / 8;
                var direction = color == (int)PieceColor.White ? 1 : -1;
                for (var deltaFile = -1; deltaFile <= 1; deltaFile++)
                {
                    if (HasFriendlyPawn(board, file + deltaFile, rank + direction, (PieceColor)color)) immediate++;
                    if (HasFriendlyPawn(board, file + deltaFile, rank + 2 * direction, (PieceColor)color)) distant++;
                }
            }
            features[index++] = immediate;
            features[index++] = distant;
        }
    }

    private static void AddGamePhaseFeatures(Span<int> pieceCounts, float[] features, ref int index)
    {
        var phasePoints = 0;
        for (var color = 0; color < 2; color++)
            for (var piece = 0; piece < 6; piece++)
                phasePoints += pieceCounts[color * 6 + piece] * PhaseWeights[piece];
        var phase = Math.Clamp(phasePoints / 24f, 0f, 1f);
        features[index++] = phase;
        features[index] = 1f - phase;
    }

    private static bool IsPassedPawn(ChessPiece?[] board, int file, int rank, PieceColor color)
    {
        var forward = color == PieceColor.White ? 1 : -1;
        for (var nextRank = rank + forward; (uint)nextRank < 8; nextRank += forward)
            for (var nextFile = Math.Max(0, file - 1); nextFile <= Math.Min(7, file + 1); nextFile++)
                if (board[nextRank * 8 + nextFile] is { Type: PieceType.Pawn } pawn && pawn.Color != color)
                    return false;
        return true;
    }

    private static bool HasFriendlyPawn(ChessPiece?[] board, int file, int rank, PieceColor color) =>
        (uint)file < 8 && (uint)rank < 8 &&
        board[rank * 8 + file] is { Type: PieceType.Pawn } pawn && pawn.Color == color;

    private static int CountGeometricAttacks(ChessPiece?[] board, int square, ChessPiece piece)
    {
        var file = square % 8;
        var rank = square / 8;
        var count = 0;
        if (piece.Type is PieceType.Pawn or PieceType.Knight or PieceType.King)
        {
            ReadOnlySpan<(int File, int Rank)> offsets = piece.Type switch
            {
                PieceType.Pawn => piece.Color == PieceColor.White ? WhitePawnAttacks : BlackPawnAttacks,
                PieceType.Knight => KnightAttacks,
                _ => KingAttacks
            };
            foreach (var (df, dr) in offsets)
                if (CanAttack(board, file + df, rank + dr, piece.Color)) count++;
        }
        if (piece.Type is PieceType.Bishop or PieceType.Rook or PieceType.Queen)
        {
            foreach (var (df, dr) in SlidingDirections)
            {
                var diagonal = df != 0 && dr != 0;
                if (piece.Type == PieceType.Bishop && !diagonal || piece.Type == PieceType.Rook && diagonal) continue;
                var targetFile = file + df;
                var targetRank = rank + dr;
                while ((uint)targetFile < 8 && (uint)targetRank < 8)
                {
                    if (board[targetRank * 8 + targetFile] is { } target)
                    {
                        if (target.Color != piece.Color) count++;
                        break;
                    }
                    count++;
                    targetFile += df;
                    targetRank += dr;
                }
            }
        }
        return count;
    }

    private static bool CanAttack(ChessPiece?[] board, int file, int rank, PieceColor color) =>
        (uint)file < 8 && (uint)rank < 8 &&
        (board[rank * 8 + file] is not { } target || target.Color != color);
}

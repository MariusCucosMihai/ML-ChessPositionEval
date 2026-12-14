namespace ChessEval.Core;

internal static class ChessRules
{
    private static readonly (int File, int Rank)[] KnightOffsets =
    [
        (-2, -1), (-2, 1), (-1, -2), (-1, 2),
        (1, -2), (1, 2), (2, -1), (2, 1)
    ];

    private static readonly (int File, int Rank)[] KingOffsets =
    [
        (-1, -1), (-1, 0), (-1, 1), (0, -1),
        (0, 1), (1, -1), (1, 0), (1, 1)
    ];

    private static readonly (int File, int Rank)[] BishopDirections =
        [(-1, -1), (-1, 1), (1, -1), (1, 1)];

    private static readonly (int File, int Rank)[] RookDirections =
        [(-1, 0), (1, 0), (0, -1), (0, 1)];

    public static IReadOnlyList<ChessMove> GetLegalMoves(ChessPosition position)
    {
        ArgumentNullException.ThrowIfNull(position);
        var legalMoves = new List<ChessMove>();
        for (var fromSquare = 0; fromSquare < 64; fromSquare++)
            legalMoves.AddRange(GetLegalMoves(position, fromSquare));
        return legalMoves;
    }

    public static bool IsInCheck(ChessPosition position, PieceColor color)
    {
        ArgumentNullException.ThrowIfNull(position);
        var kingSquare = FindKing(position, color);
        return kingSquare >= 0 && IsSquareAttacked(position, kingSquare, Opponent(color));
    }

    public static IReadOnlyList<ChessMove> GetLegalMoves(ChessPosition position, int fromSquare)
    {
        ArgumentNullException.ThrowIfNull(position);
        if ((uint)fromSquare >= 64) throw new ArgumentOutOfRangeException(nameof(fromSquare));
        var piece = position.GetPieceAt(fromSquare);
        if (piece is null || piece.Color != position.SideToMove) return [];

        var legalMoves = new List<ChessMove>();
        foreach (var move in GetPseudoLegalMoves(position, fromSquare, piece))
        {
            var next = ApplyUnchecked(position, move, piece);
            var kingSquare = FindKing(next, piece.Color);
            if (kingSquare >= 0 && !IsSquareAttacked(next, kingSquare, Opponent(piece.Color)))
                legalMoves.Add(move);
        }

        return legalMoves;
    }

    public static ChessPosition ApplyMove(ChessPosition position, ChessMove move)
    {
        ArgumentNullException.ThrowIfNull(position);
        if ((uint)move.From >= 64) throw new ArgumentOutOfRangeException(nameof(move));
        if ((uint)move.To >= 64) throw new ArgumentOutOfRangeException(nameof(move));

        var piece = position.GetPieceAt(move.From);
        if (piece is null || !GetLegalMoves(position, move.From).Contains(move))
            throw new ArgumentException("The selected move is not legal in this position.", nameof(move));

        return ApplyUnchecked(position, move, piece);
    }

    private static IEnumerable<ChessMove> GetPseudoLegalMoves(
        ChessPosition position, int from, ChessPiece piece)
    {
        var file = from % 8;
        var rank = from / 8;
        switch (piece.Type)
        {
            case PieceType.Pawn:
                foreach (var move in GetPawnMoves(position, from, file, rank, piece.Color))
                    yield return move;
                break;
            case PieceType.Knight:
                foreach (var offset in KnightOffsets)
                    if (TryAddStep(position, from, file + offset.File, rank + offset.Rank, piece.Color, out var move))
                        yield return move;
                break;
            case PieceType.Bishop:
                foreach (var move in GetSlidingMoves(position, from, file, rank, piece.Color, BishopDirections))
                    yield return move;
                break;
            case PieceType.Rook:
                foreach (var move in GetSlidingMoves(position, from, file, rank, piece.Color, RookDirections))
                    yield return move;
                break;
            case PieceType.Queen:
                foreach (var move in GetSlidingMoves(position, from, file, rank, piece.Color, BishopDirections))
                    yield return move;
                foreach (var move in GetSlidingMoves(position, from, file, rank, piece.Color, RookDirections))
                    yield return move;
                break;
            case PieceType.King:
                foreach (var offset in KingOffsets)
                    if (TryAddStep(position, from, file + offset.File, rank + offset.Rank, piece.Color, out var move))
                        yield return move;
                foreach (var move in GetCastlingMoves(position, from, piece.Color))
                    yield return move;
                break;
        }
    }

    private static IEnumerable<ChessMove> GetPawnMoves(
        ChessPosition position, int from, int file, int rank, PieceColor color)
    {
        var direction = color == PieceColor.White ? 1 : -1;
        var nextRank = rank + direction;
        if (IsOnBoard(file, nextRank) && position.GetPieceAt(file, nextRank) is null)
        {
            foreach (var move in AddPromotionVariants(from, nextRank * 8 + file, nextRank, color))
                yield return move;

            var startRank = color == PieceColor.White ? 1 : 6;
            var doubleRank = rank + 2 * direction;
            if (rank == startRank && position.GetPieceAt(file, doubleRank) is null)
                yield return new ChessMove(from, doubleRank * 8 + file);
        }

        for (var fileOffset = -1; fileOffset <= 1; fileOffset += 2)
        {
            var targetFile = file + fileOffset;
            if (!IsOnBoard(targetFile, nextRank)) continue;
            var target = nextRank * 8 + targetFile;
            var targetPiece = position.GetPieceAt(target);
            var isEnPassant = position.EnPassantSquare == target &&
                              targetPiece is null &&
                              position.GetPieceAt(target - direction * 8) is
                                  { Type: PieceType.Pawn } capturedPawn &&
                              capturedPawn.Color != color;
            if ((targetPiece is not null && targetPiece.Color != color && targetPiece.Type != PieceType.King) ||
                isEnPassant)
            {
                foreach (var move in AddPromotionVariants(from, target, nextRank, color))
                    yield return move;
            }
        }
    }

    private static IEnumerable<ChessMove> AddPromotionVariants(int from, int to, int rank, PieceColor color)
    {
        var promotionRank = color == PieceColor.White ? 7 : 0;
        if (rank != promotionRank)
        {
            yield return new ChessMove(from, to);
            yield break;
        }

        yield return new ChessMove(from, to, PieceType.Queen);
        yield return new ChessMove(from, to, PieceType.Rook);
        yield return new ChessMove(from, to, PieceType.Bishop);
        yield return new ChessMove(from, to, PieceType.Knight);
    }

    private static IEnumerable<ChessMove> GetSlidingMoves(
        ChessPosition position, int from, int file, int rank, PieceColor color,
        IEnumerable<(int File, int Rank)> directions)
    {
        foreach (var direction in directions)
        {
            var targetFile = file + direction.File;
            var targetRank = rank + direction.Rank;
            while (IsOnBoard(targetFile, targetRank))
            {
                var targetPiece = position.GetPieceAt(targetFile, targetRank);
                if (targetPiece is null)
                {
                    yield return new ChessMove(from, targetRank * 8 + targetFile);
                }
                else
                {
                    if (targetPiece.Color != color && targetPiece.Type != PieceType.King)
                        yield return new ChessMove(from, targetRank * 8 + targetFile);
                    break;
                }

                targetFile += direction.File;
                targetRank += direction.Rank;
            }
        }
    }

    private static bool TryAddStep(
        ChessPosition position, int from, int file, int rank, PieceColor color, out ChessMove move)
    {
        move = default;
        if (!IsOnBoard(file, rank)) return false;
        var target = position.GetPieceAt(file, rank);
        if (target is not null && (target.Color == color || target.Type == PieceType.King)) return false;
        move = new ChessMove(from, rank * 8 + file);
        return true;
    }

    private static IEnumerable<ChessMove> GetCastlingMoves(
        ChessPosition position, int kingFrom, PieceColor color)
    {
        var homeRank = color == PieceColor.White ? 0 : 7;
        if (kingFrom != homeRank * 8 + 4 ||
            position.GetPieceAt(kingFrom) is not { Type: PieceType.King, Color: var kingColor } ||
            kingColor != color ||
            IsSquareAttacked(position, kingFrom, Opponent(color)))
            yield break;

        var kingSide = color == PieceColor.White
            ? CastlingRights.WhiteKingSide
            : CastlingRights.BlackKingSide;
        var queenSide = color == PieceColor.White
            ? CastlingRights.WhiteQueenSide
            : CastlingRights.BlackQueenSide;
        var rookType = PieceType.Rook;
        var opponent = Opponent(color);

        if (position.CastlingRights.HasFlag(kingSide) &&
            position.GetPieceAt(7, homeRank) is { Type: var kingRook, Color: var kingRookColor } &&
            kingRook == rookType && kingRookColor == color &&
            position.GetPieceAt(5, homeRank) is null &&
            position.GetPieceAt(6, homeRank) is null &&
            !IsSquareAttacked(position, homeRank * 8 + 5, opponent) &&
            !IsSquareAttacked(position, homeRank * 8 + 6, opponent))
            yield return new ChessMove(kingFrom, homeRank * 8 + 6);

        if (position.CastlingRights.HasFlag(queenSide) &&
            position.GetPieceAt(0, homeRank) is { Type: var queenRook, Color: var queenRookColor } &&
            queenRook == rookType && queenRookColor == color &&
            position.GetPieceAt(1, homeRank) is null &&
            position.GetPieceAt(2, homeRank) is null &&
            position.GetPieceAt(3, homeRank) is null &&
            !IsSquareAttacked(position, homeRank * 8 + 3, opponent) &&
            !IsSquareAttacked(position, homeRank * 8 + 2, opponent))
            yield return new ChessMove(kingFrom, homeRank * 8 + 2);
    }

    private static ChessPosition ApplyUnchecked(ChessPosition position, ChessMove move, ChessPiece movingPiece)
    {
        var board = position.GetBoardCopy();
        var capturedPiece = board[move.To];
        board[move.From] = null;
        if (movingPiece.Type == PieceType.Pawn && position.EnPassantSquare == move.To &&
            move.From % 8 != move.To % 8 && capturedPiece is null)
        {
            var capturedSquare = move.To + (movingPiece.Color == PieceColor.White ? -8 : 8);
            capturedPiece = board[capturedSquare];
            board[capturedSquare] = null;
        }

        board[move.To] = new ChessPiece(move.Promotion ?? movingPiece.Type, movingPiece.Color);

        if (movingPiece.Type == PieceType.King && Math.Abs(move.To % 8 - move.From % 8) == 2)
        {
            var rank = move.From / 8;
            var rookFrom = move.To % 8 == 6 ? rank * 8 + 7 : rank * 8;
            var rookTo = move.To % 8 == 6 ? rank * 8 + 5 : rank * 8 + 3;
            board[rookTo] = board[rookFrom];
            board[rookFrom] = null;
        }

        var rights = position.CastlingRights;
        if (movingPiece.Type == PieceType.King)
            rights &= movingPiece.Color == PieceColor.White
                ? ~(CastlingRights.WhiteKingSide | CastlingRights.WhiteQueenSide)
                : ~(CastlingRights.BlackKingSide | CastlingRights.BlackQueenSide);
        rights = RemoveRookRight(rights, move.From, movingPiece);
        if (capturedPiece is not null) rights = RemoveRookRight(rights, move.To, capturedPiece);

        int? enPassant = movingPiece.Type == PieceType.Pawn && Math.Abs(move.To - move.From) == 16
            ? (move.To + move.From) / 2
            : null;
        var halfmove = movingPiece.Type == PieceType.Pawn || capturedPiece is not null
            ? 0
            : position.HalfmoveClock + 1;
        var fullmove = position.FullmoveNumber + (position.SideToMove == PieceColor.Black ? 1 : 0);

        return new ChessPosition(board, Opponent(position.SideToMove), rights, enPassant, halfmove, fullmove);
    }

    private static CastlingRights RemoveRookRight(
        CastlingRights rights, int square, ChessPiece piece)
    {
        if (piece.Type != PieceType.Rook) return rights;
        return (square, piece.Color) switch
        {
            (0, PieceColor.White) => rights & ~CastlingRights.WhiteQueenSide,
            (7, PieceColor.White) => rights & ~CastlingRights.WhiteKingSide,
            (56, PieceColor.Black) => rights & ~CastlingRights.BlackQueenSide,
            (63, PieceColor.Black) => rights & ~CastlingRights.BlackKingSide,
            _ => rights
        };
    }

    private static bool IsSquareAttacked(ChessPosition position, int square, PieceColor attacker)
    {
        var file = square % 8;
        var rank = square / 8;
        var pawnSourceRank = rank + (attacker == PieceColor.White ? -1 : 1);
        for (var fileOffset = -1; fileOffset <= 1; fileOffset += 2)
        {
            var pawnFile = file + fileOffset;
            if (IsOnBoard(pawnFile, pawnSourceRank) &&
                position.GetPieceAt(pawnFile, pawnSourceRank) is
                    { Type: PieceType.Pawn, Color: var pawnColor } &&
                pawnColor == attacker)
                return true;
        }

        foreach (var offset in KnightOffsets)
        {
            var knightFile = file + offset.File;
            var knightRank = rank + offset.Rank;
            if (IsOnBoard(knightFile, knightRank) &&
                position.GetPieceAt(knightFile, knightRank) is
                    { Type: PieceType.Knight, Color: var knightColor } &&
                knightColor == attacker)
                return true;
        }

        foreach (var offset in KingOffsets)
        {
            var kingFile = file + offset.File;
            var kingRank = rank + offset.Rank;
            if (IsOnBoard(kingFile, kingRank) &&
                position.GetPieceAt(kingFile, kingRank) is
                    { Type: PieceType.King, Color: var kingColor } &&
                kingColor == attacker)
                return true;
        }

        return IsAttackedAlong(position, file, rank, attacker, BishopDirections, PieceType.Bishop) ||
               IsAttackedAlong(position, file, rank, attacker, RookDirections, PieceType.Rook);
    }

    private static bool IsAttackedAlong(
        ChessPosition position, int file, int rank, PieceColor attacker,
        IEnumerable<(int File, int Rank)> directions, PieceType slider)
    {
        foreach (var direction in directions)
        {
            var targetFile = file + direction.File;
            var targetRank = rank + direction.Rank;
            while (IsOnBoard(targetFile, targetRank))
            {
                var piece = position.GetPieceAt(targetFile, targetRank);
                if (piece is not null)
                {
                    if (piece.Color == attacker &&
                        (piece.Type == slider || piece.Type == PieceType.Queen))
                        return true;
                    break;
                }

                targetFile += direction.File;
                targetRank += direction.Rank;
            }
        }

        return false;
    }

    private static int FindKing(ChessPosition position, PieceColor color)
    {
        for (var square = 0; square < 64; square++)
            if (position.GetPieceAt(square) is { Type: PieceType.King, Color: var kingColor } &&
                kingColor == color)
                return square;
        return -1;
    }

    private static bool IsOnBoard(int file, int rank) => (uint)file < 8 && (uint)rank < 8;
    private static PieceColor Opponent(PieceColor color) =>
        color == PieceColor.White ? PieceColor.Black : PieceColor.White;
}

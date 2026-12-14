namespace ChessEval.Core;

/// <summary>Immutable chess position. Squares use a1=0 through h8=63.</summary>
public sealed class ChessPosition
{
    private readonly ChessPiece?[] _board;

    public PieceColor SideToMove { get; }
    public CastlingRights CastlingRights { get; }
    public int? EnPassantSquare { get; }
    public int HalfmoveClock { get; }
    public int FullmoveNumber { get; }

    internal ChessPosition(ChessPiece?[] board, PieceColor sideToMove, CastlingRights castlingRights,
        int? enPassantSquare, int halfmoveClock, int fullmoveNumber)
    {
        if (board.Length != 64) throw new ArgumentException("La scacchiera deve contenere 64 caselle.", nameof(board));
        _board = (ChessPiece?[])board.Clone();
        SideToMove = sideToMove;
        CastlingRights = castlingRights;
        EnPassantSquare = enPassantSquare;
        HalfmoveClock = halfmoveClock;
        FullmoveNumber = fullmoveNumber;
    }

    public ChessPiece? GetPieceAt(int square)
    {
        if ((uint)square >= 64) throw new ArgumentOutOfRangeException(nameof(square));
        return _board[square];
    }

    public ChessPiece? GetPieceAt(int file, int rank)
    {
        if ((uint)file >= 8) throw new ArgumentOutOfRangeException(nameof(file));
        if ((uint)rank >= 8) throw new ArgumentOutOfRangeException(nameof(rank));
        return _board[rank * 8 + file];
    }

    public ChessPiece?[] GetBoardCopy() => (ChessPiece?[])_board.Clone();

    public IReadOnlyList<ChessMove> GetLegalMoves(int fromSquare) =>
        ChessRules.GetLegalMoves(this, fromSquare);

    public IReadOnlyList<ChessMove> GetLegalMoves() =>
        ChessRules.GetLegalMoves(this);

    public bool IsInCheck() =>
        ChessRules.IsInCheck(this, SideToMove);

    public ChessPosition ApplyMove(ChessMove move) =>
        ChessRules.ApplyMove(this, move);
}

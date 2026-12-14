namespace ChessEval.Core;

public readonly record struct ChessMove(int From, int To, PieceType? Promotion = null);

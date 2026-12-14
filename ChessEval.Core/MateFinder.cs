namespace ChessEval.Core;

public sealed record ForcedMateResult(ChessMove FirstMove, int MovesToMate, int NodesSearched);
public sealed record MateSearchResult(ForcedMateResult? ForcedMate, bool SearchCompleted, int NodesSearched);

public static class MateFinder
{
    private const int MaximumNodesPerDepth = 80_000;

    public static MateSearchResult FindForcedMate(
        ChessPosition position, int maximumMoves = 3, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(position);
        if (maximumMoves is < 1 or > 3)
            throw new ArgumentOutOfRangeException(nameof(maximumMoves), "The supported search depth is 1 to 3 moves.");

        var attacker = position.SideToMove;
        var path = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            [GetPositionKey(position)] = 1
        };
        var nodes = 0;
        for (var movesToMate = 1; movesToMate <= maximumMoves; movesToMate++)
        {
            var budget = new SearchBudget(MaximumNodesPerDepth, cancellationToken);
            if (TryForceMate(position, attacker, movesToMate * 2 - 1, path, budget, out var firstMove))
            {
                var searchedNodes = nodes + budget.Nodes;
                return new MateSearchResult(
                    new ForcedMateResult(firstMove, movesToMate, searchedNodes), true, searchedNodes);
            }

            nodes += budget.Nodes;
            if (budget.Exhausted) return new MateSearchResult(null, false, nodes);
        }

        return new MateSearchResult(null, true, nodes);
    }

    private static bool TryForceMate(
        ChessPosition position,
        PieceColor attacker,
        int pliesRemaining,
        Dictionary<string, int> path,
        SearchBudget budget,
        out ChessMove firstMove)
    {
        firstMove = default;
        budget.Visit();
        if (budget.Exhausted) return false;
        var legalMoves = position.GetLegalMoves();
        if (legalMoves.Count == 0)
            return position.IsInCheck() && position.SideToMove != attacker;
        if (position.HalfmoveClock >= 100 || IsInsufficientMaterial(position))
            return false;
        if (pliesRemaining == 0)
            return false;

        if (position.SideToMove == attacker)
        {
            foreach (var move in legalMoves)
            {
                var child = position.ApplyMove(move);
                var key = GetPositionKey(child);
                if (path.TryGetValue(key, out var occurrences) && occurrences >= 2)
                    continue;

                path[key] = occurrences + 1;
                var forced = TryForceMate(child, attacker, pliesRemaining - 1, path, budget, out _);
                RemoveFromPath(path, key, occurrences);
                if (!forced)
                {
                    if (budget.Exhausted) return false;
                    continue;
                }

                firstMove = move;
                return true;
            }

            return false;
        }

        foreach (var move in legalMoves)
        {
            var child = position.ApplyMove(move);
            var key = GetPositionKey(child);
            if (path.TryGetValue(key, out var occurrences) && occurrences >= 2)
                return false;

            path[key] = occurrences + 1;
            var forced = TryForceMate(child, attacker, pliesRemaining - 1, path, budget, out _);
            RemoveFromPath(path, key, occurrences);
            if (!forced) return false;
            if (budget.Exhausted) return false;
        }

        return true;
    }

    private static bool IsInsufficientMaterial(ChessPosition position)
    {
        var minorCount = 0;
        var bishopCount = 0;
        var bishopsOnLightSquares = false;
        var bishopsOnDarkSquares = false;
        for (var square = 0; square < 64; square++)
        {
            if (position.GetPieceAt(square) is not { } piece || piece.Type == PieceType.King)
                continue;
            if (piece.Type is PieceType.Pawn or PieceType.Rook or PieceType.Queen)
                return false;
            minorCount++;
            if (piece.Type == PieceType.Bishop)
            {
                bishopCount++;
                if ((square % 8 + square / 8) % 2 == 0) bishopsOnLightSquares = true;
                else bishopsOnDarkSquares = true;
            }
        }

        return minorCount <= 1 ||
               (minorCount == bishopCount && (!bishopsOnLightSquares || !bishopsOnDarkSquares));
    }

    private static string GetPositionKey(ChessPosition position)
    {
        var key = new System.Text.StringBuilder(80);
        for (var square = 0; square < 64; square++)
        {
            var piece = position.GetPieceAt(square);
            key.Append(piece is null ? '.' : (piece.Color == PieceColor.White ? 'w' : 'b'))
                .Append(piece is null ? '.' : (char)('A' + (int)piece.Type));
        }

        key.Append(position.SideToMove == PieceColor.White ? 'w' : 'b')
            .Append((int)position.CastlingRights)
            .Append(position.EnPassantSquare ?? -1);
        return key.ToString();
    }

    private static void RemoveFromPath(Dictionary<string, int> path, string key, int occurrences)
    {
        if (occurrences == 0) path.Remove(key);
        else path[key] = occurrences;
    }

    private sealed class SearchBudget(int maximumNodes, CancellationToken cancellationToken)
    {
        public int Nodes { get; private set; }
        public bool Exhausted { get; private set; }

        public void Visit()
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (++Nodes > maximumNodes)
                Exhausted = true;
        }
    }
}

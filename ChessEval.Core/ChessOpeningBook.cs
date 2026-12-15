namespace ChessEval.Core;

public sealed record ChessOpeningSuggestion(string Eco, string Name, ChessMove? NextMove, int Ply);

public sealed class ChessOpeningBook
{
    private readonly Dictionary<string, List<ChessOpeningSuggestion>> _positions = new(StringComparer.Ordinal);
    private readonly HashSet<string> _openings = new(StringComparer.Ordinal);

    public int OpeningCount => _openings.Count;
    public int InvalidLineCount { get; private set; }

    public ChessOpeningBook(IEnumerable<string> rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        foreach (var row in rows)
            AddRow(row);
    }

    public IReadOnlyList<ChessOpeningSuggestion> Find(ChessPosition position)
    {
        ArgumentNullException.ThrowIfNull(position);
        if (!_positions.TryGetValue(GetPositionKey(position), out var matches))
            return [];

        return matches
            .OrderByDescending(match => match.Ply)
            .ThenBy(match => match.Name, StringComparer.Ordinal)
            .GroupBy(match => (match.Eco, match.Name))
            .Select(group => group.First())
            .ToArray();
    }

    private void AddRow(string row)
    {
        var fields = row.TrimStart('\uFEFF').Split('\t', 3);
        if (fields.Length != 3 || fields[0] == "eco")
            return;

        var eco = fields[0].Trim();
        var name = fields[1].Trim();
        if (eco.Length == 0 || name.Length == 0)
            return;

        try
        {
            var position = FenParser.Parse("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            var ply = 0;
            foreach (var token in GetMoveTokens(fields[2]))
            {
                var move = ParseSan(position, token);
                AddPosition(position, new ChessOpeningSuggestion(eco, name, move, ply));
                position = position.ApplyMove(move);
                ply++;
            }

            if (ply > 0)
            {
                AddPosition(position, new ChessOpeningSuggestion(eco, name, null, ply));
                _openings.Add($"{eco}\t{name}");
            }
        }
        catch (Exception exception) when (exception is FormatException or ArgumentException or InvalidOperationException)
        {
            InvalidLineCount++;
        }
    }

    private void AddPosition(ChessPosition position, ChessOpeningSuggestion suggestion)
    {
        var key = GetPositionKey(position);
        if (!_positions.TryGetValue(key, out var matches))
        {
            matches = [];
            _positions.Add(key, matches);
        }

        matches.Add(suggestion);
    }

    internal static IEnumerable<string> GetMoveTokens(string pgn)
    {
        foreach (var rawToken in pgn.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
        {
            var token = rawToken.Trim();
            if (token.Length == 0 || token.StartsWith('{') || token.StartsWith('(') || token.StartsWith(')'))
                continue;

            if (char.IsDigit(token[0]) && token.Contains('.'))
            {
                var lastDot = token.LastIndexOf('.');
                token = token[(lastDot + 1)..];
                if (token.Length == 0)
                    continue;
            }

            if (token is "1-0" or "0-1" or "1/2-1/2" or "*")
                continue;

            yield return token;
        }
    }

    internal static ChessMove ParseSan(ChessPosition position, string san)
    {
        san = san.TrimEnd('!', '?', '+', '#');
        var homeRank = position.SideToMove == PieceColor.White ? 0 : 7;
        if (san is "O-O" or "0-0")
            return FindUniqueMove(position, move => move.From == homeRank * 8 + 4 && move.To == homeRank * 8 + 6);
        if (san is "O-O-O" or "0-0-0")
            return FindUniqueMove(position, move => move.From == homeRank * 8 + 4 && move.To == homeRank * 8 + 2);

        PieceType? promotion = null;
        var promotionMarker = san.LastIndexOf('=');
        if (promotionMarker >= 0)
        {
            promotion = ParsePieceType(san[(promotionMarker + 1)..]);
            san = san[..promotionMarker];
        }

        if (san.Length < 2)
            throw new FormatException($"Invalid SAN move: {san}");

        var destinationText = san[^2..];
        if (destinationText[0] is < 'a' or > 'h' || destinationText[1] is < '1' or > '8')
            throw new FormatException($"Invalid SAN destination: {san}");
        var destination = (destinationText[1] - '1') * 8 + destinationText[0] - 'a';
        var prefix = san[..^2].Replace("x", "", StringComparison.Ordinal);
        var pieceType = PieceType.Pawn;
        if (prefix.Length > 0 && TryParsePieceType(prefix[0], out var parsedPiece))
        {
            pieceType = parsedPiece;
            prefix = prefix[1..];
        }

        return FindUniqueMove(position, move =>
        {
            var piece = position.GetPieceAt(move.From);
            return piece?.Type == pieceType &&
                   move.To == destination &&
                   (promotion is null || move.Promotion == promotion) &&
                   HasValidDisambiguation(prefix, move.From);
        });
    }

    private static ChessMove FindUniqueMove(ChessPosition position, Func<ChessMove, bool> predicate)
    {
        var candidates = position.GetLegalMoves().Where(predicate).Take(2).ToArray();
        return candidates.Length == 1
            ? candidates[0]
            : throw new FormatException("SAN move does not identify exactly one legal move.");
    }

    private static bool HasValidDisambiguation(string prefix, int fromSquare)
    {
        foreach (var symbol in prefix)
        {
            if (symbol is >= 'a' and <= 'h' && symbol - 'a' != fromSquare % 8)
                return false;
            if (symbol is >= '1' and <= '8' && symbol - '1' != fromSquare / 8)
                return false;
            if (symbol is not (>= 'a' and <= 'h') and not (>= '1' and <= '8'))
                return false;
        }

        return true;
    }

    private static PieceType ParsePieceType(string symbol) =>
        symbol.Length == 1 && TryParsePieceType(symbol[0], out var pieceType)
            ? pieceType
            : throw new FormatException($"Invalid promotion piece: {symbol}");

    private static bool TryParsePieceType(char symbol, out PieceType pieceType)
    {
        pieceType = symbol switch
        {
            'K' => PieceType.King,
            'Q' => PieceType.Queen,
            'R' => PieceType.Rook,
            'B' => PieceType.Bishop,
            'N' => PieceType.Knight,
            _ => (PieceType)(-1)
        };
        return (int)pieceType >= 0;
    }

    internal static string GetPositionKey(ChessPosition position)
    {
        Span<char> board = stackalloc char[64];
        for (var square = 0; square < board.Length; square++)
        {
            var piece = position.GetPieceAt(square);
            board[square] = piece is null
                ? '.'
                : PieceSymbol(piece.Type, piece.Color);
        }

        return new string(board) +
               (position.SideToMove == PieceColor.White ? "|w|" : "|b|") +
               (int)position.CastlingRights + "|" +
               (GetLegalEnPassantSquare(position)?.ToString(
                    System.Globalization.CultureInfo.InvariantCulture) ?? "-");
    }

    private static int? GetLegalEnPassantSquare(ChessPosition position)
    {
        if (position.EnPassantSquare is not int target)
            return null;

        var targetFile = target % 8;
        var sourceRank = target / 8 + (position.SideToMove == PieceColor.White ? -1 : 1);
        if ((uint)sourceRank >= 8)
            return null;

        for (var fileOffset = -1; fileOffset <= 1; fileOffset += 2)
        {
            var sourceFile = targetFile + fileOffset;
            if ((uint)sourceFile >= 8)
                continue;

            var source = sourceRank * 8 + sourceFile;
            if (position.GetPieceAt(source) is { Type: PieceType.Pawn, Color: var color } &&
                color == position.SideToMove &&
                position.GetLegalMoves(source).Any(move => move.To == target))
                return target;
        }

        return null;
    }

    private static char PieceSymbol(PieceType type, PieceColor color)
    {
        var symbol = type switch
        {
            PieceType.Pawn => 'p',
            PieceType.Knight => 'n',
            PieceType.Bishop => 'b',
            PieceType.Rook => 'r',
            PieceType.Queen => 'q',
            _ => 'k'
        };
        return color == PieceColor.White ? char.ToUpperInvariant(symbol) : symbol;
    }
}

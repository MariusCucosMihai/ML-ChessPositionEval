using System.Globalization;

namespace ChessEval.Core;

public static class FenParser
{
    public static ChessPosition Parse(string fen)
    {
        if (string.IsNullOrWhiteSpace(fen)) throw new FormatException("La FEN è vuota.");
        var fields = fen.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        if (fields.Length != 6) throw new FormatException("La FEN deve contenere esattamente 6 campi.");

        var board = new ChessPiece?[64];
        var ranks = fields[0].Split('/');
        if (ranks.Length != 8) throw new FormatException("La scacchiera FEN deve contenere 8 traverse.");
        for (var fenRank = 0; fenRank < 8; fenRank++)
        {
            var file = 0;
            var previousWasDigit = false;
            foreach (var symbol in ranks[fenRank])
            {
                if (symbol is >= '1' and <= '8')
                {
                    if (previousWasDigit) throw new FormatException($"La traversa {8 - fenRank} contiene cifre adiacenti non valide.");
                    file += symbol - '0';
                    if (file > 8) throw new FormatException($"La traversa {8 - fenRank} supera 8 caselle.");
                    previousWasDigit = true;
                }
                else
                {
                    if (file >= 8) throw new FormatException($"La traversa {8 - fenRank} supera 8 caselle.");
                    var (type, color) = symbol switch
                    {
                        'P' => (PieceType.Pawn, PieceColor.White), 'N' => (PieceType.Knight, PieceColor.White),
                        'B' => (PieceType.Bishop, PieceColor.White), 'R' => (PieceType.Rook, PieceColor.White),
                        'Q' => (PieceType.Queen, PieceColor.White), 'K' => (PieceType.King, PieceColor.White),
                        'p' => (PieceType.Pawn, PieceColor.Black), 'n' => (PieceType.Knight, PieceColor.Black),
                        'b' => (PieceType.Bishop, PieceColor.Black), 'r' => (PieceType.Rook, PieceColor.Black),
                        'q' => (PieceType.Queen, PieceColor.Black), 'k' => (PieceType.King, PieceColor.Black),
                        _ => throw new FormatException($"Simbolo di pezzo non valido: '{symbol}'.")
                    };
                    if (file >= 8) throw new FormatException($"La traversa {8 - fenRank} supera 8 caselle.");
                    board[(7 - fenRank) * 8 + file] = new ChessPiece(type, color);
                    file++;
                    previousWasDigit = false;
                }
            }
            if (file != 8) throw new FormatException($"La traversa {8 - fenRank} contiene {file} caselle, attese 8.");
        }

        var side = fields[1] switch { "w" => PieceColor.White, "b" => PieceColor.Black, _ => throw new FormatException("Il turno deve essere 'w' oppure 'b'.") };
        var rights = CastlingRights.None;
        if (fields[2] != "-")
        {
            foreach (var right in fields[2])
            {
                var flag = right switch
                {
                    'K' => CastlingRights.WhiteKingSide, 'Q' => CastlingRights.WhiteQueenSide,
                    'k' => CastlingRights.BlackKingSide, 'q' => CastlingRights.BlackQueenSide,
                    _ => throw new FormatException($"Diritto di arrocco non valido: '{right}'.")
                };
                if ((rights & flag) != 0) throw new FormatException("I diritti di arrocco contengono duplicati.");
                rights |= flag;
            }
        }

        int? ep = null;
        if (fields[3] != "-")
        {
            var value = fields[3];
            if (value.Length != 2 || value[0] is < 'a' or > 'h' || value[1] is < '1' or > '8')
                throw new FormatException("La casella en passant deve essere '-' oppure una casella valida, ad esempio e3.");
            var rank = value[1] - '1';
            if ((side == PieceColor.White && rank != 5) || (side == PieceColor.Black && rank != 2))
                throw new FormatException("La traversa en passant non è coerente con il turno.");
            ep = rank * 8 + value[0] - 'a';
        }

        if (!int.TryParse(fields[4], NumberStyles.None, CultureInfo.InvariantCulture, out var halfmove) || halfmove < 0)
            throw new FormatException("Halfmove clock non valido: deve essere un intero non negativo.");
        if (!int.TryParse(fields[5], NumberStyles.None, CultureInfo.InvariantCulture, out var fullmove) || fullmove < 1)
            throw new FormatException("Fullmove number non valido: deve essere un intero positivo.");
        return new ChessPosition(board, side, rights, ep, halfmove, fullmove);
    }
}

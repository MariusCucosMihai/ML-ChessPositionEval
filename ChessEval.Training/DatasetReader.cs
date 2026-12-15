namespace ChessEval.Training;

public readonly record struct DatasetRow(string Fen, string Evaluation);

public static class DatasetReader
{
    public static bool TryParseRow(string? line, out DatasetRow row)
    {
        row = default;
        if (string.IsNullOrEmpty(line)) return false;
        var comma = line.IndexOf(',');
        if (comma <= 0 || comma == line.Length - 1) return false;
        var fen = line[..comma].Trim();
        var secondComma = line.IndexOf(',', comma + 1);
        var evaluation = (secondComma < 0
            ? line[(comma + 1)..]
            : line[(comma + 1)..secondComma]).Trim();
        if (fen.Length == 0 || evaluation.Length == 0) return false;
        row = new DatasetRow(fen, evaluation);
        return true;
    }

    public static StreamReader Open(string path)
    {
        var reader = new StreamReader(path, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true, bufferSize: 1024 * 1024);
        var header = reader.ReadLine();
        var normalizedHeader = header?.Trim();
        if (!string.Equals(normalizedHeader, "FEN,Evaluation", StringComparison.OrdinalIgnoreCase) &&
            !string.Equals(normalizedHeader, "FEN,Evaluation,Move", StringComparison.OrdinalIgnoreCase))
        {
            reader.Dispose();
            throw new FormatException("Invalid CSV header: expected FEN,Evaluation with an optional Move column.");
        }
        return reader;
    }
}

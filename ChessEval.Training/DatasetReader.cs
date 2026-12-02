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
        var evaluation = line[(comma + 1)..].Trim();
        if (fen.Length == 0 || evaluation.Length == 0) return false;
        row = new DatasetRow(fen, evaluation);
        return true;
    }

    public static StreamReader Open(string path)
    {
        var reader = new StreamReader(path, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true, bufferSize: 1024 * 1024);
        var header = reader.ReadLine();
        if (!string.Equals(header?.Trim(), "FEN,Evaluation", StringComparison.OrdinalIgnoreCase))
        {
            reader.Dispose();
            throw new FormatException("Intestazione CSV non valida: attese le colonne FEN,Evaluation.");
        }
        return reader;
    }
}

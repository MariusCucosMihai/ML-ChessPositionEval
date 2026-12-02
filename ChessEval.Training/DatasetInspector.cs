using System.Globalization;

namespace ChessEval.Training;

public sealed class DatasetInspectionResult
{
    public long RowsRead { get; internal set; }
    public long InvalidRows { get; internal set; }
    public long NumericRows { get; internal set; }
    public int? MinimumEvaluation { get; internal set; }
    public int? MaximumEvaluation { get; internal set; }
    public long ExtremeEvaluations { get; internal set; }
    public long PositiveMates { get; internal set; }
    public long NegativeMates { get; internal set; }
    public long ZeroMates { get; internal set; }
    public List<string> ExtremeExamples { get; } = [];
    public List<string> ZeroMateExamples { get; } = [];
}

public static class DatasetInspector
{
    public static DatasetInspectionResult Inspect(string path, long maxRows = 100_000, int examplesLimit = 5)
    {
        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException("Specificare il percorso del dataset.", nameof(path));
        if (!File.Exists(path)) throw new FileNotFoundException($"Dataset non trovato: {path}", path);
        if (maxRows < 0) throw new ArgumentOutOfRangeException(nameof(maxRows), "Il limite di righe non può essere negativo.");
        if (examplesLimit < 0) throw new ArgumentOutOfRangeException(nameof(examplesLimit));

        using var reader = new StreamReader(path);
        var header = reader.ReadLine();
        if (header is null || !string.Equals(header.Trim(), "FEN,Evaluation", StringComparison.OrdinalIgnoreCase))
            throw new FormatException("Intestazione CSV non valida: attese le colonne FEN,Evaluation.");

        var result = new DatasetInspectionResult();
        string? line;
        while (result.RowsRead < maxRows && (line = reader.ReadLine()) is not null)
        {
            result.RowsRead++;
            var comma = line.IndexOf(',');
            if (comma <= 0 || comma == line.Length - 1) { result.InvalidRows++; continue; }
            var fen = line[..comma].Trim();
            var evaluation = line[(comma + 1)..].Trim();
            if (fen.Length == 0) { result.InvalidRows++; continue; }

            if (int.TryParse(evaluation, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var value))
            {
                result.NumericRows++;
                result.MinimumEvaluation = result.MinimumEvaluation is null ? value : Math.Min(result.MinimumEvaluation.Value, value);
                result.MaximumEvaluation = result.MaximumEvaluation is null ? value : Math.Max(result.MaximumEvaluation.Value, value);
                if (Math.Abs((long)value) >= 1000)
                {
                    result.ExtremeEvaluations++;
                    if (result.ExtremeExamples.Count < examplesLimit) result.ExtremeExamples.Add($"{evaluation} CP | {fen}");
                }
            }
            else if (TryParseMate(evaluation, out var mate))
            {
                if (mate > 0) result.PositiveMates++;
                else if (mate < 0) result.NegativeMates++;
                else
                {
                    result.ZeroMates++;
                    if (result.ZeroMateExamples.Count < examplesLimit) result.ZeroMateExamples.Add($"{evaluation} | {fen}");
                }
            }
            else result.InvalidRows++;
        }
        return result;
    }

    private static bool TryParseMate(string value, out int mate)
    {
        mate = 0;
        return value.Length > 1 && value[0] == '#' &&
               int.TryParse(value.AsSpan(1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out mate);
    }
}

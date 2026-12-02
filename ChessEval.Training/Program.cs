using ChessEval.Training;
using System.Globalization;

var path = args.Length > 0 ? args[0] : Path.Combine("data", "raw", "chessData.csv");
var maxRows = 100_000L;
if (args.Length > 1 && (!long.TryParse(args[1], NumberStyles.None, CultureInfo.InvariantCulture, out maxRows) || maxRows < 0))
{
    Console.Error.WriteLine("Il secondo argomento deve essere un numero di righe non negativo.");
    return 2;
}

try
{
    var report = DatasetInspector.Inspect(path, maxRows);
    Console.WriteLine("Ispezione dataset scacchistico");
    Console.WriteLine($"File: {Path.GetFullPath(path)}");
    Console.WriteLine($"Righe analizzate: {report.RowsRead:N0}");
    Console.WriteLine($"Righe non valide: {report.InvalidRows:N0}");
    Console.WriteLine($"Valutazioni numeriche: {report.NumericRows:N0}");
    Console.WriteLine($"Intervallo CP: {(report.MinimumEvaluation?.ToString(CultureInfo.InvariantCulture) ?? "n/d")} .. {(report.MaximumEvaluation?.ToString(CultureInfo.InvariantCulture) ?? "n/d")}");
    Console.WriteLine($"Valutazioni estreme (|CP| >= 1000): {report.ExtremeEvaluations:N0}");
    Console.WriteLine($"Matti positivi: {report.PositiveMates:N0}; negativi: {report.NegativeMates:N0}; zero: {report.ZeroMates:N0}");
    PrintExamples("Esempi valutazioni estreme", report.ExtremeExamples);
    PrintExamples("Esempi mate zero", report.ZeroMateExamples);
    return 0;
}
catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or FormatException or ArgumentException)
{
    Console.Error.WriteLine($"Errore: {exception.Message}");
    return 1;
}

static void PrintExamples(string title, IReadOnlyList<string> examples)
{
    Console.WriteLine($"{title}:");
    if (examples.Count == 0) Console.WriteLine("  (nessuno)");
    else foreach (var example in examples) Console.WriteLine($"  {example}");
}

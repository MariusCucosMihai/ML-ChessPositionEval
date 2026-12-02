using System.Globalization;
using ChessEval.Training;

var path = args.Length > 0 ? args[0] : Path.Combine("data", "raw", "chessData.csv");
long? maxRows = 100_000;
if (args.Length > 1)
{
    if (string.Equals(args[1], "all", StringComparison.OrdinalIgnoreCase)) maxRows = null;
    else if (!long.TryParse(args[1], NumberStyles.None, CultureInfo.InvariantCulture, out var parsed) || parsed < 0)
    {
        Console.Error.WriteLine("Il secondo argomento deve essere 'all' oppure un numero di righe non negativo.");
        return 2;
    }
    else maxRows = parsed;
}

using var cancellation = new CancellationTokenSource();
Console.CancelKeyPress += (_, eventArgs) =>
{
    eventArgs.Cancel = true;
    cancellation.Cancel();
    Console.Error.WriteLine("Interruzione richiesta: arresto dopo la riga corrente...");
};

try
{
    var file = new FileInfo(path);
    Console.WriteLine("Ispezione streaming del dataset Chess Evaluations");
    Console.WriteLine($"File: {file.FullName}");
    Console.WriteLine($"Dimensione: {file.Length / 1024d / 1024d:N1} MiB");
    Console.WriteLine(maxRows.HasValue ? $"Limite: {maxRows.Value:N0} righe" : "Limite: file completo");
    var report = DatasetInspector.Inspect(path, maxRows, progress: progress =>
    {
        var pct = progress.FileBytes == 0 ? 100 : progress.BytesRead * 100d / progress.FileBytes;
        Console.WriteLine($"Avanzamento: {progress.Rows:N0} righe ({pct:N1}%)");
    }, cancellationToken: cancellation.Token);
    PrintReport(report);
    return 0;
}
catch (OperationCanceledException)
{
    Console.Error.WriteLine("Analisi interrotta. Nessun file di report parziale è stato scritto.");
    return 130;
}
catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or FormatException or ArgumentException)
{
    Console.Error.WriteLine($"Errore: {exception.Message}");
    return 1;
}

static void PrintReport(DatasetInspectionResult result)
{
    static string Number(double? value) => value?.ToString("N2", CultureInfo.InvariantCulture) ?? "n/d";
    var rows = Math.Max(1L, result.RowsRead);
    Console.WriteLine("\n== Qualità e conteggi ==");
    Console.WriteLine($"Righe dati analizzate: {result.RowsRead:N0}");
    Console.WriteLine($"Valutazioni CP: {result.Centipawns.NumericCount:N0}");
    Console.WriteLine($"Valutazioni mate: {result.MateCount:N0}");
    Console.WriteLine($"Righe con almeno un problema CSV/etichetta/FEN: {result.InvalidRows:N0}");
    Console.WriteLine($"Righe CSV malformate: {result.InvalidCsvRows:N0}; etichette non valide: {result.InvalidLabels:N0}");
    Console.WriteLine($"FEN strutturalmente valide: {result.ValidFens:N0} ({result.ValidFens * 100d / rows:N3}%)");
    Console.WriteLine($"FEN strutturalmente non valide: {result.InvalidFens:N0}");
    Console.WriteLine($"Posizioni senza almeno un re: {result.PositionsMissingAtLeastOneKing:N0}; senza entrambi: {result.PositionsMissingBothKings:N0}");
    Console.WriteLine($"Pedoni sulla prima/ottava traversa (anomalia): {result.PawnsOnBackRank:N0}");
    Console.WriteLine($"Duplicati FEN probabili (Bloom, non esatti): {result.ProbableDuplicateFens:N0}; falsi positivi teorici stimati: {result.BloomEstimatedFalsePositiveRate:E2} (frazione)");

    Console.WriteLine("\n== Turno e stato FEN (solo FEN strutturalmente valide) ==");
    Console.WriteLine($"Bianco al tratto: {result.WhiteToMove:N0}; Nero al tratto: {result.BlackToMove:N0}");
    Console.WriteLine($"En passant presente: {result.EnPassantPresent:N0}; assente: {result.EnPassantAbsent:N0}");
    Console.WriteLine("Diritti di arrocco:");
    foreach (var pair in result.CastlingDistribution.Where(pair => pair.Value > 0))
        Console.WriteLine($"  {pair.Key}: {pair.Value:N0}");

    var cp = result.Centipawns;
    Console.WriteLine("\n== Etichette CP ==");
    Console.WriteLine($"Min/max esatti: {cp.Minimum?.ToString(CultureInfo.InvariantCulture) ?? "n/d"} / {cp.Maximum?.ToString(CultureInfo.InvariantCulture) ?? "n/d"}");
    Console.WriteLine($"Media esatta: {Number(cp.NumericCount == 0 ? null : cp.Mean)} CP");
    Console.WriteLine($"Deviazione standard popolazione esatta: {Number(cp.NumericCount == 0 ? null : cp.StandardDeviation)} CP");
    Console.WriteLine($"Mediana e percentili: stime da reservoir ({cp.PercentileSampleCount:N0} campioni, seed 42)");
    foreach (var percentile in new[] { 1, 5, 25, 50, 75, 95, 99 })
        Console.WriteLine($"  P{percentile}: {Number(cp.ApproximatePercentile(percentile))} CP");
    Console.WriteLine($"Valori con |CP| >= 1000 (esatto): {cp.ExtremeCount:N0}");
    Console.WriteLine("Distribuzione CP (conteggi esatti):");
    foreach (var pair in cp.Buckets) Console.WriteLine($"  {pair.Key}: {pair.Value:N0}");
    Console.WriteLine("CP raggruppati per lato al tratto (medie esatte, quantili campionati):");
    PrintSideStats("Bianco", result.WhiteToMoveCentipawns);
    PrintSideStats("Nero", result.BlackToMoveCentipawns);

    Console.WriteLine("\n== Etichette mate ==");
    Console.WriteLine($"Positivi: {result.PositiveMates:N0}; negativi: {result.NegativeMates:N0}; zero: {result.ZeroMates:N0}");
    Console.WriteLine($"Distanza non-zero min/max: {result.MinimumMateDistance?.ToString(CultureInfo.InvariantCulture) ?? "n/d"} / {result.MaximumMateDistance?.ToString(CultureInfo.InvariantCulture) ?? "n/d"}");
    Console.WriteLine("Distribuzione delle distanze (conteggi esatti):");
    foreach (var pair in result.MateDistanceDistribution) Console.WriteLine($"  {pair.Key}: {pair.Value:N0}");
    PrintExamples("Esempi CP estremi", result.ExtremeExamples);
    PrintExamples("Esempi mate", result.MateExamples);
    PrintExamples("Esempi mate zero", result.MateZeroExamples);
    PrintExamples("Esempi mate a distanza >= 32", result.ExtremeMateExamples);
    PrintExamples("Esempi anomalie", result.InvalidExamples);
}

static void PrintSideStats(string side, DatasetStatistics stats)
{
    var mean = stats.NumericCount == 0 ? "n/d" : stats.Mean.ToString("N2", CultureInfo.InvariantCulture);
    var median = stats.ApproximatePercentile(50)?.ToString("N2", CultureInfo.InvariantCulture) ?? "n/d";
    Console.WriteLine($"  {side}: n={stats.NumericCount:N0}, media={mean} CP, positivi={stats.PositiveCount:N0}, negativi={stats.NegativeCount:N0}, mediana≈{median} CP");
}

static void PrintExamples(string title, IReadOnlyList<string> examples)
{
    Console.WriteLine($"{title}:");
    if (examples.Count == 0) Console.WriteLine("  (nessuno)");
    else foreach (var example in examples) Console.WriteLine($"  {example}");
}

using System.Diagnostics;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using ChessEval.Core;

namespace ChessEval.Training;

public sealed class DatasetPreprocessingOptions
{
    public int Seed { get; init; } = 42;
    public int SampleDivisor { get; init; } = DatasetPartitioner.DefaultSampleDivisor;
    public string OutputRoot { get; init; } = Path.Combine("data", "processed");
}

public sealed class DatasetManifest
{
    public int FormatVersion { get; init; } = 1;
    public required string DatasetFingerprint { get; init; }
    public required string SourceFileName { get; init; }
    public required int Seed { get; init; }
    public required int SampleDivisor { get; init; }
    public required string TrainingFile { get; init; }
    public required string ValidationFile { get; init; }
    public required long RowsRead { get; init; }
    public required long TrainingRecords { get; init; }
    public required long ValidationRecords { get; init; }
    public required long TestSourceRowsIsolated { get; init; }
    public required long MalformedCsvRecords { get; init; }
    public required long InvalidLabels { get; init; }
    public required long InvalidFens { get; init; }
    public required long MateLabelsExcluded { get; init; }
    public required long PreprocessingDurationMilliseconds { get; init; }
    public required long PeakWorkingSetBytes { get; init; }
}

public sealed record DatasetPreprocessingResult(string DatasetDirectory, DatasetManifest Manifest);

public static class DatasetPreprocessor
{
    private const string TrainingDataFile = "training.bin";
    private const string ValidationDataFile = "validation.bin";
    private const string ManifestFile = "manifest.json";
    private const int MaximumFenByteLength = 256;
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };

    public static long EstimateStorageBytes(string inputPath)
    {
        var sourceBytes = new FileInfo(inputPath).Length;
        return checked((long)Math.Ceiling(sourceBytes * 1.25));
    }

    public static DatasetPreprocessingResult Process(
        string inputPath,
        DatasetPreprocessingOptions options,
        Action<DatasetProgress>? progress = null,
        CancellationToken cancellationToken = default) =>
        Process([inputPath], options, progress, cancellationToken);

    public static long EstimateStorageBytes(IEnumerable<string> inputPaths)
    {
        ArgumentNullException.ThrowIfNull(inputPaths);
        var sourceBytes = inputPaths.Sum(path => new FileInfo(path).Length);
        return checked((long)Math.Ceiling(sourceBytes * 1.25));
    }

    public static DatasetPreprocessingResult Process(
        IReadOnlyList<string> inputPaths,
        DatasetPreprocessingOptions options,
        Action<DatasetProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputPaths);
        ArgumentNullException.ThrowIfNull(options);
        if (inputPaths.Count == 0) throw new ArgumentException("At least one dataset source is required.", nameof(inputPaths));
        foreach (var inputPath in inputPaths)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(inputPath);
            if (!File.Exists(inputPath)) throw new FileNotFoundException("Dataset source not found.", inputPath);
        }
        if (options.Seed < 0) throw new ArgumentOutOfRangeException(nameof(options.Seed), "Seed must be non-negative.");
        if (options.SampleDivisor <= 0) throw new ArgumentOutOfRangeException(nameof(options.SampleDivisor));
        ArgumentException.ThrowIfNullOrWhiteSpace(options.OutputRoot);

        var stopwatch = Stopwatch.StartNew();
        var fingerprint = ComputeFingerprint(inputPaths, cancellationToken);
        var datasetDirectory = CreateUniqueDirectory(options.OutputRoot, fingerprint, options.Seed);
        try
        {
            var totalBytes = inputPaths.Sum(path => new FileInfo(path).Length);
            long completedBytes = 0;
            long rowIndex = 0;
            long trainingCount = 0;
            long validationCount = 0;
            long isolatedTestRows = 0;
            long malformedCsv = 0;
            long invalidLabels = 0;
            long invalidFens = 0;
            long excludedMates = 0;

            using var trainingWriter = new DatasetBinaryWriter(Path.Combine(datasetDirectory, TrainingDataFile), includePriority: true);
            using var validationWriter = new DatasetBinaryWriter(Path.Combine(datasetDirectory, ValidationDataFile), includePriority: false);
            foreach (var inputPath in inputPaths)
            {
                using var input = DatasetReader.Open(inputPath);
                string? line;
                while ((line = input.ReadLine()) is not null)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var currentIndex = rowIndex++;
                    var partition = DatasetPartitioner.GetPartition(currentIndex, options.Seed);
                    if (partition == DatasetPartition.Test)
                    {
                        isolatedTestRows++;
                        continue;
                    }

                    if (options.SampleDivisor > 1 && DatasetPartitioner.GetTrainingPriority(currentIndex, options.Seed) % (uint)options.SampleDivisor != 0)
                        continue;
                    if (!DatasetReader.TryParseRow(line, out var row))
                    {
                        malformedCsv++;
                        continue;
                    }
                    if (!EvaluationParser.TryParse(row.Evaluation, out var label))
                    {
                        invalidLabels++;
                        continue;
                    }
                    if (label.Kind != EvaluationKind.Centipawn)
                    {
                        excludedMates++;
                        continue;
                    }

                    try
                    {
                        _ = FenParser.Parse(row.Fen);
                    }
                    catch (FormatException)
                    {
                        invalidFens++;
                        continue;
                    }

                    if (partition == DatasetPartition.Training)
                    {
                        trainingWriter.Write(DatasetPartitioner.GetTrainingPriority(currentIndex, options.Seed), label.Value, row.Fen);
                        trainingCount++;
                    }
                    else
                    {
                        validationWriter.Write(0, label.Value, row.Fen);
                        validationCount++;
                    }

                    if ((rowIndex & 0x3FFFF) == 0)
                    {
                        var bytesRead = completedBytes + input.BaseStream.Position;
                        progress?.Invoke(new DatasetProgress(rowIndex, Math.Min(totalBytes, bytesRead), totalBytes));
                    }
                }

                completedBytes += new FileInfo(inputPath).Length;
            }

            trainingWriter.Dispose();
            validationWriter.Dispose();
            stopwatch.Stop();
            var process = System.Diagnostics.Process.GetCurrentProcess();
            process.Refresh();
            var manifest = new DatasetManifest
            {
                DatasetFingerprint = fingerprint,
                SourceFileName = string.Join(";", inputPaths.Select(Path.GetFileName)),
                Seed = options.Seed,
                SampleDivisor = options.SampleDivisor,
                TrainingFile = TrainingDataFile,
                ValidationFile = ValidationDataFile,
                RowsRead = rowIndex,
                TrainingRecords = trainingCount,
                ValidationRecords = validationCount,
                TestSourceRowsIsolated = isolatedTestRows,
                MalformedCsvRecords = malformedCsv,
                InvalidLabels = invalidLabels,
                InvalidFens = invalidFens,
                MateLabelsExcluded = excludedMates,
                PreprocessingDurationMilliseconds = stopwatch.ElapsedMilliseconds,
                PeakWorkingSetBytes = process.PeakWorkingSet64
            };
            File.WriteAllText(Path.Combine(datasetDirectory, ManifestFile), JsonSerializer.Serialize(manifest, JsonOptions));
            return new DatasetPreprocessingResult(datasetDirectory, manifest);
        }
        catch
        {
            if (Directory.Exists(datasetDirectory)) Directory.Delete(datasetDirectory, recursive: true);
            throw;
        }
    }

    public static DatasetManifest LoadManifest(string datasetDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(datasetDirectory);
        var manifestPath = Path.Combine(datasetDirectory, ManifestFile);
        if (!File.Exists(manifestPath)) throw new FileNotFoundException("Processed dataset manifest not found.", manifestPath);
        var manifest = JsonSerializer.Deserialize<DatasetManifest>(File.ReadAllText(manifestPath))
            ?? throw new FormatException("Processed dataset manifest is empty.");
        if (manifest.FormatVersion != 1) throw new FormatException($"Unsupported processed dataset version {manifest.FormatVersion}.");
        if (!File.Exists(Path.Combine(datasetDirectory, manifest.TrainingFile)) ||
            !File.Exists(Path.Combine(datasetDirectory, manifest.ValidationFile)))
            throw new FileNotFoundException("A processed training or validation partition is missing.");
        return manifest;
    }

    private static string ComputeFingerprint(IReadOnlyList<string> paths, CancellationToken cancellationToken)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = new byte[1024 * 1024];
        foreach (var path in paths)
        {
            if (paths.Count > 1)
                hash.AppendData(Encoding.UTF8.GetBytes(Path.GetFileName(path) + "\0"));
            using var stream = File.OpenRead(path);
            int read;
            while ((read = stream.Read(buffer, 0, buffer.Length)) > 0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                hash.AppendData(buffer, 0, read);
            }
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    private static string CreateUniqueDirectory(string outputRoot, string fingerprint, int seed)
    {
        Directory.CreateDirectory(outputRoot);
        var prefix = Path.Combine(outputRoot, $"chesscp-{fingerprint[..12]}-seed-{seed}");
        for (var suffix = 1; ; suffix++)
        {
            var candidate = suffix == 1 ? prefix : $"{prefix}-{suffix}";
            if (Directory.Exists(candidate) || File.Exists(candidate)) continue;
            try
            {
                Directory.CreateDirectory(candidate);
                return candidate;
            }
            catch (IOException) when (Directory.Exists(candidate))
            {
            }
        }
    }

    private sealed class DatasetBinaryWriter : IDisposable
    {
        private readonly BinaryWriter _writer;

        public DatasetBinaryWriter(string path, bool includePriority)
        {
            IncludePriority = includePriority;
            var file = File.Create(path);
            _writer = new BinaryWriter(new DeflateStream(file, CompressionLevel.Fastest), Encoding.UTF8, leaveOpen: false);
            _writer.Write(Encoding.ASCII.GetBytes("CEV1"));
        }

        private bool IncludePriority { get; }

        public void Write(ulong priority, int target, string fen)
        {
            if (IncludePriority) _writer.Write(priority);
            var bytes = Encoding.UTF8.GetBytes(fen);
            if (bytes.Length > MaximumFenByteLength) throw new FormatException($"FEN exceeds {MaximumFenByteLength} encoded bytes.");
            _writer.Write((ushort)bytes.Length);
            _writer.Write(bytes);
            _writer.Write(target);
        }

        public void Dispose() => _writer.Dispose();
    }

    internal sealed class DatasetBinaryReader : IDisposable
    {
        private readonly BinaryReader _reader;
        private readonly bool _hasPriority;
        private readonly byte[] _priorityBytes = new byte[sizeof(ulong)];
        private readonly byte[] _lengthBytes = new byte[sizeof(ushort)];
        private readonly byte[] _targetBytes = new byte[sizeof(int)];
        private bool _finished;

        public DatasetBinaryReader(string path, bool hasPriority)
        {
            _hasPriority = hasPriority;
            var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            _reader = new BinaryReader(new DeflateStream(file, CompressionMode.Decompress), Encoding.UTF8, leaveOpen: false);
            if (!_reader.ReadBytes(4).SequenceEqual(Encoding.ASCII.GetBytes("CEV1")))
                throw new FormatException($"Unsupported compact dataset format: {path}");
        }

        public bool TryRead(out ulong priority, out int target, out string fen)
        {
            priority = 0;
            target = 0;
            fen = string.Empty;
            if (_finished) return false;
            var firstByte = _reader.BaseStream.ReadByte();
            if (firstByte < 0)
            {
                _finished = true;
                return false;
            }
            if (_hasPriority)
            {
                _priorityBytes[0] = (byte)firstByte;
                ReadExactly(_reader.BaseStream, _priorityBytes.AsSpan(1));
                priority = BitConverter.ToUInt64(_priorityBytes);
                firstByte = _reader.BaseStream.ReadByte();
                if (firstByte < 0) throw new EndOfStreamException("Truncated compact dataset record.");
            }

            _lengthBytes[0] = (byte)firstByte;
            ReadExactly(_reader.BaseStream, _lengthBytes.AsSpan(1));
            var length = BitConverter.ToUInt16(_lengthBytes);
            if (length is 0 or > MaximumFenByteLength) throw new FormatException("Invalid FEN length in compact dataset.");
            var bytes = new byte[length];
            ReadExactly(_reader.BaseStream, bytes);
            fen = Encoding.UTF8.GetString(bytes);
            ReadExactly(_reader.BaseStream, _targetBytes);
            target = BitConverter.ToInt32(_targetBytes);
            return true;
        }

        public void Dispose() => _reader.Dispose();

        private static void ReadExactly(Stream stream, Span<byte> destination)
        {
            var totalRead = 0;
            while (totalRead < destination.Length)
            {
                var read = stream.Read(destination[totalRead..]);
                if (read == 0) throw new EndOfStreamException("Truncated compact dataset record.");
                totalRead += read;
            }
        }
    }
}

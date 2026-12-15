using System.Security.Cryptography;
using System.Text.Json;
using ChessEval.ML;

namespace ChessEval.Training;

public sealed record ModelArtifactManifest(
    string ModelVersion,
    int FeatureSchemaVersion,
    int FeatureCount,
    string TrainingDatasetFingerprint,
    TrainingConfiguration TrainingConfiguration,
    DateTimeOffset TrainingTimestampUtc,
    string ModelFilename,
    string ModelSha256);

public sealed record VerifiedModelArtifact(
    string ModelPath,
    ModelArtifactManifest Manifest,
    ModelTrainer.ModelSchemaMetadata Schema);

public static class ModelArtifactManager
{
    private static readonly JsonSerializerOptions JsonOptions = new() { PropertyNameCaseInsensitive = true };

    public static string GetManifestPath(string modelPath) => Path.GetFullPath(modelPath) + ".manifest.json";
    public static string GetSchemaPath(string modelPath) => Path.GetFullPath(modelPath) + ".schema.json";

    public static VerifiedModelArtifact Verify(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        var fullModelPath = Path.GetFullPath(modelPath);
        if (!File.Exists(fullModelPath))
            throw new FileNotFoundException(
                $"Model archive not found at '{fullModelPath}'. Download the model ZIP and its manifest/schema sidecars, then install them in the documented artifacts/models/<version> directory.",
                fullModelPath);

        var manifestPath = GetManifestPath(fullModelPath);
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException($"Model manifest not found: '{manifestPath}'. Install the manifest distributed with this model.", manifestPath);
        var schemaPath = GetSchemaPath(fullModelPath);
        if (!File.Exists(schemaPath))
            throw new FileNotFoundException($"Model feature schema sidecar not found: '{schemaPath}'. Install the schema sidecar distributed with this model.", schemaPath);

        var manifest = ReadJson<ModelArtifactManifest>(manifestPath, "model manifest");
        var schema = ReadJson<ModelTrainer.ModelSchemaMetadata>(schemaPath, "model feature schema sidecar");
        ValidateCompatibility(fullModelPath, manifest, schema);

        using var modelFile = File.OpenRead(fullModelPath);
        var actualChecksum = Convert.ToHexStringLower(SHA256.HashData(modelFile));
        if (!string.Equals(actualChecksum, manifest.ModelSha256, StringComparison.Ordinal))
            throw new InvalidDataException($"Model checksum mismatch for '{fullModelPath}': manifest expects {manifest.ModelSha256}, file is {actualChecksum}.");

        return new VerifiedModelArtifact(fullModelPath, manifest, schema);
    }

    private static T ReadJson<T>(string path, string description)
    {
        try
        {
            return JsonSerializer.Deserialize<T>(File.ReadAllText(path), JsonOptions)
                ?? throw new InvalidDataException($"The {description} at '{path}' is empty or invalid.");
        }
        catch (JsonException exception)
        {
            throw new InvalidDataException($"The {description} at '{path}' is malformed.", exception);
        }
    }

    private static void ValidateCompatibility(
        string modelPath,
        ModelArtifactManifest manifest,
        ModelTrainer.ModelSchemaMetadata schema)
    {
        if (!Version.TryParse(manifest.ModelVersion, out _) ||
            manifest.ModelVersion.Split('.').Length != 3 ||
            manifest.ModelVersion.Any(character => !char.IsAsciiDigit(character) && character != '.'))
            throw new InvalidDataException("Model manifest contains an invalid stable model version.");

        if (!string.Equals(manifest.ModelFilename, Path.GetFileName(modelPath), StringComparison.Ordinal))
            throw new InvalidDataException("Model filename does not match the filename recorded in its manifest.");
        if (!string.Equals(Path.GetFileName(Path.GetDirectoryName(modelPath)), manifest.ModelVersion, StringComparison.Ordinal))
            throw new InvalidDataException("Model version directory does not match the version recorded in its manifest.");

        if (!IsSha256(manifest.ModelSha256) || !IsSha256(manifest.TrainingDatasetFingerprint))
            throw new InvalidDataException("Model manifest contains an invalid SHA-256 checksum or dataset fingerprint.");

        var configuration = manifest.TrainingConfiguration
            ?? throw new InvalidDataException("Model manifest does not contain its training configuration.");
        try
        {
            configuration.Validate();
        }
        catch (ArgumentException exception)
        {
            throw new InvalidDataException("Model manifest contains an invalid training configuration.", exception);
        }

        if (configuration.ModelVersion != manifest.ModelVersion ||
            (int)configuration.FeatureSchemaVersion != manifest.FeatureSchemaVersion ||
            !Enum.IsDefined((FeatureSchemaVersion)manifest.FeatureSchemaVersion) ||
            manifest.FeatureCount != FeatureExtractor.GetFeatureCount((FeatureSchemaVersion)manifest.FeatureSchemaVersion))
            throw new InvalidDataException("Model manifest feature schema is incompatible with this ChessEval version.");

        if (schema.FeatureSchemaVersion != manifest.FeatureSchemaVersion ||
            schema.FeatureCount != manifest.FeatureCount ||
            schema.FeatureNames is null ||
            !schema.FeatureNames.SequenceEqual(ModelTrainer.GetFeatureNames((FeatureSchemaVersion)manifest.FeatureSchemaVersion), StringComparer.Ordinal) ||
            schema.DatasetFingerprint != manifest.TrainingDatasetFingerprint ||
            schema.Seed != configuration.Seed)
            throw new InvalidDataException("Model schema sidecar is incompatible with its manifest or this ChessEval version.");
    }

    private static bool IsSha256(string value) =>
        value.Length == 64 && value.All(Uri.IsHexDigit);
}

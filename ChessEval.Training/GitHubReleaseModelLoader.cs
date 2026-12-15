using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

namespace ChessEval.Training;

public static class GitHubReleaseModelLoader
{
    public const string DefaultOwner = "MariusCucosMihai";
    public const string DefaultRepository = "ML-ChessPositionEval";

    public static async Task<string> EnsureModelDownloadedAsync(
        string versionOrLatest,
        string cacheRoot = "artifacts/models",
        string owner = DefaultOwner,
        string repository = DefaultRepository,
        HttpClient? httpClient = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(versionOrLatest);
        ArgumentException.ThrowIfNullOrWhiteSpace(cacheRoot);
        ArgumentException.ThrowIfNullOrWhiteSpace(owner);
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);

        var ownsClient = httpClient is null;
        httpClient ??= CreateHttpClient();
        try
        {
            var release = await GetReleaseAsync(httpClient, versionOrLatest, owner, repository, cancellationToken);
            var assets = FindModelAssets(release.RootElement);
            var cacheDirectory = Path.GetFullPath(cacheRoot);
            var versionDirectory = Path.Combine(cacheDirectory, release.ModelVersion);
            var modelPath = Path.Combine(versionDirectory, assets.Model.Name);
            var manifestPath = ModelArtifactManager.GetManifestPath(modelPath);
            var schemaPath = ModelArtifactManager.GetSchemaPath(modelPath);

            var exists = new[] { File.Exists(modelPath), File.Exists(manifestPath), File.Exists(schemaPath) };
            if (exists.All(value => value))
            {
                _ = ModelArtifactManager.Verify(modelPath);
                return modelPath;
            }
            if (exists.Any(value => value) || Directory.Exists(versionDirectory))
                throw new IOException(
                    $"The model cache directory '{versionDirectory}' already contains files and will not be overwritten. Move the existing artifacts or choose a separate cache root.");

            var stagingRoot = Path.Combine(cacheDirectory, $".model-download-{Guid.NewGuid():N}");
            var stagingDirectory = Path.Combine(stagingRoot, release.ModelVersion);
            Directory.CreateDirectory(stagingDirectory);
            try
            {
                var stagedModelPath = Path.Combine(stagingDirectory, assets.Model.Name);
                await DownloadAssetAsync(httpClient, assets.Model.Url, stagedModelPath, cancellationToken);
                await DownloadAssetAsync(httpClient, assets.Manifest.Url, ModelArtifactManager.GetManifestPath(stagedModelPath), cancellationToken);
                await DownloadAssetAsync(httpClient, assets.Schema.Url, ModelArtifactManager.GetSchemaPath(stagedModelPath), cancellationToken);

                _ = ModelArtifactManager.Verify(stagedModelPath);

                Directory.CreateDirectory(cacheDirectory);
                Directory.Move(stagingDirectory, versionDirectory);
                return modelPath;
            }
            finally
            {
                if (Directory.Exists(stagingRoot)) Directory.Delete(stagingRoot, recursive: true);
            }
        }
        finally
        {
            if (ownsClient) httpClient.Dispose();
        }
    }

    private static HttpClient CreateHttpClient()
    {
        var client = new HttpClient();
        client.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("ChessEval", "1.0"));
        client.DefaultRequestHeaders.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));
        client.DefaultRequestHeaders.Add("X-GitHub-Api-Version", "2022-11-28");
        return client;
    }

    private static async Task<ReleaseInfo> GetReleaseAsync(
        HttpClient client,
        string versionOrLatest,
        string owner,
        string repository,
        CancellationToken cancellationToken)
    {
        var endpoint = string.Equals(versionOrLatest, "latest", StringComparison.OrdinalIgnoreCase)
            ? $"https://api.github.com/repos/{Uri.EscapeDataString(owner)}/{Uri.EscapeDataString(repository)}/releases/latest"
            : GetVersionEndpoint(versionOrLatest, owner, repository);
        using var response = await client.GetAsync(endpoint, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
        if (response.StatusCode == HttpStatusCode.NotFound)
            throw new FileNotFoundException($"No GitHub Release was found for model '{versionOrLatest}' in {owner}/{repository}.");
        response.EnsureSuccessStatusCode();

        using var document = await JsonDocument.ParseAsync(
            await response.Content.ReadAsStreamAsync(cancellationToken),
            cancellationToken: cancellationToken);
        var root = document.RootElement;
        var tag = RequiredString(root, "tag_name");
        var modelVersion = NormalizeVersion(tag);
        if (root.TryGetProperty("draft", out var draft) && draft.GetBoolean())
            throw new InvalidDataException($"GitHub Release '{tag}' is a draft and cannot be used as a model release.");
        if (root.TryGetProperty("prerelease", out var prerelease) && prerelease.GetBoolean())
            throw new InvalidDataException($"GitHub Release '{tag}' is a prerelease and cannot be used as a stable model.");
        if (!string.Equals(versionOrLatest, "latest", StringComparison.OrdinalIgnoreCase) &&
            !string.Equals(NormalizeVersion(versionOrLatest), modelVersion, StringComparison.Ordinal))
            throw new InvalidDataException($"GitHub returned release '{tag}', which does not match requested model version '{versionOrLatest}'.");

        return new ReleaseInfo(modelVersion, root.Clone());
    }

    private static string GetVersionEndpoint(string version, string owner, string repository)
    {
        var normalized = NormalizeVersion(version);
        var tag = $"v{normalized}";
        return $"https://api.github.com/repos/{Uri.EscapeDataString(owner)}/{Uri.EscapeDataString(repository)}/releases/tags/{Uri.EscapeDataString(tag)}";
    }

    private static string NormalizeVersion(string value)
    {
        var normalized = value.StartsWith('v') ? value[1..] : value;
        if (!Version.TryParse(normalized, out _) ||
            normalized.Split('.').Length != 3 ||
            normalized.Any(character => !char.IsAsciiDigit(character) && character != '.'))
            throw new ArgumentException("Model release must use a stable MAJOR.MINOR.PATCH version, optionally prefixed with 'v'.", nameof(value));
        return normalized;
    }

    private static ReleaseAssets FindModelAssets(JsonElement release)
    {
        if (!release.TryGetProperty("assets", out var assetsElement) || assetsElement.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("GitHub Release does not contain an assets list.");

        var assets = assetsElement.EnumerateArray()
            .Select(asset => new ReleaseAsset(RequiredString(asset, "name"), RequiredString(asset, "browser_download_url")))
            .ToArray();
        if (assets.Any(asset =>
                !string.Equals(asset.Name, Path.GetFileName(asset.Name), StringComparison.Ordinal) ||
                asset.Name.Contains('/') ||
                asset.Name.Contains('\\')))
            throw new InvalidDataException("GitHub Release contains an asset filename with an invalid path.");
        var candidates = new List<ReleaseAssets>();
        foreach (var model in assets.Where(asset => asset.Name.EndsWith(".zip", StringComparison.OrdinalIgnoreCase)))
        {
            var manifest = FindAsset(assets, model.Name + ".manifest.json");
            var schema = FindAsset(assets, model.Name + ".schema.json");
            if (manifest is not null && schema is not null)
                candidates.Add(new ReleaseAssets(model, manifest, schema));
        }

        return candidates.Count switch
        {
            1 => candidates[0],
            0 => throw new FileNotFoundException("Release assets must include a matching model ZIP, .manifest.json, and .schema.json."),
            _ => throw new InvalidDataException("Release contains multiple complete model artifact sets; publish one model set per stable release.")
        };
    }

    private static ReleaseAsset? FindAsset(IEnumerable<ReleaseAsset> assets, string name) =>
        assets.SingleOrDefault(asset => string.Equals(asset.Name, name, StringComparison.Ordinal));

    private static async Task DownloadAssetAsync(HttpClient client, string url, string destination, CancellationToken cancellationToken)
    {
        if (!Uri.TryCreate(url, UriKind.Absolute, out var uri) || uri.Scheme != Uri.UriSchemeHttps)
            throw new InvalidDataException("GitHub Release contained an invalid or non-HTTPS asset URL.");

        using var response = await client.GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
        response.EnsureSuccessStatusCode();
        await using var source = await response.Content.ReadAsStreamAsync(cancellationToken);
        await using var destinationStream = new FileStream(destination, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        await source.CopyToAsync(destinationStream, cancellationToken);
        await destinationStream.FlushAsync(cancellationToken);
    }

    private static string RequiredString(JsonElement element, string propertyName)
    {
        if (!element.TryGetProperty(propertyName, out var property) ||
            property.ValueKind != JsonValueKind.String ||
            string.IsNullOrWhiteSpace(property.GetString()))
            throw new InvalidDataException($"GitHub Release response is missing '{propertyName}'.");
        return property.GetString()!;
    }

    private sealed record ReleaseInfo(string ModelVersion, JsonElement RootElement);
    private sealed record ReleaseAsset(string Name, string Url);
    private sealed record ReleaseAssets(ReleaseAsset Model, ReleaseAsset Manifest, ReleaseAsset Schema);
}

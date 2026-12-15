# ChessEval training workflow

The training project reads CP labels as signed, White-relative centipawns. Mate labels are excluded from regression. The test partition is isolated during preprocessing: rows assigned to test are counted by source-row index and skipped before their CSV fields, labels, or FENs are parsed. No test partition file is emitted, and neither training nor experiment reporting opens test labels.

## Preprocess

From the repository root:

```powershell
dotnet run --project ChessEval.Training\ChessEval.Training.csproj -- preprocess
```

By default, preprocessing streams `chessData.csv`, `tactic_evals.csv`, and `random_evals.csv`. These files supply Stockfish-labeled position evaluations; the optional `Move` column in `tactic_evals.csv` is ignored by the centipawn evaluator. To process one compatible evaluation CSV, pass its path followed by the optional seed, sample divisor, and output root. A divisor of `1` retains all eligible CP rows. Preprocessing writes compressed `training.bin`, `validation.bin`, and a JSON manifest under a unique `data\processed\chesscp-<fingerprint>-seed-<seed>` directory. Existing dataset directories are never overwritten.

Partitioning uses a stable 64-bit hash of each zero-based source row index and the seed: eight hash buckets are training, one validation, and one test. This is a deterministic row-level split; it does not group duplicate positions or games. A separate salted hash gives each training record a deterministic sampling priority. Subsets selected with increasing priority cutoffs are nested; requested counts are targets, so reports store both requested and actual counts. Validation is read from the same immutable partition for every training-size experiment.

The compact binary format stores the training priority (training partition only), integer CP label, and UTF-8 FEN inside a Deflate stream. Features are extracted lazily when the model consumes a row. This avoids persisting a dense feature matrix and avoids loading the complete source dataset or full training set into managed memory.

The evaluation model learns to predict Stockfish's position score; it does not learn move legality or a complete playing policy. At application startup, the separate legal-move policy reads `GamesDataset\games.csv`, `tactic_evals.csv`, and `Openings\openings_fen7.csv`, while `Openings\openings.csv` adds named opening lines when those files are available under `data\raw`. The policy learns move preferences from recorded game outcomes, tactical best moves, and opening recommendations. It is an exact-position lookup, not a neural policy that generalizes to unseen positions. Recommendations are checked against the current legal moves; when the policy has no data for a position, the application falls back to the position evaluator. Game outcomes are noisy human-play signals and are not converted into centipawn labels.

## Train and scale experiments

```powershell
dotnet run --project ChessEval.Training\ChessEval.Training.csproj -- scale data\processed\chesscp-<fingerprint>-seed-42
```

`scale` tries 500k, 1m, 2m, 4m, and the complete available training partition in ascending order, omitting unavailable duplicate targets. Before each run it counts the deterministic sample, estimates working-set use (one byte per binned feature plus a 512 MiB fixed allowance), reserves 257 MiB for the model/report, and skips runs exceeding 80% of currently available RAM. The estimate is calibrated against observed run peaks and is intentionally conservative. The configuration is fixed at 300 iterations, 31 leaves, minimum 100 samples per leaf, learning rate 0.05, feature fraction 1.0, four threads, and the manifest seed. Each completed run has a unique versioned model archive with manifest/schema sidecars in `artifacts\models\<model-version>` and a JSON report/configuration in its own `artifacts\experiments` directory. Model archives and datasets are git-ignored; reports, configurations, and metadata are not.

A single model can also be trained with explicit options:

```powershell
dotnet run --project ChessEval.Training\ChessEval.Training.csproj -- train <processed-dataset-directory> --name <run-name> --model-version 1.0.0
```

## Model artifacts and cross-machine installation

The repository uses this artifact layout:

```text
artifacts/
  experiments/<experiment-id>/
    configuration.json
    report.json
  models/<model-version>/
    <experiment-id>.zip
    <experiment-id>.zip.manifest.json
    <experiment-id>.zip.schema.json
```

Experiment reports/configurations and the small model manifest/schema metadata are intended to be versioned. Model ZIPs and intermediate datasets are not committed; `artifacts/models/**/*.zip`, `data/raw/`, and `data/processed/` are excluded by `.gitignore`. Training creates a unique experiment ID and never overwrites an existing model.

The manifest records the stable model version, feature schema/version and count, source dataset SHA-256, full training configuration, UTC training timestamp, model filename, and model ZIP SHA-256. `ModelPredictor.Load` validates the manifest, checksum, schema metadata, supported feature count, and configuration before loading the archive. A missing model produces an installation-specific error; inference never triggers training.

To install a model on another PC:

1. From the repository root, fetch a selected stable release and load it into the local cache:

   ```powershell
   dotnet run --project ChessEval.Training\ChessEval.Training.csproj -- load-release 1.2.0
   ```

Use `load-release latest` to select the latest non-draft, non-prerelease GitHub Release, or specify an exact `MAJOR.MINOR.PATCH` version (optionally with a leading `v`). The loader downloads the model ZIP and both sidecars from the repository's GitHub Release assets, validates them, and caches them under `artifacts\models\<model-version>\`. Existing cache files are never overwritten; a complete cached model is verified and reused. An incomplete or conflicting version directory fails with an actionable error. Network download is only performed when calling the explicit release-loading API/command; the normal `ModelPredictor.Load(path)` remains offline and never trains or downloads.

Applications can load the same way through `await ModelPredictor.LoadFromGitHubReleaseAsync("1.2.0")`; the loaded predictor exposes its manifest as `Manifest`. `verify-model <path-to-model.zip>` also verifies and loads a locally installed model.

### Recommended stable-model GitHub Release workflow

1. Train and validate a candidate with a stable `--model-version` (for example `1.2.0`); review and commit its `configuration.json`, `report.json`, manifest, and schema sidecar. Do not add the model ZIP or datasets to Git.
2. Create a GitHub Release for the reviewed commit/tag and attach the matching model ZIP, `.manifest.json`, and `.schema.json` as release assets. Keep the filenames unchanged.
3. Record the model version and release URL in the release notes. Consumers use `load-release <version>` to fetch and verify all three assets automatically.

The regression report contains train/validation counts, MAE, RMSE, R², mean signed error (`prediction - label`), metrics by absolute-CP range, preprocessing/training durations, measured peak working set, estimated memory, model archive size, dataset fingerprint, schema version, seed, and hyperparameters. Relative MAE/RMSE change is computed against the previously supplied V4 figures (249.46 / 632.32 CP).

## Feature schemas

All versions retain the exact preceding version's feature prefix:

| Version | Features | Added groups |
|---|---:|---|
| V1 | 782 | Piece-square occupancy, side to move, castling rights, en-passant file, halfmove clock |
| V2 | 799 | Per-color piece counts and five signed material balances |
| V3 | 823 | Per-color pawn counts by file, doubled/isolated/passed/connected pawn counts |
| V4 | 857 | Pseudo-legal geometric mobility and centralization by color/piece, rook open/semi-open files, king-shield pawn counts, middlegame/endgame phase |

Mobility is geometric rather than legal move generation: pinned pieces and check constraints are not applied. The model uses a fixed 857-float vector; features after the selected schema's end are zero-padded when training older schema versions.

## Reproducibility and test boundary

The source fingerprint is SHA-256 over the full CSV bytes. It identifies the source but is not used as a model feature or label. Test labels are not interpreted during preprocessing; the test row count is metadata only. Validation metrics are used to compare data-size runs. The final independent test evaluation must remain a separate future step after the model/configuration is selected.

Run the xUnit suite with:

```powershell
dotnet test ChessEval.Core.Tests\ChessEval.Core.Tests.csproj
```

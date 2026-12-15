# Phase 5 — Training-data scaling

## Repository audit and comparability

The worktree was clean at start. The actual checkout was `a7b5c2d` on `master`, one commit beyond the referenced `cad382d`. The current checkout did not contain the described Phase 4 implementation: it had only the 782-feature V1 extractor, and the preprocessing/trainer types referenced by the CLI, compact data, prior V4 reports/models, and `docs/chess-eval-training.md` were absent. The xUnit project initially failed to compile because of those missing types.

The Phase 4 training and feature pipeline was therefore reconstructed to enable controlled runs. Its explicit V4 schema has 857 features; the historical V4 schema definition is not available in this checkout. Consequently, differences against the supplied historical V4 MAE/RMSE are contextual only and must not be interpreted as a clean before/after comparison. The data-size trend between experiments in this report is controlled: one schema, one split, one validation set, one target representation, and fixed LightGBM settings.

## Dataset and isolation

| Item | Result |
|---|---:|
| Source rows | 12,958,035 |
| Source SHA-256 | `f30e0fca97055da6c5fef9c43a958ac7ac5094e9d61eafd0ba911a5421c79f9c` |
| Training CP records | 10,214,364 |
| Fixed validation CP records | 1,276,760 |
| Test source rows isolated | 1,295,858 |
| Preprocessing duration | 29.152 s |
| Preprocessing peak working set | 45.9 MiB |
| Compact train/validation files | 347.0 MiB |

The split is a deterministic hash of source-row index and seed 42 (80% training / 10% validation / 10% test). Test-assigned rows were skipped before parsing CSV fields or labels; there is no test binary file. CP labels are unchanged and white-relative, and mate labels are excluded from regression. Validation is the same immutable compressed partition for all runs. The prior V4 result used 98,461 validation records; the new fixed validation set is 1,276,760, another reason historical metric deltas are not strictly comparable.

The supplied whole-dataset metadata reports 12,767,881 CP and 190,154 mate labels. The preprocessor counted 11,491,124 CP and 171,053 mate labels among training and validation rows; no test-label category counts were computed.

## Controlled configuration

Every model run uses V4 (857 features), 300 iterations, 31 leaves, minimum 100 samples per leaf, learning rate 0.05, feature fraction 1.0, four threads, and seed 42. The sample priority is deterministic and nested. Requested counts are targets; actual selected counts are reported. Runtime, memory, and archive size are measured per run.

| Requested train rows | Actual train rows | Validation rows | MAE (CP) | RMSE (CP) | R² | Mean signed error (CP) | Train time | Preprocess time | Peak working set | Model archive | Storage reserve | Relative MAE vs prior V4 | Relative RMSE vs prior V4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500,000 | 500,461 | 1,276,760 | 259.57 | 658.04 | 0.3428 | +0.26 | 58.520 s | 29.152 s | 366 MiB | 0.2 MiB | 257 MiB | -4.05% | -4.07% |
| 1,000,000 | 1,000,126 | 1,276,760 | 258.11 | 655.89 | 0.3470 | -0.22 | 90.633 s | 29.152 s | 1,177 MiB | 0.2 MiB | 257 MiB | -3.47% | -3.73% |
| 2,000,000 | 1,999,745 | 1,276,760 | 257.47 | 653.95 | 0.3509 | -0.07 | 154.793 s | 29.152 s | 1,542 MiB | 0.2 MiB | 257 MiB | -3.21% | -3.42% |
| 4,000,000 | 3,999,329 | 1,276,760 | 257.32 | 653.21 | 0.3524 | -0.12 | 257.690 s | 29.152 s | 2,187 MiB | 0.2 MiB | 257 MiB | -3.15% | -3.30% |

Metrics by absolute validation CP:

| Training rows | Validation target range | Count | MAE (CP) | RMSE (CP) | R² | Mean signed error (CP) |
|---:|---|---:|---:|---:|---:|---:|
| 500,461 | `|CP| < 100` | 596,839 | 115.54 | 240.90 | -23.5220 | +23.13 |
| 500,461 | `100 <= |CP| < 500` | 503,376 | 178.04 | 262.05 | -0.1138 | +3.72 |
| 500,461 | `500 <= |CP| < 1000` | 118,115 | 438.14 | 529.33 | 0.4393 | -33.56 |
| 500,461 | `|CP| >= 1000` | 58,430 | 2,072.04 | 2,776.87 | 0.3948 | -194.75 |
| 1,000,126 | `|CP| < 100` | 596,839 | 115.33 | 238.83 | -23.1016 | +23.35 |
| 1,000,126 | `100 <= |CP| < 500` | 503,376 | 176.47 | 258.47 | -0.0836 | +3.30 |
| 1,000,126 | `500 <= |CP| < 1000` | 118,115 | 433.18 | 525.78 | 0.4468 | -34.82 |
| 1,000,126 | `|CP| >= 1000` | 58,430 | 2,066.06 | 2,771.87 | 0.3969 | -201.32 |
| 1,999,745 | `|CP| < 100` | 596,839 | 115.64 | 237.21 | -22.7764 | +23.39 |
| 1,999,745 | `100 <= |CP| < 500` | 503,376 | 176.36 | 257.78 | -0.0779 | +4.10 |
| 1,999,745 | `500 <= |CP| < 1000` | 118,115 | 428.78 | 521.89 | 0.4550 | -34.96 |
| 1,999,745 | `|CP| >= 1000` | 58,430 | 2,058.78 | 2,765.30 | 0.3998 | -204.96 |
| 3,999,329 | `|CP| < 100` | 596,839 | 115.35 | 237.21 | -22.7759 | +23.17 |
| 3,999,329 | `100 <= |CP| < 500` | 503,376 | 176.61 | 258.01 | -0.0798 | +3.75 |
| 3,999,329 | `500 <= |CP| < 1000` | 118,115 | 429.13 | 522.24 | 0.4543 | -33.80 |
| 3,999,329 | `|CP| >= 1000` | 58,430 | 2,055.61 | 2,761.13 | 0.4016 | -203.33 |

Relative change is `(historical metric - current metric) / historical metric`. Negative values are regressions. Historical references are MAE 249.46 CP and RMSE 632.32 CP.

## Learning curve and interpretation

| Actual training rows | Validation MAE (CP) | Validation RMSE (CP) |
|---:|---:|---:|
| 500,461 | 259.57 | 658.04 |
| 1,000,126 | 258.11 | 655.89 |
| 1,999,745 | 257.47 | 653.95 |
| 3,999,329 | 257.32 | 653.21 |

**Validation MAE**

```mermaid
xychart-beta
    title "V4 validation MAE by training size"
    x-axis "Training rows (millions)" [0.500, 1.000, 2.000, 4.000]
    y-axis "MAE (CP)" 255 --> 262
    line [259.57, 258.11, 257.47, 257.32]
```

**Validation RMSE**

```mermaid
xychart-beta
    title "V4 validation RMSE by training size"
    x-axis "Training rows (millions)" [0.500, 1.000, 2.000, 4.000]
    y-axis "RMSE (CP)" 650 --> 662
    line [658.04, 655.89, 653.95, 653.21]
```

Doubling from about 500k to 1m improves MAE by 0.56% and RMSE by 0.33%. Doubling again to 2m improves MAE by a further 0.25% and RMSE by 0.30%; from 2m to 4m the gains shrink to 0.06% MAE and 0.11% RMSE. The curve still trends down, but practical returns are diminishing and are close to a plateau by 4m. Increasing data is beneficial in these controlled runs, though the measured gains are modest. All four runs remain worse than the supplied historical V4 metrics; this is not a controlled comparison to that implementation. The full 10,214,364-record training partition was safely skipped: its estimated peak working set was 9.29 GB (8.65 GiB), exceeding the available safe budget of 4.63 GB (4.31 GiB). No full-partition model was trained. The independent test partition has not been evaluated, and its final evaluation remains pending.

## Reproducible outputs

Per-run JSON reports and training configurations, manifests, and feature-schema sidecars are saved under `artifacts\experiments` and `artifacts\models` and are suitable for version control. Model ZIPs and processed datasets remain local and git-ignored. The final scaling summary, including the skipped full-partition estimate, is `artifacts\experiments\scaling-summary-20261211T122340388Z-c552a6bd4e2e4426b75bcb1356c9e8e8.json`. The tested implementation preserves prior artifacts and uses unique output names.

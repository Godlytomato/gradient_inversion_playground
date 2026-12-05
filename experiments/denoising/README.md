# Paired CIFAR-10 denoising study

## Score saved runs

From the repository root with the runner dependencies installed, run:

```bash
make denoising-report
# Override either default when needed
make denoising-report DENOISING_DB=path/to/runs.db DENOISING_OUTPUT=path/to/report
```

The report opens the existing SQLite database in read-only mode. The default input is `database/playground.db`. The default output directory is `denoising_report/runner/`. Rerunning the command refreshes its five CSV files.

| File | Contents |
| --- | --- |
| `scores.csv` | One row per complete pair, with both run IDs, selected steps, preprocessing policy, metric sources, matching conditions and four MSEs |
| `summary.csv` | Counts and equally weighted means across complete pairs. Empty means indicate zero complete pairs. |
| `incomplete.csv` | Matched conditions with a missing run, missing image, invalid score or inconsistent reference |
| `ambiguous.csv` | Conditions with multiple eligible off or on candidates, including all candidate IDs |
| `unmatchable.csv` | Individual attempts with errors, unfinished outcomes or insufficient matching metadata |

### Trace from the runner to a report row

1. `run.py` records the actual sample indices, dataset/split/input space, model fingerprint, weight source, mode, experiment seed, protocol version and stage seeds. `handle_run` adds the auxiliary seed. The DB writer stores the resolved run description as `runs.raw_description`; its attack, ordered gradient transformations, model, data and observer policies capture the optimization, defense, restart, stopping and selection settings.
2. The observer evaluates registered metrics on the aligned reconstruction. When practical selection improves it snapshots the image, metrics, assignment and global iteration together. The logger writes the practical image as `images.image_type='best_reconstruction'`, links it through `runs.best_reconstruction_hash`, and stores the reference as `ground_truth` on the same run. `runs.summary` contains `best_step`, `best_metrics`, `best_assignment` and `experiment_metadata`. Per-step logs contain only requested logging metrics.
3. The report pairs terminal success/failure rows for single-image CIFAR-10 batches. It matches the recorded runtime fields above, all stage seeds (model, data, defense, attack and auxiliary), and the run configuration apart from display names, logging, the optional post metric and the preprocessing switch. `attack.preprocessing_gradients_policy` records the switch (`none` is off). A single enabled candidate supplies the on side and its policy name appears in the row. Multiple candidates are ambiguous. Both runs must contain the selected tensor and the same reference pixels.
4. For each side the raw score is `mse` and the post score is `denoised_mse` at `best_step`. A missing summary metric can be read from that same step's log. When the post metric is absent, the evaluator calls the registered metric implementation, which uses `observer/metrics/morphology.py` on the selected tensor. It applies channel-wise 3×3 opening followed by closing and compares with the unfiltered reference. Single-image batches require no reordering.

| Score | Saved run | Metric |
| --- | --- | --- |
| Neither | Preprocessing off | mse |
| Post only | Preprocessing off | denoised_mse |
| Pre only | Preprocessing on | mse |
| Both | Preprocessing on | denoised_mse |

### Acceptance check

Run `python -m unittest discover -s tests -p test_denoising_report.py`. The fixture writes two iterations through the observer and database logger. The practical selector picks step 1 even though step 2 has zero MSE. The complete pair yields 0.06298828125, 0.0625, 0.1407318115234375 and 0.140625 in table order. A second pair lacks its on-side reference. Only the complete pair contributes to the means. These are fixture measurements. The current checkout registers only the `none` gradient preprocessing policy; the fixture supplies the on-side label and pixels directly.

## Historical study plans

The pilot and validation CSVs, archived example and its original output are retained for provenance. The reporting command reads only the database. Creating the proposed 64 pilot and 320 validation reconstructions requires a separate runner schedule and preprocessing implementation.

| Stage | Images | Attack | Distinct reconstructions | Scores |
|---|---:|---|---:|---:|
| Pilot | 1 | DLG and iDLG | 64 | 128 |
| Validation | 10 | iDLG | 320 | 640 |
| Strength sweep | 10 | iDLG, four strengths | 1040 | 2080 |

Within each stage, start with the clean baseline and clean preprocessing control. Continue with Gaussian, MAX_SVD and MIN_SVD. Finish each defense's raw and preprocessed pairs before interpreting results. The no-defense control occurs once per block, independent of strength. Pilot and validation overlap on their first iDLG image, so reuse those rows. One image checks mechanics. For validation, retain all ten selected images including baseline failures.

Pilot defaults are relative perturbation norm 0.05, one restart, and a 3x3 square. Within paired conditions use the same actual reference image, checkpoint, source gradient, perturbation and initialization. Record checkpoint identifiers separately and verify the measured pre-filter perturbation norm against the scheduled value. Use the same fixed iteration budget or stopping rule throughout. The schedule seeds are proposed inputs, not evidence of matching artifacts.

# Paired CIFAR-10 denoising study

Each CSV row represents one previously generated reconstruction. Score it twice, raw and after channel-wise opening followed by closing. Both scores share the same iterations and reconstruction time. The pre column records whether the source run used gradient preprocessing. The manifests are study plans. They are not inputs to run.py.

| Stage | Images | Attack | Distinct reconstructions | Scores |
|---|---:|---|---:|---:|
| Pilot | 1 | DLG and iDLG | 64 | 128 |
| Validation | 10 | iDLG | 320 | 640 |
| Strength sweep | 10 | iDLG, four strengths | 1040 | 2080 |

Within each stage, start with the clean baseline and clean preprocessing control. Continue with Gaussian, MAX_SVD and MIN_SVD. Finish each defense's raw and preprocessed pairs before interpreting results. The no-defense control occurs once per block, independent of strength. Pilot and validation overlap on their first iDLG image, so reuse those rows. One image checks mechanics. For validation, retain all ten selected images including baseline failures.

Pilot defaults are relative perturbation norm 0.05, one restart, and a 3x3 square. Within paired conditions use the same actual reference image, checkpoint, source gradient, perturbation and initialization. Record checkpoint identifiers separately and verify the measured pre-filter perturbation norm against the scheduled value. Use the same fixed iteration budget or stopping rule throughout. The schedule seeds are proposed inputs, not evidence of matching artifacts.

## Run the offline evaluation

From experiments/denoising with NumPy, Pillow and matplotlib installed:

```bash
python evaluate.py report archive_example.csv archive_example
python evaluate.py schedule expanded.csv --images 10 --attacks idlg --strengths 0.01 0.05 0.10 0.20
```

For the pilot, supply the existing reference and reconstruction paths in pilot.csv (relative to the CSV) and run `python evaluate.py report pilot.csv pilot_report`. Use one 32x32 RGB image in HWC layout per file, preferably full-precision pixel-space NPY in [0,1]. PNG is supported for archives, with quantization affecting scores. Copy iterations, seconds and gradient errors from the corresponding measurements. Empty entries mean unavailable. The output includes scores, grouped mean and median MSE, success rate, paired changes, per-block heatmaps and numbered original/raw/filtered strips in manifest order. Negative paired_post_delta indicates lower MSE after filtering. Compare pre=1 vs pre=0 for the same image, model, state, attack, defense, strength and post setting.

For saved clean and defended NPZ gradient archives with matching keys, run `python evaluate.py gradient-errors clean.npz defended.npz --conv-keys conv1.weight conv2.weight`, substituting all actual convolution weight keys. This computes errors before and after filtering convolution spatial planes. The norm includes every tensor, including biases and dense weights. The archive example is a separate historical coalition run, outside the planned pilot.

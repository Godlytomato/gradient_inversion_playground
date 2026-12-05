"""Plan a paired CIFAR-10 study and evaluate existing image artifacts."""
import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image


def opening_closing(array):
    """Flat 3x3 square, independently on each plane of an (..., H, W) array."""
    plane = np.asarray(array)
    if plane.ndim < 2 or not np.isfinite(plane).all():
        raise ValueError("Expected finite spatial planes")
    # Edge replication has the same extrema as truncating a flat square at borders.
    padding = [(0, 0)] * (plane.ndim - 2) + [(1, 1), (1, 1)]
    for reduce in (np.min, np.max, np.max, np.min):
        padded = np.pad(plane, padding, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(-2, -1))
        plane = reduce(windows, axis=(-2, -1))
    return plane


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def schedule(path, count, attacks, strengths):
    if not 1 <= count <= 10_000:
        raise ValueError("CIFAR-10 test split contains 10,000 images")
    if len(set(attacks)) != len(attacks) or len(set(strengths)) != len(strengths):
        raise ValueError("Duplicate factor levels")
    if any(not np.isfinite(s) or s <= 0 for s in strengths):
        raise ValueError("Noise strengths must be finite and positive")
    indices = np.random.default_rng(2026).permutation(10_000)[:count]
    rows = []
    for defense in ("none", "gaussian", "max_svd", "min_svd"):
        levels = [0] if defense == "none" else strengths
        for rho, model, state, attack, index, pre in itertools.product(
            levels, ("lenet5", "resnet18"), ("trained", "untrained"), attacks, indices, (0, 1)
        ):
            pair = f"{model}_{state}_{attack}_{index}_{defense}_{rho}_pre{pre}"
            rows.append(dict(dataset="cifar10-test", model=model, state=state, attack=attack,
                             image_index=index, defense=defense, rho=rho, pre=pre,
                             model_seed=2026, noise_seed=10000+int(index), init_seed=20000+int(index),
                             restarts=1, reference=f"images/{index}.npy",
                             reconstruction=f"reconstructions/{pair}.npy",
                             iterations="", seconds="", relative_error_before="", relative_error_after=""))
    write_csv(path, rows)


def read_pixels(path):
    if path.suffix.lower() == ".npy":
        pixels = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            if image.mode != "RGB":
                raise ValueError(f"{path} must be RGB")
            pixels = np.asarray(image)
    if pixels.shape != (32, 32, 3):
        raise ValueError(f"{path} must contain one 32x32 HWC RGB image")
    if pixels.dtype == np.uint8:
        return pixels.astype(np.float64) / 255
    if pixels.dtype.kind != "f" or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
        raise ValueError(f"{path} requires uint8 or finite float pixels in [0,1]")
    return pixels.astype(np.float64)


def gradient_errors(clean_path, defended_path, conv_keys):
    """Measure distortion on saved arrays, reducing over all model parameters."""
    clean_sq = before_sq = after_sq = 0.0
    with np.load(clean_path, allow_pickle=False) as clean, np.load(defended_path, allow_pickle=False) as defended:
        if set(clean.files) != set(defended.files) or not set(conv_keys) <= set(clean.files):
            raise ValueError("Check archive keys and convolution weight names")
        for key in clean.files:
            a = clean[key].astype(np.float64)
            b = defended[key].astype(np.float64)
            if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"Invalid gradient pair for {key}")
            if key in conv_keys and b.ndim != 4:
                raise ValueError(f"Expected OIHW convolution weights for {key}")
            filtered = opening_closing(b) if key in conv_keys else b
            clean_sq += np.sum(a ** 2)
            before_sq += np.sum((b-a) ** 2)
            after_sq += np.sum((filtered-a) ** 2)
    if clean_sq == 0:
        raise ValueError("Relative error undefined for zero clean gradient")
    return np.sqrt(before_sq / clean_sq), np.sqrt(after_sq / clean_sq)


def heatmaps(summaries, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blocks = defaultdict(dict)
    for row in summaries:
        key = tuple(row[k] for k in ("model", "state", "attack"))
        blocks[key].setdefault((row["defense"], row["rho"]), {})[
            int(row["pre"]) + 2 * row["post"]] = row["mean_mse"]
    for i, (block, levels) in enumerate(blocks.items(), 1):
        values = np.array([[cells.get(j, np.nan) for j in range(4)] for cells in levels.values()])
        fig, ax = plt.subplots(figsize=(7, max(2.7, len(levels)*0.5+1.2)), layout="constrained")
        im = ax.imshow(values, aspect="auto", vmin=0)
        ax.set_xticks(range(4), ["Neither", "Pre", "Post", "Both"])
        ax.set_yticks(range(len(levels)), [" ".join(level) for level in levels])
        ax.set_title(" / ".join(block))
        fig.colorbar(im, ax=ax, label="Mean pixel MSE")
        fig.savefig(out / f"heatmap_{i:02}.png", dpi=150)
        plt.close(fig)


def report(manifest, out):
    records = []
    groups = defaultdict(list)
    with manifest.open(newline="") as handle:
        for row in csv.DictReader(handle):
            truth = read_pixels(manifest.parent / row["reference"])
            raw = read_pixels(manifest.parent / row["reconstruction"])
            filtered = opening_closing(raw.transpose(2, 0, 1)).transpose(1, 2, 0)
            baseline = np.mean((truth - raw) ** 2)
            for post, pixels in enumerate((raw, filtered)):
                mse = float(np.mean((truth - pixels) ** 2))
                key = {k: row[k] for k in ("model", "state", "attack", "defense", "rho", "pre")}
                record = dict(**row, post=post, mse=mse, success=int(mse <= 0.02),
                              paired_post_delta=mse-baseline)
                groups[tuple(dict(**key, post=post).items())].append(record)
                records.append(record)
            if not out.exists():
                out.mkdir(parents=True)
            montage = np.concatenate((truth, raw, filtered), axis=1)
            Image.fromarray(np.rint(255 * montage).astype("uint8")).save(out / f"pair_{len(records)//2:05}.png")
    if not records:
        raise ValueError("Empty manifest")
    write_csv(out / "scores.csv", records)
    summaries = []
    for key, entries in groups.items():
        scores = [r["mse"] for r in entries]
        summaries.append(dict(dict(key), n=len(scores), mean_mse=mean(scores), median_mse=median(scores),
                              success_rate=mean(r["success"] for r in entries),
                              mean_post_delta=mean(r["paired_post_delta"] for r in entries)))
    write_csv(out / "summary.csv", summaries)
    heatmaps(summaries, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("schedule")
    plan.add_argument("path", type=Path)
    plan.add_argument("--images", type=int, default=1)
    plan.add_argument("--attacks", nargs="+", choices=["idlg", "dlg"], default=["idlg", "dlg"])
    plan.add_argument("--strengths", nargs="+", type=float, default=[0.05])
    grad = commands.add_parser("gradient-errors")
    grad.add_argument("clean", type=Path)
    grad.add_argument("defended", type=Path)
    grad.add_argument("--conv-keys", nargs="+", required=True)
    score = commands.add_parser("report")
    score.add_argument("manifest", type=Path)
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "schedule":
        schedule(args.path, args.images, args.attacks, args.strengths)
    elif args.action == "gradient-errors":
        before, after = gradient_errors(args.clean, args.defended, args.conv_keys)
        print(f"relative_error_before={before:.9g} relative_error_after={after:.9g}")
    else:
        report(args.manifest, args.output)

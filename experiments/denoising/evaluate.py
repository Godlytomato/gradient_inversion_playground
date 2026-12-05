"""Evaluate paired CIFAR-10 runner records and inspect historical study plans."""
import argparse
import csv
import io
import itertools
import json
import math
import pickle
import sqlite3
from contextlib import closing
from collections import defaultdict
from pathlib import Path
from statistics import mean

# Preserve direct invocation from the study directory.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from observer.metrics.morphology import opening_closing

import numpy as np
from database.connection import DB_PATH


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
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


SCORES = ("neither", "post_only", "pre_only", "both")
IDS = ("off_ids", "on_ids", "conditions")


def pair_conditions(row, summary):
    """Compare the recorded inputs, ignoring run labels and passive logging."""
    config = json.loads(row["raw_description"])
    policy = config["attack"].pop("preprocessing_gradients_policy")
    if not isinstance(policy, str) or not policy:
        raise ValueError("missing preprocessing policy")
    for label in ("name", "attack_name", "defense_name"):
        config.pop(label, None)
    observer = config["observer"]
    observer.pop("logging", None)
    observer["metrics"] = [m for m in observer["metrics"] if m["name"] != "denoised_mse"]
    for field in ("model", "data", "gradient_transformations", "experiment_seed", "protocol_version"):
        if field not in config:
            raise ValueError(f"missing configuration field {field}")
    meta = summary["experiment_metadata"]
    fields = ("dataset", "dataset_split", "input_space", "sample_indices", "model_state_sha256",
              "model_mode", "model_weights", "protocol_version", "experiment_seed", "stage_seeds")
    actual = {field: meta[field] for field in fields}
    if any(value is None or value == "" for value in actual.values()):
        raise ValueError("missing experimental metadata")
    if len(actual["sample_indices"]) != 1 or not isinstance(actual["sample_indices"][0], int):
        raise ValueError("missing single sample index")
    if any(type(actual["stage_seeds"].get(s)) is not int
           for s in ("model", "data", "defense", "attack", "auxiliary")):
        raise ValueError("missing stage seeds")
    return json.dumps(dict(config=config, actual=actual), sort_keys=True), policy


def selected_scores(db, row, summary):
    from observer.metrics.implementations.mse import denoised_mse
    import torch

    step = summary["best_step"]
    if type(step) is not int or step < 1:
        raise ValueError("missing selected iteration")
    images = db.execute("""
        SELECT image_type, image_data FROM images WHERE run_id = ? AND
        (image_type = 'ground_truth' OR
         (image_type = 'best_reconstruction' AND image_hash = ?))
    """, (row["id"], row["best_reconstruction_hash"])).fetchall()
    tensors = {}
    for kind, data in images:
        if kind in tensors:
            raise ValueError(f"multiple {kind} images")
        try:
            tensors[kind] = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        except (EOFError, RuntimeError, ValueError, pickle.UnpicklingError, IndexError) as error:
            raise ValueError(f"unreadable {kind} image") from error
    for kind in ("ground_truth", "best_reconstruction"):
        if kind not in tensors:
            raise ValueError(f"missing {kind} image")
        value = tensors[kind]
        if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
            raise ValueError(f"invalid {kind} tensor")
    truth, image = tensors["ground_truth"], tensors["best_reconstruction"]
    if image.shape != truth.shape or image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("expected matching single-image batches")
    metrics = summary["best_metrics"]
    if not isinstance(metrics, dict):
        raise ValueError("invalid selected metrics")
    selected_log = {}
    if metrics.get("mse") is None or metrics.get("denoised_mse") is None:
        log = db.execute("SELECT metrics FROM logs WHERE run_id=? AND step=?",
                         (row["id"], step)).fetchone()
        if log:
            selected_log = json.loads(log["metrics"])
            if not isinstance(selected_log, dict):
                raise ValueError("invalid selected step log")
    raw = metrics.get("mse")
    if raw is None:
        raw = selected_log.get("mse")
    source = "best_metrics"
    post = metrics.get("denoised_mse")
    if post is None:
        post = selected_log.get("denoised_mse")
        source = "selected_step_log"
    if post is None:
        post = denoised_mse(image, truth)
        source = "selected_image"
    if not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in (raw, post)):
        raise ValueError("invalid selected MSE")
    return raw, post, step, source, truth


def report(database, out):
    groups = defaultdict(lambda: ([], []))
    incomplete, ambiguous, unmatchable, scores = [], [], [], []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        for row in db.execute("SELECT * FROM runs WHERE dataset='cifar10' AND batch_size=1 ORDER BY id"):
            try:
                if row["outcome"] not in ("success", "failure"):
                    raise ValueError(f"nonterminal or errored attempt ({row['outcome']})")
                summary = json.loads(row["summary"])
                key, policy = pair_conditions(row, summary)
            except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
                unmatchable.append(dict(run_id=row["id"], reason=str(error)))
                continue
            groups[key][int(policy != "none")].append((row, summary, policy))

        for key, (off, on) in groups.items():
            identity = dict(off_ids=",".join(str(r["id"]) for r, _, _ in off),
                            on_ids=",".join(str(r["id"]) for r, _, _ in on), conditions=key)
            if len(off) > 1 or len(on) > 1:
                ambiguous.append(dict(**identity, reason="multiple candidates on the same side"))
                continue
            results, reasons = [], []
            for side, candidates in (("off", off), ("on", on)):
                if not candidates:
                    reasons.append(f"missing preprocessing-{side} run")
                    continue
                row, summary, _ = candidates[0]
                try:
                    results.append(selected_scores(db, row, summary))
                except (KeyError, TypeError, ValueError) as error:
                    reasons.append(f"run {row['id']}: {error}")
            if not reasons and not results[0][4].equal(results[1][4]):
                reasons.append("ground truth differs across runs")
            if reasons:
                incomplete.append(dict(**identity, reason="; ".join(reasons)))
                continue
            a, b = results
            scores.append(dict(**identity, pre_policy=on[0][2], off_step=a[2], on_step=b[2],
                               off_post_source=a[3], on_post_source=b[3],
                               neither=a[0], post_only=a[1], pre_only=b[0], both=b[1]))

    totals = dict(complete_pairs=len(scores), incomplete_pairs=len(incomplete),
                  ambiguous_groups=len(ambiguous), unmatchable_runs=len(unmatchable))
    averages = {k: mean(s[k] for s in scores) if scores else None for k in SCORES}
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "scores.csv", scores, (*IDS, "pre_policy", "off_step", "on_step",
                                          "off_post_source", "on_post_source", *SCORES))
    write_csv(out / "incomplete.csv", incomplete, (*IDS, "reason"))
    write_csv(out / "ambiguous.csv", ambiguous, (*IDS, "reason"))
    write_csv(out / "unmatchable.csv", unmatchable, ("run_id", "reason"))
    write_csv(out / "summary.csv", [dict(**totals, **averages)])
    print(" ".join(f"{k}={v}" for k, v in totals.items()), f"-> {out}")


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
    score.add_argument("--database", type=Path, default=DB_PATH)
    score.add_argument("--output", type=Path, default=Path("denoising_report/runner"))
    args = parser.parse_args()
    if args.action == "schedule":
        schedule(args.path, args.images, args.attacks, args.strengths)
    elif args.action == "gradient-errors":
        before, after = gradient_errors(args.clean, args.defended, args.conv_keys)
        print(f"relative_error_before={before:.9g} relative_error_after={after:.9g}")
    else:
        report(args.database, args.output)

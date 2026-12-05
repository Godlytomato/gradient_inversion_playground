
import math
import inspect

import torch
from transformations.draft_implimentations.draft_utils import flatten_scores, reshape_mask
from transformations.ranking_implimentations.max_svd import max_svd
from transformations.ranking_implimentations.transform_utils import record_numerical_diagnostic

from transformations.transform_def import (
    grad_package,
    transformation_context,
)

from transformations.transformation_implimentations.max_svd_alignment import (
    max_svd_alignment,
)

from transformations.transformation_implimentations.threasholds.lower_bound_threashold import (
    lower_bound_threshold,
)


def max_svd_reference_scale(
    package: grad_package,
    noise_tensors: list[torch.Tensor],
    selection_masks: list[torch.Tensor],
    context: transformation_context,
    target_error: float | None = None,
    mu_j: float | None = None,
    reference_iterations: int | None = None,
    reference_tolerance: float = 1e-4,
    reference_max_iterations: int | None = None,
    bound_method: str = "directional_residual_v1",
    residual_l2: float = 0.0,
    residual_fraction: float = 0.1,
    **kwargs
) -> list[torch.Tensor]:
    if target_error is None:
        target_error = context.target_mse

    if target_error is None:
        raise ValueError("No reconstruction error target configured")
    if not math.isfinite(target_error) or target_error < 0:
        raise ValueError("target_error (MSE) must be finite and nonnegative")
    if bound_method not in {"directional_residual_v1", "legacy_proof_v1"}:
        raise ValueError(f"Unknown lower-bound method: {bound_method}")
    from transformations.reconstruction_bound import required_noise_l2
    required_noise_l2(0., 1., 0., residual_l2, residual_fraction)
    # Reject unsupported forwarded settings before constructing a costly SVD.
    inspect.signature(lower_bound_threshold).bind_partial(**kwargs)
    if (not package.grads or len(package.grads) != len(noise_tensors)
            or len(noise_tensors) != len(selection_masks)):
        raise ValueError("Gradient, noise, and mask lists must match and be nonempty")

    selected_noise = []
    for gradient, noise, mask in zip(package.grads, noise_tensors, selection_masks):
        if gradient.shape != noise.shape or noise.shape != mask.shape:
            raise ValueError("Gradient, noise, and mask shapes must match")
        selected = torch.where(mask.bool(), noise, torch.zeros_like(noise))
        if not torch.isfinite(selected).all():
            raise ValueError("Selected reference-scaled noise must be finite")
        selected_noise.append(selected)

    diagnostic = {"status": "constructing_reference", "certified": False}
    record_numerical_diagnostic(context, "max_svd_reference_scale", diagnostic)
    # The required perturbation is exactly zero for a zero target, regardless
    # of the Jacobian. A numerical direction solve cannot improve this result.
    if target_error == 0:
        diagnostic.update(status="zero_target", reference_l2=0.0, applied_l2=0.0)
        return [torch.zeros_like(noise) for noise in selected_noise]

    # construct the max-SVD reference direction
    try:
        count = sum(int(mask.bool().sum().item()) for mask in selection_masks)
        reference_masks = selection_masks
        total = sum(mask.numel() for mask in selection_masks)
        if 0 < count < total:
            scores = max_svd(
                package, context, iterations=reference_iterations,
                tolerance=reference_tolerance, max_iterations=reference_max_iterations,
            )
            flat_scores = flatten_scores(scores)
            reference_mask = torch.zeros_like(flat_scores, dtype=torch.bool)
            reference_mask[torch.topk(flat_scores, k=count).indices] = True
            reference_masks = reshape_mask(reference_mask, scores)

        reference_noise = max_svd_alignment(
            package,
            reference_masks,
            context,
            iterations=reference_iterations,
            tolerance=reference_tolerance,
            max_iterations=reference_max_iterations,
        )
    except Exception as error:
        diagnostic.update(status="reference_direction_error", error_type=type(error).__name__,
                          message=str(error))
        raise

    # calculate the noise required for its lower bound
    diagnostic["status"] = "scaling_reference_bound"
    try:
        reference_noise = lower_bound_threshold(
            package,
            reference_noise,
            reference_masks,
            context,
            target_error=target_error,
            mu_j=mu_j,
            bound_method=bound_method,
            residual_l2=residual_l2,
            residual_fraction=residual_fraction,
            **kwargs
        )
    except Exception as error:
        diagnostic.update(status="reference_bound_error", error_type=type(error).__name__,
                          message=str(error))
        raise

    # reference noise magnitude
    reference_norm = torch.linalg.vector_norm(
        torch.cat([
            noise.reshape(-1).to(torch.float64)
            for noise in reference_noise
        ])
    )

    # magnitude of the test noise
    noise_norm = torch.linalg.vector_norm(
        torch.cat([
            noise.reshape(-1).to(torch.float64)
            for noise in selected_noise
        ])
    )

    if not torch.isfinite(reference_norm) or not torch.isfinite(noise_norm):
        diagnostic["status"] = "nonfinite_norm"
        raise ValueError("Reference and selected noise norms must be finite")
    if noise_norm == 0:
        if reference_norm > 0:
            diagnostic["status"] = "zero_test_direction"
            raise ValueError(
                "Cannot scale zero noise to a nonzero reference"
            )
        record_numerical_diagnostic(context, "max_svd_reference_scale", {
            "status": "zero_reference_and_test", "reference_l2": 0.0,
            "applied_l2": 0.0, "certified": False,
        })
        return selected_noise

    # Normalize before multiplying, in float64: an otherwise valid tiny test
    # direction can require a multiplier that overflows its original dtype.
    scaled_noise = [((noise.to(torch.float64) / noise_norm) * reference_norm).to(noise.dtype)
                    for noise in selected_noise]
    if any(not torch.isfinite(noise).all() for noise in scaled_noise):
        diagnostic.update(status="nonfinite_scaled_noise", reference_l2=float(reference_norm))
        raise ValueError("Reference-scaled noise cannot be represented finitely in its original dtype")
    applied_norm = torch.linalg.vector_norm(torch.cat([
        noise.reshape(-1).to(torch.float64) for noise in scaled_noise
    ]))
    diagnostic.update(
        status="matched_reference_norm", reference_l2=float(reference_norm),
        applied_l2=float(applied_norm), test_multiplier=float(reference_norm / noise_norm),
        reference_bound_status=getattr(context, "numerical_diagnostics", {}).get("lower_bound", {}).get("status"),
        reference_bound_method=bound_method, norm_matched_only=True,
        test_direction_bound_transferred=False,
    )
    return scaled_noise

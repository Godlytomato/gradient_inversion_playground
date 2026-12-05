import torch


def mse(reconstruction: torch.Tensor,
        ground_truth: torch.Tensor) -> float:

    return torch.mean(
        (reconstruction - ground_truth) ** 2
    ).item()


def denoised_mse(reconstruction: torch.Tensor, ground_truth: torch.Tensor) -> float:
    """Evaluate the post-filter error for the same aligned samples as MSE."""
    from observer.metrics.morphology import opening_closing

    pixels = reconstruction.detach().to(device="cpu", dtype=torch.float64).numpy()
    filtered = torch.from_numpy(opening_closing(pixels))
    return mse(filtered, ground_truth.detach().to(device="cpu", dtype=torch.float64))

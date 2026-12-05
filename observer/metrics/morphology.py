"""Channel-wise spatial morphology for offline and observer metrics."""
import numpy as np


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

"""Bootstrap resampling helpers for paired gate statistics (#48)."""
from __future__ import annotations

import numpy as np


def stationary_block_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of length ``n`` built from contiguous blocks (circular wrap)."""
    if n <= 0:
        raise ValueError("n must be positive")
    block_size = max(1, min(block_size, n))
    out: list[int] = []
    while len(out) < n:
        start = int(rng.integers(0, n))
        for j in range(block_size):
            out.append((start + j) % n)
            if len(out) >= n:
                break
    return np.array(out[:n], dtype=int)


def paired_max_t_exceedances(
    diffs: np.ndarray,
    *,
    candidate_index: int,
    n_bootstrap: int,
    rng: np.random.Generator,
    inference: str = "iid",
    block_size: int = 5,
) -> tuple[float, float]:
    """Return (observed_max_t, bootstrap_exceedance_fraction) for one candidate."""
    k = diffs.shape[1]
    means = diffs.mean(axis=1)
    se = diffs.std(axis=1, ddof=1) / np.sqrt(k)
    if candidate_index >= len(means):
        raise IndexError("candidate_index out of range")
    if np.any(se <= 1e-12) or not np.all(np.isfinite(se)):
        return float("nan"), 1.0
    observed = means[candidate_index] / se[candidate_index]
    centered = diffs - means[:, None]
    exceed = 0
    for _ in range(n_bootstrap):
        if inference == "block":
            idx = stationary_block_indices(k, block_size, rng)
        else:
            idx = rng.integers(0, k, size=k)
        sample = centered[:, idx]
        sample_se = sample.std(axis=1, ddof=1) / np.sqrt(k)
        if np.any(sample_se <= 1e-12) or np.max(sample.mean(axis=1) / sample_se) >= observed:
            exceed += 1
    p_exceed = exceed / n_bootstrap
    return float(observed), float(p_exceed)

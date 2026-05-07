"""Per-gene Pearson correlation between predictions and targets across spots.

Used as the primary regression metric throughout the paper. The macro
PCC reported in tables is the unweighted mean of per-gene PCC over the
1{,}767-gene panel, averaged across cohorts (and seeds).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def per_gene_pcc(pred: NDArray, target: NDArray) -> NDArray:
    """Per-gene across-spot Pearson correlation.

    Parameters
    ----------
    pred, target : array of shape ``(n_spots, n_genes)``
        Predicted and ground-truth expression. Both should be in the
        same scale (typically ``log1p`` counts).

    Returns
    -------
    pcc : array of shape ``(n_genes,)``
        Per-gene PCC. Genes with zero variance in either array get 0.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    pc = pred - pred.mean(axis=0, keepdims=True)
    tc = target - target.mean(axis=0, keepdims=True)
    num = (pc * tc).sum(axis=0)
    den = np.sqrt((pc ** 2).sum(axis=0) * (tc ** 2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, 0.0)


def macro_pcc(pred: NDArray, target: NDArray) -> float:
    """Mean of per-gene PCC, ignoring NaNs."""
    return float(np.nanmean(per_gene_pcc(pred, target)))


def top_k_pcc(pred: NDArray, target: NDArray, k: int = 50) -> float:
    """Mean PCC of the top-``k`` best-predicted genes (by per-gene PCC).

    Used in the ``top50`` column of the per-cohort raw table.
    """
    g = per_gene_pcc(pred, target)
    return float(np.nanmean(np.sort(g[~np.isnan(g)])[-k:]))

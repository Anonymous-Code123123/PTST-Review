"""Expression preprocessing utilities.

Mirrors the pipeline described in the implementation-details appendix:
``log1p`` transform on raw counts (no CPM normalisation in our default
setup), restriction to a fixed 1{,}767-gene panel, and zero-variance
gene handling at the split level.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def log1p_transform(x: NDArray) -> NDArray:
    """Element-wise ``log(1 + x)`` for non-negative count input."""
    x = np.asarray(x)
    if (x < 0).any():
        raise ValueError("log1p_transform requires non-negative counts")
    return np.log1p(x)


def filter_to_panel(
    counts: NDArray, gene_list: list[str], panel: list[str]
) -> tuple[NDArray, list[str]]:
    """Subset ``counts`` (n_spots, n_genes_full) to the columns in ``panel``.

    Genes in ``panel`` that are missing from ``gene_list`` raise. Returns
    the filtered counts (in the same order as ``panel``) and the panel
    list itself.
    """
    g2i = {g: i for i, g in enumerate(gene_list)}
    missing = [g for g in panel if g not in g2i]
    if missing:
        raise KeyError(f"Panel contains {len(missing)} genes missing from gene_list "
                       f"(first 5: {missing[:5]})")
    cols = np.array([g2i[g] for g in panel], dtype=np.int64)
    return counts[:, cols], list(panel)


def drop_zero_variance(counts: NDArray, gene_list: list[str]) -> tuple[NDArray, list[str], np.ndarray]:
    """Drop genes that are constant across the spot axis.

    Returns the filtered counts, the corresponding gene list, and a
    boolean mask of shape ``(n_genes,)`` indicating which genes were kept.
    """
    var = counts.var(axis=0)
    keep = var > 0
    return counts[:, keep], [g for g, k in zip(gene_list, keep) if k], keep


def load_panel(panel_path: str | Path) -> list[str]:
    """Load a fixed gene panel from ``.json`` or ``.txt``."""
    p = Path(panel_path)
    if p.suffix == ".json":
        payload = json.load(open(p))
        return list(payload["genes"]) if isinstance(payload, dict) and "genes" in payload else list(payload)
    return [line.strip() for line in open(p) if line.strip()]

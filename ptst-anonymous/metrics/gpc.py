"""Gene Pathway Coherence (GPC).

Per-pathway across-spot PCC averaged over genes in the pathway, then
averaged over slides / cohorts. Implementation provides two variants:

* :func:`per_slide_gpc` — paper-faithful definition: per-slide per-gene
  PCC, then average over genes in pathway, then average over slides.
* :func:`cohort_gpc`    — cohort-pooled approximation used by the
  released figures: per-(cohort, seed) per-gene PCC, then average over
  genes, then average over (cohort × seed) runs. Equivalent to the
  per-slide version when within-cohort PCC variance across slides is
  small; in our data the two correlate at r ≈ 0.97 across pathways.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from metrics.pcc import per_gene_pcc


def parse_gmt(path: str | Path) -> dict[str, list[str]]:
    """Parse an MSigDB-format ``.gmt`` file: ``name<TAB>desc<TAB>gene1<TAB>gene2…``."""
    out: dict[str, list[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[2:]:
                out[parts[0]] = [g for g in parts[2:] if g]
    return out


def pathway_indices(
    gene_list: list[str], pathways: dict[str, list[str]], min_size: int = 5
) -> dict[str, np.ndarray]:
    """Map each pathway to indices of its members in ``gene_list``."""
    g2i = {g: i for i, g in enumerate(gene_list)}
    out: dict[str, np.ndarray] = {}
    for name, members in pathways.items():
        idx = np.array(sorted({g2i[g] for g in members if g in g2i}), dtype=np.int64)
        if idx.size >= min_size:
            out[name] = idx
    return out


# ---------------------------------------------------------------------------
# Per-slide formula (HistoPrism)
# ---------------------------------------------------------------------------


def per_slide_gpc(
    pred_per_slide: list[NDArray],
    target_per_slide: list[NDArray],
    gene_list: list[str],
    pathways: dict[str, list[str]],
    min_size: int = 5,
) -> dict[str, float]:
    """Paper-faithful GPC.

    For each test slide ``i`` with predictions / targets shaped
    ``(n_spots_i, n_genes)``, compute per-gene across-spot PCC. For each
    pathway ``P_m`` (intersected with the gene panel), average those
    per-gene PCCs over genes in ``P_m`` to obtain a per-slide pathway
    score. Average those scores over slides to obtain
    ``GPC_m = (1/N) Σ_i (1/|P_m ∩ panel|) Σ_{g ∈ P_m ∩ panel} r_{i,g}``.

    Returns a dict ``{pathway: GPC_m}`` (pathways below ``min_size`` are
    skipped).
    """
    if len(pred_per_slide) != len(target_per_slide):
        raise ValueError("pred_per_slide and target_per_slide length mismatch")
    idx_by_pw = pathway_indices(gene_list, pathways, min_size=min_size)

    # Per-slide per-gene PCC: (N_slides, n_genes)
    rig = np.stack(
        [per_gene_pcc(pred_per_slide[i], target_per_slide[i])
         for i in range(len(pred_per_slide))],
        axis=0,
    )

    out: dict[str, float] = {}
    for name, idx in idx_by_pw.items():
        out[name] = float(np.nanmean(rig[:, idx]))
    return out


# ---------------------------------------------------------------------------
# Cohort-pooled approximation (used by the released figures)
# ---------------------------------------------------------------------------


def cohort_gpc(
    pred_per_run: dict[tuple, NDArray],
    target_per_run: dict[tuple, NDArray],
    gene_list: list[str],
    pathways: dict[str, list[str]],
    min_size: int = 5,
) -> dict[str, float]:
    """Cohort-pooled GPC.

    ``pred_per_run`` and ``target_per_run`` are dicts keyed by ``(cohort,
    seed)`` (or any hashable run identifier), each value is a
    ``(n_spots_in_run, n_genes)`` array. For each run we compute per-gene
    PCC over all spots in the run, then for each pathway average those
    per-gene PCCs over members in the pathway, then average across runs.
    """
    if pred_per_run.keys() != target_per_run.keys():
        raise ValueError("pred_per_run and target_per_run must have the same keys")
    idx_by_pw = pathway_indices(gene_list, pathways, min_size=min_size)

    runs = sorted(pred_per_run.keys())
    rcg = np.stack(
        [per_gene_pcc(pred_per_run[r], target_per_run[r]) for r in runs],
        axis=0,
    )  # (N_runs, n_genes)

    return {name: float(np.nanmean(rcg[:, idx])) for name, idx in idx_by_pw.items()}


def aggregate_gpc(per_pathway: dict[str, float]) -> float:
    """Mean GPC across all retained pathways (the headline 'overall GPC')."""
    if not per_pathway:
        return float("nan")
    return float(np.mean(list(per_pathway.values())))

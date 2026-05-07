"""HEST / STImage spot-level dataset.

Each dataset item is one spot:

* ``visual_tokens`` — precomputed pathology-FM patch tokens for the
  spot's $224{\\times}224$ tile, of shape ``(n_patch_tokens, dim_visual)``
  (e.g., ``(261, 1280)`` for Virchow2). The tokens are loaded from a
  memory-mapped consolidated file produced by an offline precompute
  script; they are never recomputed during training.
* ``target`` — the ``log1p``-transformed expression vector of length
  ``num_genes`` (= 1767 for the pathway1767 panel).

Slide membership and split assignment come from a JSON manifest
(``splits/hest_strict2f.json`` for HEST, ``splits/stimage_slide_disjoint.json``
for STImage-1k4M). Splits are patient-disjoint when patient IDs are
available (HEST), otherwise slide-disjoint (STImage).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from data.preprocessing import filter_to_panel, log1p_transform


class SpatialSpotDataset(Dataset):
    """Spot-level dataset reading precomputed visual tokens + raw counts.

    Parameters
    ----------
    manifest : path to a JSON dict ``{split_name: [{slide_id, n_spots,
        token_path, counts_path, patient_id?}, ...]}``.
    split : one of the keys in the manifest (e.g. ``"train"``,
        ``"val"``, ``"test"``).
    panel : list of gene symbols to subset counts to (length 1767 by
        default).
    cohorts : optional iterable of cohort identifiers to keep (e.g.
        ``["FFPE_Visium_COAD", ...]``). ``None`` keeps all.
    """

    def __init__(
        self,
        *,
        manifest: str | Path,
        split: str,
        panel: list[str],
        cohorts: Iterable[str] | None = None,
        log1p: bool = True,
    ) -> None:
        super().__init__()
        with open(manifest, "r", encoding="utf-8") as f:
            manifest_dict = json.load(f)
        if split not in manifest_dict:
            raise KeyError(f"Split '{split}' not in manifest "
                           f"(available: {sorted(manifest_dict)})")

        self.panel = list(panel)
        self.log1p = bool(log1p)
        self.cohorts = set(cohorts) if cohorts is not None else None

        # Build a flat (slide_id, spot_idx_within_slide) index so each
        # __getitem__ call resolves to one spot without loading the
        # whole slide into memory.
        self._spot_index: list[tuple[int, int]] = []
        self._slides: list[dict] = []
        for slide in manifest_dict[split]:
            if self.cohorts is not None and slide.get("cohort") not in self.cohorts:
                continue
            slide_idx = len(self._slides)
            self._slides.append(slide)
            n_spots = int(slide["n_spots"])
            self._spot_index.extend((slide_idx, j) for j in range(n_spots))

        # Token and counts handles are opened lazily per-worker.
        self._token_handles: dict[int, np.memmap] = {}
        self._counts_handles: dict[int, np.lib.npyio.NpzFile] = {}

    # -- handles ------------------------------------------------------
    def _tokens(self, slide_idx: int) -> np.memmap:
        if slide_idx not in self._token_handles:
            slide = self._slides[slide_idx]
            self._token_handles[slide_idx] = np.load(
                slide["token_path"], mmap_mode="r"
            )
        return self._token_handles[slide_idx]

    def _counts(self, slide_idx: int) -> np.lib.npyio.NpzFile:
        if slide_idx not in self._counts_handles:
            slide = self._slides[slide_idx]
            self._counts_handles[slide_idx] = np.load(slide["counts_path"])
        return self._counts_handles[slide_idx]

    # -- Dataset API ---------------------------------------------------
    def __len__(self) -> int:
        return len(self._spot_index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        slide_idx, spot_j = self._spot_index[idx]
        slide = self._slides[slide_idx]

        # (n_patch_tokens, dim_visual)
        visual = np.asarray(self._tokens(slide_idx)[spot_j], dtype=np.float32)

        counts = self._counts(slide_idx)
        # Each counts archive holds raw counts (n_spots, n_genes_full)
        # and the corresponding gene_list under "gene_list".
        x_full = counts["expression"][spot_j].astype(np.float32)
        gene_list_full = list(counts["gene_list"])
        x_panel, _ = filter_to_panel(x_full[None, :], gene_list_full, self.panel)
        target = x_panel[0]
        if self.log1p:
            target = log1p_transform(target)

        return {
            "visual_tokens": torch.from_numpy(visual),
            "target": torch.from_numpy(target),
            "slide_id": slide.get("slide_id", str(slide_idx)),
            "cohort": slide.get("cohort", ""),
        }

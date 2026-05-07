"""Evaluation entry point.

Loads a trained checkpoint, runs inference on the test split, and writes:

* ``predictions.npy`` — ``(n_spots, n_genes)``
* ``targets.npy``     — ``(n_spots, n_genes)``
* ``gene_pcc.npy``    — per-gene across-spot PCC
* ``metrics.json``    — macro PCC, top-50 PCC, per-cohort breakdown
* ``gpc.json``        — per-pathway GPC (cohort-pooled approximation)

Usage::

    python eval.py --config configs/ptst_full.yaml --ckpt runs/.../best_model.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data.dataset import SpatialSpotDataset
from data.preprocessing import load_panel
from metrics.gpc import aggregate_gpc, cohort_gpc, parse_gmt
from metrics.pcc import macro_pcc, per_gene_pcc, top_k_pcc
from train import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panel = load_panel(cfg["data"].get("panel_path", "splits/pathway1767.json"))

    ds = SpatialSpotDataset(
        manifest=cfg["data"]["manifest"], split=args.split,
        panel=panel, cohorts=cfg["data"].get("tasks"),
    )
    loader = DataLoader(
        ds, batch_size=int(cfg["eval"].get("batch_size", 128)),
        shuffle=False, num_workers=int(cfg["training"].get("num_workers", 4)),
    )

    gene_ids = torch.arange(len(panel))
    model = build_model(cfg, gene_ids=gene_ids, gene_list=panel).to(device).eval()
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)

    out_dir = Path(args.ckpt).parent / f"predictions_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    preds, tgts, cohorts = [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["visual_tokens"].to(device))
            preds.append(out["pred"].float().cpu().numpy())
            tgts.append(batch["target"].cpu().numpy())
            cohorts.extend(batch["cohort"])
    pred = np.concatenate(preds, axis=0)
    target = np.concatenate(tgts, axis=0)
    cohorts = np.array(cohorts)

    # Per-cohort split.
    metrics = {"overall_macro_pcc": macro_pcc(pred, target),
               "overall_top50_pcc": top_k_pcc(pred, target, k=50),
               "per_cohort": {}}
    for c in sorted(set(cohorts)):
        m = cohorts == c
        metrics["per_cohort"][str(c)] = {
            "macro_pcc": macro_pcc(pred[m], target[m]),
            "top50_pcc": top_k_pcc(pred[m], target[m], k=50),
            "gene_pcc": per_gene_pcc(pred[m], target[m]).tolist(),
        }
        np.save(out_dir / f"predictions_{c}.npy", pred[m])
        np.save(out_dir / f"targets_{c}.npy", target[m])
        np.save(out_dir / f"gene_pcc_{c}.npy", per_gene_pcc(pred[m], target[m]))

    json.dump(metrics, open(out_dir / "metrics.json", "w"), indent=2)
    np.save(out_dir / "predictions.npy", pred)
    np.save(out_dir / "targets.npy", target)

    # GPC (cohort-pooled approximation).
    gmt_path = cfg["eval"].get("bioscore", {}).get("gmt_path")
    if gmt_path and Path(gmt_path).is_file():
        pathways = parse_gmt(gmt_path)
        pred_per_run = {c: pred[cohorts == c] for c in sorted(set(cohorts))}
        targ_per_run = {c: target[cohorts == c] for c in sorted(set(cohorts))}
        per_path = cohort_gpc(pred_per_run, targ_per_run, panel, pathways)
        gpc_summary = {"per_pathway": per_path, "overall": aggregate_gpc(per_path)}
        json.dump(gpc_summary, open(out_dir / "gpc.json", "w"), indent=2)

    print(f"wrote evaluation outputs to {out_dir}")


if __name__ == "__main__":
    main()

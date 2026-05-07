"""Training entry point for PtST-Prefix and PtST-Gene (and the variant grid).

This is a minimal reference implementation that exercises every
component of the model. It loads a config (YAML), constructs the
appropriate :class:`PtSTPrefix` / :class:`PtSTGene` from the
``model.name`` and ``model.*`` flags, runs a Huber + Pearson training
loop with cosine LR + warmup, and saves the best checkpoint by
validation macro PCC. Distributed training is supported via
``torchrun --nproc_per_node=N`` (the runtime auto-detects the
``RANK``/``WORLD_SIZE`` env vars).

Usage
-----
::

    # single-GPU
    python train.py --config configs/ptst_full.yaml

    # 8-GPU DDP
    torchrun --nproc_per_node=8 train.py --config configs/ptst_full.yaml

The frozen gene-FM checkpoint (e.g. scGPT-spatial) and the precomputed
pathology-FM tokens (e.g. Virchow2) must be on disk; their paths are
filled in via the ``model.scgpt_path``, ``data.token_root``, and
``data.consolidated_root`` fields of the config. We do not redistribute
either checkpoint or any cohort data; please obtain them from the
original sources cited in the paper.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, DistributedSampler

from data.dataset import SpatialSpotDataset
from data.preprocessing import load_panel
from metrics.pcc import macro_pcc
from models.ptst import PtSTGene, PtSTPrefix


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_distributed() -> tuple[int, int, int]:
    """Initialise process group from torchrun env. Returns (rank, world_size, local_rank)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def is_main_process(rank: int) -> bool:
    return rank == 0


def load_scgpt_model(scgpt_path: str | Path) -> nn.Module:
    """Load a frozen scGPT-spatial backbone from a checkpoint directory.

    Replace this stub with the actual scGPT-spatial loader from the
    upstream repository. The returned object must expose:
      * ``.encoder``           — gene-symbol embedding (vocab -> D)
      * ``.value_encoder``     — expression-value embedding (scalar -> D)
      * ``.transformer_encoder`` — frozen transformer encoder

    The PtST classes register all three as buffers / submodules and
    freeze them in :class:`models.ptst._PtSTBase`.
    """
    raise NotImplementedError(
        "Plug in the scGPT-spatial loader for your environment. See the "
        "upstream scGPT-spatial repository for the canonical loader."
    )


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def huber_pearson_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    delta: float = 1.0,
    pearson_weight: float = 0.5,
) -> torch.Tensor:
    """Huber + (1 - per-gene Pearson) loss as described in the paper."""
    huber = F.huber_loss(pred, target, delta=delta)
    pc = pred - pred.mean(dim=0, keepdim=True)
    tc = target - target.mean(dim=0, keepdim=True)
    num = (pc * tc).sum(dim=0)
    den = torch.sqrt((pc ** 2).sum(dim=0) * (tc ** 2).sum(dim=0)).clamp_min(1e-8)
    pcc = (num / den).mean()
    return huber + pearson_weight * (1.0 - pcc)


# ---------------------------------------------------------------------------
# Build model from config
# ---------------------------------------------------------------------------


def build_model(cfg: dict, gene_ids: torch.Tensor, gene_list: list[str]) -> nn.Module:
    """Construct a PtST model from the config ``model`` section."""
    model_cfg = dict(cfg["model"])
    name = model_cfg.pop("name")
    scgpt_path = model_cfg.pop("scgpt_path")

    scgpt = load_scgpt_model(scgpt_path)
    base_kwargs = dict(
        scgpt_model=scgpt,
        gene_ids=gene_ids,
        num_queries=model_cfg.pop("num_queries", 16),
        perceiver_depth=model_cfg.pop("perceiver_depth", 2),
        num_heads=model_cfg.pop("num_heads", 8),
        dim_visual=model_cfg.pop("dim_visual", 1280),
        dim_latent=model_cfg.pop("dim_latent", 512),
        head_hidden_dim=model_cfg.pop("head_hidden_dim", 256),
        head_dropout=model_cfg.pop("head_dropout", 0.1),
        gene_joint_layers=model_cfg.pop("gene_joint_layers", 1),
        gene_joint_heads=model_cfg.pop("gene_joint_heads", 4),
        gene_joint_ffn_multiplier=model_cfg.pop("gene_joint_ffn_multiplier", 4.0),
        gene_joint_residual=model_cfg.pop("gene_joint_residual", True),
    )

    if name == "ptst_prefix":
        return PtSTPrefix(**base_kwargs)
    if name == "ptst_gene":
        return PtSTGene(
            anchor_genes=model_cfg.pop("anchor_genes"),
            gene_list=gene_list,
            flamingo_layers=model_cfg.pop("flamingo_layers", (4, 7, 11)),
            flamingo_heads=model_cfg.pop("flamingo_heads", 4),
            flamingo_dropout=model_cfg.pop("flamingo_dropout", 0.0),
            flamingo_init_gate=model_cfg.pop("flamingo_init_gate", 0.02),
            visual_prompt_init_scale=model_cfg.pop("visual_prompt_init_scale", 0.02),
            use_anchor_mask=model_cfg.pop("use_anchor_mask", True),
            use_visual_prompt=model_cfg.pop("use_visual_prompt", True),
            prefix_in_seq=model_cfg.pop("prefix_in_seq", True),
            **base_kwargs,
        )
    raise ValueError(f"Unknown model name: {name!r}")


# ---------------------------------------------------------------------------
# One-epoch loops
# ---------------------------------------------------------------------------


def train_one_epoch(model, loader, optimizer, scheduler, *, scaler, device, cfg, rank):
    model.train()
    delta = float(cfg["training"]["loss"].get("huber_delta", 1.0))
    pw = float(cfg["training"]["loss"].get("pearson_weight", 0.5))
    grad_clip = float(cfg["training"].get("gradient_clip", 1.0))
    for batch in loader:
        visual = batch["visual_tokens"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=cfg["training"].get("precision") == "bf16"):
            out = model(visual)
            loss = huber_pearson_loss(out["pred"], target, delta=delta, pearson_weight=pw)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()


@torch.no_grad()
def evaluate(model, loader, *, device) -> dict[str, float]:
    model.eval()
    preds, tgts = [], []
    for batch in loader:
        visual = batch["visual_tokens"].to(device, non_blocking=True)
        out = model(visual)
        preds.append(out["pred"].float().cpu().numpy())
        tgts.append(batch["target"].cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    target = np.concatenate(tgts, axis=0)
    return {"macro_pcc": macro_pcc(pred, target)}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    set_seed(int(cfg["experiment"]["seed"]) + rank)

    out_dir = Path(cfg["experiment"]["output_dir"].format(name=cfg["experiment"]["name"]))
    if is_main_process(rank):
        out_dir.mkdir(parents=True, exist_ok=True)
        json.dump(cfg, open(out_dir / "config.json", "w"), indent=2)

    panel = load_panel(cfg["data"].get("panel_path", "splits/pathway1767.json"))

    # ---- datasets / loaders ----
    train_ds = SpatialSpotDataset(
        manifest=cfg["data"]["manifest"], split="train",
        panel=panel, cohorts=cfg["data"].get("tasks"),
    )
    val_ds = SpatialSpotDataset(
        manifest=cfg["data"]["manifest"], split="val",
        panel=panel, cohorts=cfg["data"].get("tasks"),
    )
    train_sampler = DistributedSampler(train_ds, world_size, rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, world_size, rank, shuffle=False) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds, batch_size=int(cfg["training"]["batch_size"]),
        shuffle=(train_sampler is None), sampler=train_sampler,
        num_workers=int(cfg["training"].get("num_workers", 4)), pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(cfg["eval"].get("batch_size", 128)),
        shuffle=False, sampler=val_sampler,
        num_workers=int(cfg["training"].get("num_workers", 4)), pin_memory=True,
    )

    # ---- model ----
    gene_list = panel
    gene_ids = torch.arange(len(gene_list))   # placeholder; real impl maps panel -> scGPT vocab IDs
    model = build_model(cfg, gene_ids=gene_ids, gene_list=gene_list).to(device)
    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    # ---- optimiser + cosine-with-warmup ----
    lr = float(cfg["training"]["lr"])
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=float(cfg["training"].get("weight_decay", 0.01)),
    )
    epochs = int(cfg["training"]["epochs"])
    warmup = int(cfg["training"].get("warmup_epochs", 1))
    steps_per_epoch = len(train_loader)
    warmup_steps = warmup * steps_per_epoch
    total_steps = epochs * steps_per_epoch

    def lr_fn(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["training"].get("precision") == "fp16")

    best_pcc = -float("inf")
    patience = int(cfg["training"]["early_stopping"]["patience"])
    no_improve = 0
    for epoch in range(epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_one_epoch(model, train_loader, optim, scheduler,
                        scaler=scaler, device=device, cfg=cfg, rank=rank)
        metrics = evaluate(model, val_loader, device=device)
        if is_main_process(rank):
            print(f"[E{epoch+1}] val macro PCC = {metrics['macro_pcc']:.4f}")
            if metrics["macro_pcc"] > best_pcc:
                best_pcc = metrics["macro_pcc"]
                no_improve = 0
                torch.save(
                    {"model": (model.module if world_size > 1 else model).state_dict(),
                     "epoch": epoch, "val_pcc": best_pcc},
                    out_dir / "best_model.pt",
                )
            else:
                no_improve += 1
            if no_improve >= patience:
                print(f"early stop at epoch {epoch+1}")
                break

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""PtST (Prompt-tuned Spatial Transcriptomics) models.

Two model classes plus a shared base, mirroring the paper's six-variant
component grid by varying constructor flags:

* :class:`PtSTPrefix` — visual-prefix only baseline. ``Q`` learnable visual
  queries (Perceiver-resampled from a frozen pathology FM, e.g. Virchow2)
  are prepended to the masked gene-token sequence and consumed by the
  frozen gene-FM transformer; every gene-token value is the mask sentinel.
  No anchor visual prompt, no gated cross-attention, no anchor mask.

* :class:`PtSTGene` — adds three optional pieces on top of PtSTPrefix.
  Each is independently controllable through a constructor flag, which is
  how the six-variant grid in the paper is realised:

    - ``use_visual_prompt``: a learnable visual prompt is added at anchor
      gene positions only.
    - ``flamingo_layers``  : 1-indexed transformer block positions to
      insert :class:`FlamingoCrossAttention`. Empty list disables it.
    - ``use_anchor_mask``  : whether the frozen-transformer self-attention
      is restricted by the anchor-aware mask (non-anchor genes can attend
      only to {visual prefix, anchor genes}).
    - ``prefix_in_seq``    : whether the visual prefix is concatenated
      into the transformer input sequence. When ``False``, gated
      cross-attention is the only path through which gene tokens can
      read visual information.

Both models share the forward contract::

    forward(visual_tokens) -> {"pred": Tensor(B, G)}

and expose ``trainable_parameters`` / ``count_*_params`` for the
optimiser. The frozen gene-FM (gene_encoder, value_encoder,
transformer_encoder) and frozen pathology-FM weights never receive a
gradient; only the Perceiver Resampler, the Flamingo modules, the
visual prompt, the gene-joint decoder, and the regression head are
trainable. The pathology-FM tokens are precomputed offline and passed
to ``forward`` as ``visual_tokens``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from models.anchor_mask import build_anchor_self_attn_mask
from models.cross_attention import FlamingoCrossAttention
from models.decoder import GeneJointDecoder
from models.perceiver import PerceiverResampler


# Mask sentinel used by scGPT-spatial's value encoder for "expression unknown".
SCGPT_MASK_VALUE = -1


# ---------------------------------------------------------------------------
# Anchor utilities
# ---------------------------------------------------------------------------


def load_anchor_indices(
    anchor_source: str | Path | Sequence[str] | Sequence[int],
    gene_list: Sequence[str],
) -> list[int]:
    """Resolve an anchor specification to integer indices into ``gene_list``.

    Accepts:
      * a path to a JSON file containing a list of gene symbols (or a dict
        ``{"genes": [...]}``),
      * an inline list of gene symbols, or
      * an inline list of integer indices.

    Symbols missing from ``gene_list`` are silently dropped (this lets one
    organ-level panel be reused across slightly different gene sets); the
    function raises only if zero symbols match.
    """
    if isinstance(anchor_source, (str, Path)):
        with open(anchor_source, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and "genes" in payload:
            payload = payload["genes"]
        items = list(payload)
    else:
        items = list(anchor_source)

    if not items:
        raise ValueError("anchor specification is empty")

    if all(isinstance(x, int) and not isinstance(x, bool) for x in items):
        for idx in items:
            if gene_list and (idx < 0 or idx >= len(gene_list)):
                raise IndexError(
                    f"anchor index {idx} out of range [0, {len(gene_list)})"
                )
            if idx < 0:
                raise IndexError(f"anchor index {idx} is negative")
        return [int(x) for x in items]

    gene_to_idx = {g: i for i, g in enumerate(gene_list)}
    indices = [gene_to_idx[s] for s in items if s in gene_to_idx]
    if not indices:
        raise ValueError(
            f"None of the {len(items)} anchor symbols matched gene_list "
            f"(size={len(gene_list)})."
        )
    return indices


# ---------------------------------------------------------------------------
# Shared base
# ---------------------------------------------------------------------------


class _PtSTBase(nn.Module):
    """Wiring shared by both PtST variants."""

    def __init__(
        self,
        *,
        scgpt_model: nn.Module,
        gene_ids: Tensor,
        num_queries: int = 16,
        perceiver_depth: int = 2,
        num_heads: int = 8,
        dim_visual: int = 1280,
        dim_latent: int = 512,
        head_hidden_dim: int = 256,
        head_dropout: float = 0.1,
        gene_joint_layers: int = 1,
        gene_joint_heads: int = 4,
        gene_joint_ffn_multiplier: float = 4.0,
        gene_joint_residual: bool = True,
    ) -> None:
        super().__init__()
        if gene_ids.dim() != 1:
            raise ValueError("gene_ids must be a 1-D tensor of vocab IDs")
        self.register_buffer("gene_ids", gene_ids.long())
        self.num_genes = int(gene_ids.shape[0])
        self.num_queries = int(num_queries)
        self.dim_latent = int(dim_latent)

        # Frozen gene-FM (e.g. scGPT-spatial) parts.
        self.gene_encoder = scgpt_model.encoder
        self.value_encoder = scgpt_model.value_encoder
        self.transformer_encoder = scgpt_model.transformer_encoder
        for module in (self.gene_encoder, self.value_encoder, self.transformer_encoder):
            for p in module.parameters():
                p.requires_grad = False

        # Trainable Perceiver Resampler: visual tokens -> Q latent prefix queries.
        self.perceiver = PerceiverResampler(
            dim_visual=int(dim_visual),
            dim_latent=int(dim_latent),
            num_queries=int(num_queries),
            depth=int(perceiver_depth),
            num_heads=int(num_heads),
        )

        # Token-type embedding (visual=0, gene=1).
        self.token_type_emb = nn.Embedding(2, int(dim_latent))
        nn.init.normal_(self.token_type_emb.weight, std=0.02)

        # 1-layer GeneJoint decoder (gene-token self-attention + scalar head).
        self.output_head = GeneJointDecoder(
            dim=int(dim_latent),
            hidden_dim=int(head_hidden_dim),
            num_layers=int(gene_joint_layers),
            num_heads=int(gene_joint_heads),
            dropout=float(head_dropout),
            ffn_multiplier=float(gene_joint_ffn_multiplier),
            use_residual_from_input=bool(gene_joint_residual),
        )

    # -- introspection helpers ------------------------------------------------
    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # -- shared sequence-building -------------------------------------------
    def _build_gene_tokens(self, batch_size: int, device: torch.device) -> Tensor:
        """Compute ``gene_emb + value_emb(MASK)`` broadcast to the batch."""
        gene_emb = self.gene_encoder(self.gene_ids.unsqueeze(0))  # (1, G, D)
        mask_values = torch.full(
            (1, self.num_genes), float(SCGPT_MASK_VALUE),
            dtype=torch.float32, device=device,
        )
        value_emb = self.value_encoder(mask_values)  # (1, G, D)
        return (gene_emb + value_emb).expand(batch_size, -1, -1).clone()

    def _add_token_type(
        self, vis_tokens: Tensor, gene_tokens: Tensor
    ) -> tuple[Tensor, Tensor]:
        B = vis_tokens.shape[0]
        device = vis_tokens.device
        vis_type_ids = torch.zeros(B, self.num_queries, dtype=torch.long, device=device)
        gene_type_ids = torch.ones(B, self.num_genes, dtype=torch.long, device=device)
        vis_tokens = vis_tokens + self.token_type_emb(vis_type_ids)
        gene_tokens = gene_tokens + self.token_type_emb(gene_type_ids)
        return vis_tokens, gene_tokens


# ---------------------------------------------------------------------------
# PtST-Prefix
# ---------------------------------------------------------------------------


class PtSTPrefix(_PtSTBase):
    """Visual prefix only. Every gene-token value is the mask sentinel."""

    def forward(self, visual_tokens: Tensor, **_: object) -> dict[str, Tensor]:
        B = visual_tokens.shape[0]
        device = visual_tokens.device

        target_dtype = self.perceiver.queries.dtype
        if visual_tokens.dtype != target_dtype:
            visual_tokens = visual_tokens.to(dtype=target_dtype)

        vis_tokens = self.perceiver(visual_tokens)               # (B, Q, D)
        gene_tokens = self._build_gene_tokens(B, device)         # (B, G, D)
        vis_tokens, gene_tokens = self._add_token_type(vis_tokens, gene_tokens)

        seq = torch.cat([vis_tokens, gene_tokens], dim=1)        # (B, Q+G, D)
        out = self.transformer_encoder(seq)
        gene_out = out[:, self.num_queries:, :]
        return {"pred": self.output_head(gene_out)}


# ---------------------------------------------------------------------------
# PtST-Gene (and the rest of the variant grid via constructor flags)
# ---------------------------------------------------------------------------


class PtSTGene(_PtSTBase):
    """PtST-Prefix + (optionally) anchor visual prompt + gated cross-attention
    + anchor-aware self-attention mask. All three are independently
    controllable through constructor flags.

    The six-variant grid in the paper is recovered as:

    ===========================  ==================  ==============  ===============  =============
    name                         use_visual_prompt   flamingo_layers  use_anchor_mask  prefix_in_seq
    ===========================  ==================  ==============  ===============  =============
    PtST-Prefix                  False               []              False            True
    PtST-Prompt                  True                []              False            True
    PtST-Anchor                  True                []              True             True
    PtST-Visual                  False               [4, 7, 11]      False            False
    PtST-VisualPrompt            True                [4, 7, 11]      False            True
    PtST-Gene (full)             True                [4, 7, 11]      True             True
    ===========================  ==================  ==============  ===============  =============
    """

    def __init__(
        self,
        *,
        anchor_genes: str | Path | Sequence[str] | Sequence[int],
        gene_list: Sequence[str] | None = None,
        flamingo_layers: Iterable[int] = (4, 7, 11),
        flamingo_heads: int = 4,
        flamingo_dropout: float = 0.0,
        flamingo_init_gate: float = 0.02,
        visual_prompt_init_scale: float = 0.02,
        use_anchor_mask: bool = True,
        use_visual_prompt: bool = True,
        prefix_in_seq: bool = True,
        **base_kwargs,
    ) -> None:
        super().__init__(**base_kwargs)
        self.use_anchor_mask = bool(use_anchor_mask)
        self.use_visual_prompt = bool(use_visual_prompt)
        self.prefix_in_seq = bool(prefix_in_seq)

        # ---- anchor indices / mask --------------------------------------
        anchor_indices = sorted({int(i) for i in load_anchor_indices(anchor_genes, gene_list or [])})
        if anchor_indices and anchor_indices[-1] >= self.num_genes:
            raise IndexError(
                f"anchor index {anchor_indices[-1]} >= num_genes {self.num_genes}"
            )
        idx_t = torch.tensor(anchor_indices, dtype=torch.long)
        self.register_buffer("anchor_indices", idx_t, persistent=True)

        anchor_mask = torch.zeros(self.num_genes, dtype=torch.bool)
        anchor_mask[idx_t] = True
        self.register_buffer("anchor_mask", anchor_mask, persistent=True)
        self.num_anchors = int(anchor_mask.sum().item())

        # ---- learnable visual prompt (anchor positions only) ------------
        if self.use_visual_prompt:
            self.visual_prompt = nn.Parameter(
                torch.randn(self.num_anchors, self.dim_latent)
                * float(visual_prompt_init_scale)
            )
        else:
            self.register_parameter("visual_prompt", None)

        # ---- Flamingo cross-attention (one per inserted layer) ----------
        layers = sorted({int(x) for x in flamingo_layers if int(x) > 0})
        n_blocks = len(self.transformer_encoder.layers)
        for li in layers:
            if li > n_blocks:
                raise ValueError(
                    f"flamingo_layers entry {li} exceeds transformer depth {n_blocks}"
                )
        self.flamingo_layers = tuple(layers)
        self.flamingo = nn.ModuleDict({
            str(li): FlamingoCrossAttention(
                dim=self.dim_latent,
                num_heads=int(flamingo_heads),
                dropout=float(flamingo_dropout),
                init_gate=float(flamingo_init_gate),
            )
            for li in layers
        })

    # -----------------------------------------------------------------
    def forward(self, visual_tokens: Tensor, **_: object) -> dict[str, Tensor]:
        B = visual_tokens.shape[0]
        device = visual_tokens.device

        target_dtype = self.perceiver.queries.dtype
        if visual_tokens.dtype != target_dtype:
            visual_tokens = visual_tokens.to(dtype=target_dtype)

        # 1. Visual prefix tokens (always built; used as Flamingo K/V even if
        #    not concatenated into the input sequence).
        vis_tokens = self.perceiver(visual_tokens)               # (B, Q, D)

        # 2. Gene tokens with optional anchor visual prompt.
        gene_tokens = self._build_gene_tokens(B, device)         # (B, G, D)
        if self.use_visual_prompt:
            gene_tokens[:, self.anchor_indices, :] = (
                gene_tokens[:, self.anchor_indices, :] + self.visual_prompt.unsqueeze(0)
            )

        # 3. Token-type embedding.
        vis_tokens, gene_tokens = self._add_token_type(vis_tokens, gene_tokens)

        # 4. Build sequence (with or without visual prefix). Walk the
        #    transformer blocks manually so we can interleave Flamingo
        #    cross-attention and (optionally) apply the anchor-aware mask.
        if self.prefix_in_seq:
            seq = torch.cat([vis_tokens, gene_tokens], dim=1)    # (B, Q+G, D)
        else:
            seq = gene_tokens                                    # (B, G, D)

        if self.use_anchor_mask:
            attn_mask = build_anchor_self_attn_mask(
                anchor_mask=self.anchor_mask,
                num_queries=self.num_queries,
                device=device,
                dtype=seq.dtype,
                prefix_in_seq=self.prefix_in_seq,
            )
        else:
            attn_mask = None

        for layer_idx, block in enumerate(self.transformer_encoder.layers, start=1):
            seq = block(seq, src_mask=attn_mask) if attn_mask is not None else block(seq)
            key = str(layer_idx)
            if key in self.flamingo:
                if self.prefix_in_seq:
                    vis_part = seq[:, : self.num_queries, :]
                    gene_part = seq[:, self.num_queries:, :]
                    gene_part = self.flamingo[key](gene_part, vis_part)
                    seq = torch.cat([vis_part, gene_part], dim=1)
                else:
                    seq = self.flamingo[key](seq, vis_tokens)

        norm = getattr(self.transformer_encoder, "norm", None)
        if norm is not None:
            seq = norm(seq)

        gene_out = seq[:, self.num_queries:, :] if self.prefix_in_seq else seq
        return {"pred": self.output_head(gene_out)}

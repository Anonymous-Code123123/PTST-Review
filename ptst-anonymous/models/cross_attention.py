"""Gated cross-attention adapter (Flamingo-style).

Inserted between frozen gene-FM transformer blocks. Gene tokens act as
queries and visual-prefix tokens provide keys/values. Output is gated by a
learnable scalar so the frozen-transformer behaviour is preserved at
initialisation (gate ≈ ``init_gate``).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FlamingoCrossAttention(nn.Module):
    """Gated cross-attention adapter inserted between frozen transformer blocks."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        init_gate: float = 0.02,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Learnable scalar gate, initialised to ``init_gate`` via inverse sigmoid.
        init_gate = float(max(min(init_gate, 1 - 1e-4), 1e-4))
        gate_logit = math.log(init_gate / (1.0 - init_gate))
        self.gate_logit = nn.Parameter(torch.tensor(gate_logit, dtype=torch.float32))

        # Zero-initialise the residual side so the path is identity at start.
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, gene_tokens: Tensor, visual_tokens: Tensor) -> Tensor:
        """gene_tokens: (B, G, D), visual_tokens: (B, S, D) -> (B, G, D)."""
        B, G, D = gene_tokens.shape
        S = visual_tokens.shape[1]
        H = self.num_heads

        q = self.q_proj(self.norm_q(gene_tokens)).reshape(B, G, H, self.head_dim).transpose(1, 2)
        kv = self.norm_kv(visual_tokens)
        k = self.k_proj(kv).reshape(B, S, H, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).reshape(B, S, H, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, G, D)
        out = self.out_proj(out)

        gate = torch.sigmoid(self.gate_logit)
        return gene_tokens + gate * out

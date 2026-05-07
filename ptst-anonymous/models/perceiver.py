"""Perceiver Resampler for compressing visual tokens to a fixed number of latent queries."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class PerceiverResampler(nn.Module):
    """Cross-attention Perceiver that compresses a variable-length visual token
    sequence into a fixed number of latent queries.

    Architecture per layer:
        latent = latent + CrossAttention(latent, visual)
        latent = latent + FFN(latent)

    Parameters
    ----------
    dim_visual : int
        Dimension of the input visual tokens (e.g. 1280 for Virchow2).
    dim_latent : int
        Dimension of the output latent tokens (e.g. 512 to match scGPT).
    num_queries : int
        Number of learnable latent queries (default 16).
    depth : int
        Number of cross-attention + FFN layers (default 2).
    num_heads : int
        Number of attention heads (default 8).
    ff_mult : float
        FFN hidden dim multiplier relative to dim_latent (default 4.0).
    dropout : float
        Dropout rate for attention and FFN (default 0.0).
    """

    def __init__(
        self,
        dim_visual: int = 1280,
        dim_latent: int = 512,
        num_queries: int = 16,
        depth: int = 2,
        num_heads: int = 8,
        ff_mult: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim_visual = dim_visual
        self.dim_latent = dim_latent
        self.num_queries = num_queries

        # Learnable query tokens
        self.queries = nn.Parameter(torch.randn(num_queries, dim_latent) * 0.02)

        # Project visual tokens to latent dim for KV
        self.kv_proj = nn.Linear(dim_visual, dim_latent, bias=False)

        # Cross-attention layers
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(
                PerceiverLayer(
                    dim=dim_latent,
                    num_heads=num_heads,
                    ff_mult=ff_mult,
                    dropout=dropout,
                )
            )

        self.norm_out = nn.LayerNorm(dim_latent)

    def forward(self, visual_tokens: Tensor) -> Tensor:
        """
        Args:
            visual_tokens: (batch, n_visual, dim_visual) — e.g. (B, 261, 1280)

        Returns:
            (batch, num_queries, dim_latent) — e.g. (B, 16, 512)
        """
        batch_size = visual_tokens.shape[0]

        # Project visual tokens to latent dim
        kv = self.kv_proj(visual_tokens)  # (B, n_visual, dim_latent)

        # Expand queries for the batch
        latent = self.queries.unsqueeze(0).expand(batch_size, -1, -1)  # (B, Q, D)

        # Cross-attention layers
        for layer in self.layers:
            latent = layer(latent, kv)

        return self.norm_out(latent)


class PerceiverLayer(nn.Module):
    """Single Perceiver layer: cross-attention + FFN with pre-norm."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        ff_mult: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim=dim, num_heads=num_heads, dropout=dropout)

        self.norm_ff = nn.LayerNorm(dim)
        ff_dim = int(dim * ff_mult)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, latent: Tensor, kv: Tensor) -> Tensor:
        # Cross-attention with pre-norm
        latent = latent + self.cross_attn(self.norm_q(latent), self.norm_kv(kv))
        # FFN with pre-norm
        latent = latent + self.ff(self.norm_ff(latent))
        return latent


class CrossAttention(nn.Module):
    """Multi-head cross-attention: Q from latent, KV from visual."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, q_input: Tensor, kv_input: Tensor) -> Tensor:
        """
        q_input: (B, Q, D)
        kv_input: (B, S, D)
        Returns: (B, Q, D)
        """
        B, Q, D = q_input.shape
        S = kv_input.shape[1]
        H = self.num_heads

        q = self.q_proj(q_input).reshape(B, Q, H, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_input).reshape(B, S, H, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_input).reshape(B, S, H, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)  # (B, H, Q, head_dim)
        out = out.transpose(1, 2).reshape(B, Q, D)
        return self.out_proj(out)

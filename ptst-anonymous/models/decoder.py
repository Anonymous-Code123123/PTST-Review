"""Gene-Joint Prediction Decoder.

Instead of predicting each gene independently (shared MLP: per-gene hidden -> scalar),
this decoder lets gene tokens interact via self-attention before the final scalar
projection.  This forces the decoder to use gene-gene relationships and prevents
the hidden representation from collapsing to near-rank-1 (which happens when the
decoder is a shared MLP that maps 512-d -> 1 independently per gene).

Flow:
    1. Input: (B, G, D) gene token hidden states from the transformer backbone
    2. LayerNorm
    3. Gene-gene interaction: 1+ self-attention transformer layers (lightweight)
       - Self-attention among gene tokens  =>  gene-gene correlations
       - Pre-norm transformer encoder layers with GELU FFN
    4. Residual connection from input (to preserve per-gene signal)
    5. Per-gene scalar prediction: small MLP  =>  (B, G, 1) -> (B, G)

The module is designed to be a drop-in replacement for ``GeneOutputHead`` /
``ResidualGeneOutputHead``: same call signature ``forward(gene_hidden) -> Tensor``
and same output shape ``(B, G)``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class GeneJointDecoder(nn.Module):
    """Gene-joint prediction decoder with inter-gene self-attention.

    Parameters
    ----------
    dim : int
        Input hidden dimension (default 512, matches scGPT latent).
    hidden_dim : int
        Hidden dimension for the per-gene scalar MLP (default 256).
    num_layers : int
        Number of self-attention layers among gene tokens (default 1).
    num_heads : int
        Number of attention heads (default 4).
    dropout : float
        Dropout rate for attention and FFN (default 0.1).
    ffn_multiplier : float
        FFN hidden dim = dim * ffn_multiplier (default 4.0).
    use_residual_from_input : bool
        If True, add a skip connection from the raw input to the
        self-attention output before the scalar projection (default True).
    """

    def __init__(
        self,
        dim: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.1,
        ffn_multiplier: float = 4.0,
        use_residual_from_input: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.use_residual_from_input = use_residual_from_input

        # Pre-norm before self-attention layers
        self.input_norm = nn.LayerNorm(dim)

        # Self-attention among gene tokens
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=int(dim * ffn_multiplier),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.gene_self_attn = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        # Per-gene scalar projection (after self-attention)
        self.scalar_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, gene_hidden: Tensor) -> Tensor:
        """Predict expression values with gene-gene interaction.

        Args:
            gene_hidden: (B, G, D) gene token hidden states from backbone.

        Returns:
            (B, G) predicted expression values.
        """
        # 1. Normalize input
        x = self.input_norm(gene_hidden)

        # 2. Gene-gene self-attention
        x = self.gene_self_attn(x)  # (B, G, D)

        # 3. Residual from raw input (skip connection past self-attention)
        if self.use_residual_from_input:
            x = x + gene_hidden

        # 4. Per-gene scalar prediction
        return self.scalar_head(x).squeeze(-1)  # (B, G)

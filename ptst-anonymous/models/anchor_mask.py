"""Anchor-aware self-attention mask for the frozen gene-FM transformer.

Implements the routing rule from the paper:

* visual prefix tokens (if present) and **anchor** gene tokens see
  everything (their query rows are unrestricted).
* **non-anchor** gene tokens can attend only to {visual prefix, anchor
  genes}. Two non-anchor genes therefore never attend to each other.

Returned mask is an additive float mask of shape ``(S, S)`` with
``-inf`` on forbidden edges and ``0`` elsewhere; it can be passed
directly as ``src_mask`` to ``nn.TransformerEncoderLayer``.
"""
from __future__ import annotations

import torch
from torch import Tensor


def build_anchor_self_attn_mask(
    *,
    anchor_mask: Tensor,
    num_queries: int,
    device: torch.device,
    dtype: torch.dtype,
    prefix_in_seq: bool = True,
) -> Tensor:
    """Return additive self-attention mask of shape ``(Q+G, Q+G)`` (or ``(G, G)``).

    Parameters
    ----------
    anchor_mask : Tensor of shape ``(G,)`` and dtype ``bool``
        ``True`` where a gene is an anchor.
    num_queries : int
        Number of visual prefix tokens prepended to the sequence
        (``Q`` in the paper). Set to 0 if not using visual prefix.
    prefix_in_seq : bool
        Whether the visual prefix is present in the input sequence
        layout. ``True`` -> ``[Q visual queries] || [G gene tokens]``;
        ``False``     -> ``[G gene tokens]`` only.
    """
    Q = int(num_queries) if prefix_in_seq else 0
    G = int(anchor_mask.shape[0])
    S = Q + G
    is_anchor = anchor_mask.to(device)  # (G,)

    # Keys that non-anchor query rows are allowed to see.
    key_visible_to_nonanchor = torch.zeros(S, dtype=torch.bool, device=device)
    if Q > 0:
        key_visible_to_nonanchor[:Q] = True              # all visual queries
    key_visible_to_nonanchor[Q:] = is_anchor             # anchor gene keys only

    # Query rows that are non-anchor genes (the only restricted rows).
    nonanchor_query_rows = torch.zeros(S, dtype=torch.bool, device=device)
    nonanchor_query_rows[Q:] = ~is_anchor

    # Forbidden edges: non-anchor query row -> any non-allowed key column.
    forbidden = nonanchor_query_rows.unsqueeze(1) & (~key_visible_to_nonanchor).unsqueeze(0)

    float_mask = torch.zeros(S, S, dtype=dtype, device=device)
    float_mask.masked_fill_(forbidden, float("-inf"))
    return float_mask

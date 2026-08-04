"""Cold-Aware Graph Aggregation (CAGA) objective.

This module is deliberately independent of the command-line ``world`` module
so that the mathematical objective can be unit tested in isolation.
"""

from __future__ import annotations

import torch


def caga_alignment_loss(
    target_embeddings: torch.Tensor,
    counterpart_embeddings: torch.Tensor,
    neighbor_ids: torch.Tensor,
    confidence_scores: torch.Tensor,
    neighbor_mask: torch.Tensor,
    observed_degrees: torch.Tensor,
    *,
    gamma: float,
    lambda0: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute the paper's stop-gradient CAGA alignment loss.

    ``confidence_scores`` must contain 1 for observed interactions and the
    retained bounded LLM score for simulated interactions.  Rows correspond
    to cold targets and columns to their padded augmented neighborhoods.

    ``reduction='sum'`` implements the paper's literal sum over cold targets.
    The other reductions are exposed for diagnostics and unit tests.
    """

    if target_embeddings.ndim != 2 or counterpart_embeddings.ndim != 2:
        raise ValueError("target and counterpart embeddings must be rank-2 tensors")
    if neighbor_ids.shape != confidence_scores.shape or neighbor_ids.shape != neighbor_mask.shape:
        raise ValueError("neighbor ids, confidence scores, and mask must have the same shape")
    if neighbor_ids.shape[0] != target_embeddings.shape[0]:
        raise ValueError("one augmented-neighborhood row is required per target")
    if observed_degrees.numel() != target_embeddings.shape[0]:
        raise ValueError("one observed degree is required per target")
    if target_embeddings.shape[1] != counterpart_embeddings.shape[1]:
        raise ValueError("target and counterpart embedding dimensions must match")
    if not bool(torch.all(neighbor_mask.any(dim=1))):
        raise ValueError("every CAGA target must have a non-empty augmented neighborhood")
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError(f"unsupported reduction: {reduction!r}")

    safe_neighbor_ids = neighbor_ids.masked_fill(~neighbor_mask, 0)
    if bool(torch.any(safe_neighbor_ids < 0)) or bool(
        torch.any(safe_neighbor_ids >= counterpart_embeddings.shape[0])
    ):
        raise ValueError("neighbor id is outside the counterpart embedding table")

    logits = confidence_scores.to(dtype=target_embeddings.dtype)
    logits = logits.masked_fill(~neighbor_mask, float("-inf"))
    attention = torch.softmax(logits, dim=1)

    # sg(g_e): the aggregation anchor is recomputed from current collaborative
    # embeddings, then detached so only the target endpoint receives CAGA
    # gradients.
    neighbor_embeddings = counterpart_embeddings[safe_neighbor_ids].detach()
    aggregate = torch.sum(attention.unsqueeze(-1) * neighbor_embeddings, dim=1).detach()
    squared_distance = torch.sum((target_embeddings - aggregate) ** 2, dim=1)
    decay = float(lambda0) * torch.exp(
        -float(gamma) * observed_degrees.to(dtype=target_embeddings.dtype)
    )
    losses = decay * squared_distance

    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return losses.mean()

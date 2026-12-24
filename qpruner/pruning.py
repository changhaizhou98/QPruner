"""A structured pruning option for the coupled gated MLP channels in Section 3.1."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from .data import causal_lm_loss


def prune_gated_mlp(
    model: nn.Module,
    batch,
    *,
    keep: int,
    loss_fn=causal_lm_loss,
    block_prefix: str = "model.layers",
    hessian_diagonal=None,
):
    """Rank coupled channels by summed elementwise Taylor importance.

    By default use the first-order term. For Eq. 6, supply the Hessian diagonal
    keyed by full projection weight names for the same model and calibration loss.
    A caller with an existing structured pruning method can skip this step.
    """
    target = deepcopy(model).eval()
    blocks = target.get_submodule(block_prefix)
    groups = []
    weights = []
    for i, block in enumerate(blocks):
        mlp = block.mlp
        names = ("gate_proj", "up_proj", "down_proj")
        group = [getattr(mlp, k) for k in names]
        if not all(isinstance(layer, nn.Linear) for layer in group):
            raise TypeError("expected separate dense MLP projections")
        hidden = group[0].out_features
        if (
            not 0 < keep <= hidden
            or group[1].out_features != hidden
            or group[2].in_features != hidden
        ):
            raise ValueError("keep must fit the coupled MLP width")
        groups.append((mlp, names, hidden))
        for layer in group:
            weights.append(layer.weight.requires_grad_(True))
    if not weights:
        raise ValueError("no gated MLP blocks")
    loss = loss_fn(target, batch)
    if loss.ndim or not torch.isfinite(loss):
        raise ValueError("expected one finite pruning loss")
    gradients = iter(torch.autograd.grad(loss, weights))
    with torch.no_grad():
        for i, (mlp, names, hidden) in enumerate(groups):
            scores = []
            for name, axis in zip(names, (0, 0, 1), strict=True):
                weight = getattr(mlp, name).weight.float()
                term = weight * next(gradients).float()
                if hessian_diagonal is not None:
                    diag = hessian_diagonal[f"{block_prefix}.{i}.mlp.{name}.weight"]
                    if diag.shape != weight.shape:
                        raise ValueError("invalid diagonal shape")
                    term -= 0.5 * diag.to(weight) * weight.square()
                scores.append(term.abs().sum(1 - axis))
            importance = torch.stack(scores).sum(0)
            if not torch.isfinite(importance).all():
                raise ValueError("nonfinite group importance")
            selected = importance.topk(keep).indices.sort().values
            # Slice both incoming rows and their paired outgoing columns.
            for name, axis in zip(names, (0, 0, 1), strict=True):
                layer = getattr(mlp, name)
                w = layer.weight.index_select(axis, selected)
                layer.weight = nn.Parameter(w, requires_grad=False)
                layer.out_features, layer.in_features = w.shape
                if axis == 0 and layer.bias is not None:
                    layer.bias = nn.Parameter(
                        layer.bias.index_select(0, selected), requires_grad=False
                    )
            if hasattr(mlp, "intermediate_size"):
                mlp.intermediate_size = keep
    if hasattr(target, "config") and hasattr(target.config, "intermediate_size"):
        target.config.intermediate_size = keep
    return target.requires_grad_(False)

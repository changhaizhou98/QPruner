"""Algorithm 1. Evaluate fresh LoftQ adapters for every feasible bit allocation."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .core import BitwidthSearchResult, bayesian_refine_bitwidths, config_memory_bits
from .data import causal_lm_loss
from .layers import _collect_mi


class LoftQLinear(nn.Module):
    """Packed NF4 or row-wise INT8 plus a trainable rank-r residual (Eq. 10)."""

    def __init__(self, linear: nn.Linear, bits: int, rank: int = 8, dropout: float = 0.05):
        super().__init__()
        import bitsandbytes.functional as bnb

        if bits not in (4, 8) or not 1 <= rank <= min(linear.weight.shape):
            raise ValueError("use NF4 or INT8 and a rank within the projection dimensions")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bits = bits
        self.dropout = nn.Dropout(dropout)
        w = linear.weight.detach().float()
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        if bits == 4:
            # Pad only the last group so pruned dimensions need not divide 64.
            padded = F.pad(w.reshape(-1), (0, (-w.numel()) % 64)).reshape(-1, 64)
            codes, state = bnb.quantize_nf4(padded, blocksize=64)
            self.register_buffer("scales", state.absmax)
            self.register_buffer("levels", state.code)
        else:
            codes, scales, _ = bnb.int8_vectorwise_quant(w.half().contiguous())
            self.register_buffer("scales", scales)
        self.register_buffer("codes", codes)

        # One LoftQ iteration. Split the truncated SVD symmetrically so
        # B @ A reconstructs the best rank-r correction to the frozen weight.
        residual = w - self.dequantize()
        left, s, right = torch.linalg.svd(residual, full_matrices=False)
        root = s[:rank].sqrt()
        self.A = nn.Parameter((root[:, None] * right[:rank]).contiguous())
        self.B = nn.Parameter((left[:, :rank] * root).contiguous())

    def dequantize(self):
        import bitsandbytes.functional as bnb

        if self.bits == 8:
            return bnb.int8_vectorwise_dequant(self.codes, self.scales)
        n = self.out_features * self.in_features
        state = bnb.QuantState(
            absmax=self.scales,
            shape=torch.Size((math.ceil(n / 64), 64)),
            code=self.levels,
            blocksize=64,
            quant_type="nf4",
            dtype=torch.float32,
        )
        return (
            bnb.dequantize_nf4(self.codes, state)
            .flatten()[:n]
            .view(self.out_features, self.in_features)
        )

    def forward(self, x):
        base = F.linear(x, self.dequantize().to(x.dtype), self.bias)
        update = F.linear(F.linear(self.dropout(x.float()), self.A), self.B)
        return base + update.to(base.dtype)


@dataclass(frozen=True)
class RecoveryResult:
    model: nn.Module
    search: BitwidthSearchResult
    importances: dict[str, float]
    layer_sizes: dict[str, int]
    train_losses: tuple[tuple[float, ...], ...]


def _fit(model, params, batches, steps, accumulation, loss_fn, lr):
    if params[0].is_cuda:
        from bitsandbytes.optim import PagedAdamW32bit

        optimizer = PagedAdamW32bit(params, lr=lr, weight_decay=0.0)
    else:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    history = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        micros = [batches[(step * accumulation + i) % len(batches)] for i in range(accumulation)]
        counts = [1] * len(micros)
        if loss_fn is causal_lm_loss:
            counts = [int((batch["labels"][..., 1:] != -100).sum()) for batch in micros]
            if min(counts) < 1:
                raise ValueError("an LM microbatch has no supervised target tokens")
        loss = 0.0
        for batch, count in zip(micros, counts, strict=True):
            part = loss_fn(model, batch) * (count / sum(counts))
            if part.ndim or not torch.isfinite(part):
                raise ValueError("expected a finite scalar training loss")
            part.backward()
            loss += float(part.detach())
        if not any(p.grad is not None and torch.count_nonzero(p.grad) for p in params):
            raise RuntimeError("no gradient reached any adapter")
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError("nonfinite adapter gradient")
        optimizer.step()
        history.append(loss)
    if not all(torch.isfinite(p).all() for p in params):
        raise FloatingPointError("nonfinite adapter")
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    return tuple(history)


def search_qpruner(
    pruned_model: nn.Module,
    *,
    calibration_batches: Sequence[object],
    train_batches: Sequence[object],
    evaluate: Callable[[nn.Module], float],
    steps: int,
    max_memory_bits: int | None = None,
    max_average_bits: float | None = None,
    max_trials: int = 16,
    block_prefix: str = "model.layers",
    name_filter: Callable[[str], bool] | None = None,
    bins: int = 16,
    rank: int = 8,
    dropout: float = 0.05,
    learning_rate: float = 3e-4,
    accumulation: int = 2,
    loss_fn: Callable = causal_lm_loss,
    prediction_fn: Callable | None = None,
    seed: int = 0,
) -> RecoveryResult:
    """Run the paper's 4/8-bit setting starting from a structurally pruned model.

    Each batch is a microbatch. Only evaluate() supplies the validation score.
    It must score the given adapted model, with larger values preferred.
    """
    if (
        not train_batches
        or not calibration_batches
        or steps < 1
        or accumulation < 1
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("need calibration, training microbatches and positive training settings")
    blocks = {
        f"{block_prefix}.{i}": block
        for i, block in enumerate(pruned_model.get_submodule(block_prefix))
    }
    if not blocks:
        raise ValueError("no decoder blocks")
    sizes = {}
    targets = []
    for name, block in blocks.items():
        size = 0
        for suffix, linear in block.named_modules():
            path = f"{name}.{suffix}" if suffix else name
            if not isinstance(linear, nn.Linear) or (name_filter and not name_filter(path)):
                continue
            size += linear.weight.numel()
            targets.append((name, path, linear))
        if not size:
            raise ValueError(f"no selected projections in {name}")
        sizes[name] = size
    if len({id(t) for _, _, t in targets}) != len(targets):
        raise ValueError("shared projections across blocks require a shared bit decision")
    mi = _collect_mi(pruned_model, calibration_batches, blocks, prediction_fn, bins, vector=True)
    cache = {}
    history = []
    best = None
    devices = sorted({layer.weight.device.index for _, _, layer in targets if layer.weight.is_cuda})

    def objective(config):
        nonlocal best
        # Templates are never trained. Reuse deterministic quantization/SVD
        # and make fresh adapter parameters for every trial, including b0.
        memo = {}
        for name, path, linear in targets:
            key = (path, config[name])
            if key not in cache:
                cache[key] = LoftQLinear(linear, config[name], rank, dropout)
            memo[id(linear)] = deepcopy(cache[key])
        trial = deepcopy(pruned_model, memo=memo)
        trial.requires_grad_(False)
        params = [
            p.requires_grad_(True)
            for _, path, _ in targets
            for p in trial.get_submodule(path).parameters()
        ]
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            for device in devices:
                torch.cuda.default_generators[device].manual_seed(seed)
            losses = _fit(trial, params, train_batches, steps, accumulation, loss_fn, learning_rate)
            with torch.no_grad():
                score = float(evaluate(trial))
        if not math.isfinite(score):
            raise ValueError("validation score must be finite")
        history.append(losses)
        value = (score, -config_memory_bits(config, sizes))
        if best is None or value > best[0]:
            best = (value, trial)
        return score

    # Section 4 says strictly fewer than 25% of layers use eight bits.
    search = bayesian_refine_bitwidths(
        mi,
        sizes,
        objective=objective,
        candidate_bits=(4, 8),
        max_8bit_layers=(len(blocks) - 1) // 4,
        max_memory_bits=max_memory_bits,
        max_average_bits=max_average_bits,
        max_trials=max_trials,
        seed=seed,
    )
    return RecoveryResult(best[1], search, mi, sizes, tuple(history))

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import erf, sqrt

import numpy as np

BitwidthConfig = dict[str, int]
Objective = Callable[[BitwidthConfig], float]


@dataclass(frozen=True)
class QuantizedTensor:
    codes: np.ndarray
    scale: float
    bits: int

    def dequantize(self) -> np.ndarray:
        return self.codes.astype(np.float64) * self.scale


@dataclass(frozen=True)
class BitwidthEvaluation:
    config: BitwidthConfig
    score: float
    memory_bits: int


@dataclass(frozen=True)
class BitwidthSearchResult:
    config: BitwidthConfig
    score: float
    memory_bits: int
    evaluations: tuple[BitwidthEvaluation, ...]


def _as_1d(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 1:
        return array
    return array.reshape(array.shape[0], -1).mean(axis=1)


def empirical_mutual_information(x, y):
    """Equation 7 in nats. IDs are categories, so relabeling them is immaterial."""
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    if not len(x) or len(x) != len(y):
        raise ValueError("need equal nonempty arrays of categorical samples")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("non-finite calibration data")
    _, a, nx = np.unique(x, return_inverse=True, return_counts=True)
    _, b, ny = np.unique(y, return_inverse=True, return_counts=True)
    joint, nxy = np.unique(a.astype(np.int64) * len(ny) + b, return_counts=True)
    i, j = divmod(joint, len(ny))
    p = nxy / len(x)
    return max(0.0, float(p @ np.log(nxy.astype(float) * len(x) / (nx[i] * ny[j]))))


def discrete_mutual_information(x: np.ndarray, y: np.ndarray, *, bins: int = 16) -> float:
    """Estimate I(X;Y) after discretizing continuous activations."""

    if bins <= 1:
        raise ValueError("bins must be greater than 1")
    x_flat = _as_1d(np.asarray(x, dtype=np.float64))
    y_flat = _as_1d(np.asarray(y, dtype=np.float64))
    if not np.isfinite(x_flat).all() or not np.isfinite(y_flat).all():
        raise ValueError("non-finite calibration data")
    if x_flat.shape[0] != y_flat.shape[0]:
        raise ValueError("x and y must have the same number of samples")

    if np.asarray(y).ndim == 1 and np.issubdtype(np.asarray(y).dtype, np.integer):
        codes = np.searchsorted(
            np.histogram_bin_edges(x_flat, bins=bins)[1:-1], x_flat, side="right"
        )
        return empirical_mutual_information(codes, y)
    hist, _, _ = np.histogram2d(x_flat, y_flat, bins=bins)
    total = hist.sum()
    if total == 0:
        return 0.0
    pxy = hist / total
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nonzero = pxy > 0
    return float(np.sum(pxy[nonzero] * np.log(pxy[nonzero] / (px @ py)[nonzero])))


def layer_mutual_information(
    layer_outputs: Mapping[str, np.ndarray],
    predictions: np.ndarray,
    *,
    bins: int = 16,
) -> dict[str, float]:
    return {
        name: discrete_mutual_information(output, predictions, bins=bins)
        for name, output in layer_outputs.items()
    }


def _normalize_bits(candidate_bits: Sequence[int]) -> list[int]:
    bits = sorted({int(bit) for bit in candidate_bits})
    if not bits or bits[0] < 2 or bits[-1] > 8 or any(float(b) != int(b) for b in candidate_bits):
        raise ValueError("candidate_bits must contain integers in [2, 8]")
    return bits


def _memory_budget(
    layer_sizes: Mapping[str, int],
    *,
    max_memory_bits: int | None,
    max_average_bits: float | None,
) -> int:
    if not layer_sizes:
        raise ValueError("at least one layer is required")
    if max_memory_bits is not None and max_average_bits is not None:
        raise ValueError("provide one budget, in total bits or average bits")
    if any(size <= 0 for size in layer_sizes.values()):
        raise ValueError("layer_sizes must be positive")
    if max_memory_bits is None:
        if max_average_bits is None:
            raise ValueError("provide max_memory_bits or max_average_bits")
        if max_average_bits <= 0:
            raise ValueError("max_average_bits must be positive")
        return int(sum(layer_sizes.values()) * max_average_bits)
    if max_memory_bits <= 0:
        raise ValueError("max_memory_bits must be positive")
    return max_memory_bits


def config_memory_bits(config: Mapping[str, int], layer_sizes: Mapping[str, int]) -> int:
    if set(config) != set(layer_sizes):
        raise ValueError("config and layer_sizes must contain the same layers")
    return int(sum(layer_sizes[name] * int(config[name]) for name in config))


def enumerate_bitwidth_configs(
    layer_names: Sequence[str],
    layer_sizes: Mapping[str, int],
    *,
    candidate_bits: Sequence[int] = (2, 4, 8),
    max_memory_bits: int | None = None,
    max_average_bits: float | None = None,
) -> list[BitwidthConfig]:
    """Enumerate feasible mixed-precision decisions under the global memory budget."""

    names = list(layer_names)
    if len(names) != len(set(names)):
        raise ValueError("layer_names must be unique")
    if set(names) != set(layer_sizes):
        raise ValueError("layer_names and layer_sizes must contain the same layers")
    bits = _normalize_bits(candidate_bits)
    budget = _memory_budget(
        layer_sizes, max_memory_bits=max_memory_bits, max_average_bits=max_average_bits
    )

    if len(bits) ** len(names) > 100_000:
        raise ValueError("use bayesian_refine_bitwidths instead of enumerating large spaces")
    configs: list[BitwidthConfig] = []
    for choices in product(bits, repeat=len(names)):
        config = {name: int(bit) for name, bit in zip(names, choices)}
        if config_memory_bits(config, layer_sizes) <= budget:
            configs.append(config)
    configs.sort(
        key=lambda cfg: (config_memory_bits(cfg, layer_sizes), tuple(cfg[name] for name in names))
    )
    return configs


def _check_limit(limit):
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("max_8bit_layers must be a nonnegative integer")


def _within_limit(config, limit):
    return limit is None or sum(b == 8 for b in config.values()) <= limit


def allocate_bitwidths(
    importances: Mapping[str, float],
    layer_sizes: Mapping[str, int],
    *,
    candidate_bits: Sequence[int] = (2, 4, 8),
    max_memory_bits: int | None = None,
    max_average_bits: float | None = None,
    max_8bit_layers: int | None = None,
) -> BitwidthConfig:
    """Allocate mixed precision from MI/importance scores under a memory budget."""

    if set(importances) != set(layer_sizes):
        raise ValueError("importances and layer_sizes must contain the same layers")
    bits = _normalize_bits(candidate_bits)
    max_memory_bits = _memory_budget(
        layer_sizes,
        max_memory_bits=max_memory_bits,
        max_average_bits=max_average_bits,
    )

    if any(not np.isfinite(v) or v < 0 for v in importances.values()):
        raise ValueError("importances must be finite and nonnegative")
    config = {name: bits[0] for name in importances}
    _check_limit(max_8bit_layers)
    if not _within_limit(config, max_8bit_layers):
        raise ValueError("infeasible 8-bit layer limit")
    used = config_memory_bits(config, layer_sizes)
    if used > max_memory_bits:
        raise ValueError("lowest precision exceeds memory budget")

    while True:
        high = sum(b == 8 for b in config.values())
        best: tuple[float, float, str, int, int] | None = None
        for name, current in config.items():
            index = bits.index(current)
            if index == len(bits) - 1:
                continue
            next_bit = bits[index + 1]
            if next_bit == 8 and max_8bit_layers is not None and high >= max_8bit_layers:
                continue
            added = (next_bit - current) * layer_sizes[name]
            if used + added > max_memory_bits:
                continue
            gain = max(float(importances[name]), 0.0) * np.log2(next_bit / current)
            candidate = (gain / added, gain, name, next_bit, added)
            if best is None or candidate > best:
                best = candidate
        if best is None or best[1] <= 0:
            return config
        _, _, name, next_bit, added = best
        config[name] = next_bit
        used += added


def _config_features(
    config: Mapping[str, int], names: Sequence[str], bits: Sequence[int]
) -> np.ndarray:
    lo = np.log2(min(bits))
    span = np.log2(max(bits)) - lo or 1.0
    return np.array([(np.log2(config[name]) - lo) / span for name in names], dtype=np.float64)


def _rbf_kernel(x: np.ndarray, y: np.ndarray, *, length_scale: float = 0.75) -> np.ndarray:
    diff = x[:, None, :] - y[None, :, :]
    return np.exp(-0.5 * np.sum(diff * diff, axis=2) / (length_scale * length_scale))


def _normal_pdf(value: float) -> float:
    return float(np.exp(-0.5 * value * value) / np.sqrt(2.0 * np.pi))


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _expected_improvement(mu: float, sigma: float, best: float, exploration: float) -> float:
    if sigma <= 1e-12:
        return max(mu - best - exploration, 0.0)
    z = (mu - best - exploration) / sigma
    return (mu - best - exploration) * _normal_cdf(z) + sigma * _normal_pdf(z)


def _gp_scores(
    candidate_features: np.ndarray,
    train_features: np.ndarray,
    train_scores: np.ndarray,
    *,
    noise: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    kernel = _rbf_kernel(train_features, train_features) + noise * np.eye(train_features.shape[0])
    cross = _rbf_kernel(candidate_features, train_features)
    alpha = np.linalg.solve(kernel, train_scores)
    mu = cross @ alpha
    solved = np.linalg.solve(kernel, cross.T)
    var = np.maximum(1.0 - np.sum(cross * solved.T, axis=1), 1e-12)
    return mu, np.sqrt(var)


def bayesian_refine_bitwidths(
    importances: Mapping[str, float],
    layer_sizes: Mapping[str, int],
    *,
    objective: Objective,
    candidate_bits: Sequence[int] = (2, 4, 8),
    max_memory_bits: int | None = None,
    max_average_bits: float | None = None,
    max_trials: int = 16,
    init_config: BitwidthConfig | None = None,
    max_8bit_layers: int | None = None,
    exploration: float = 0.01,
    seed: int | None = None,
) -> BitwidthSearchResult:
    """QPruner-style MI initialization followed by GP expected-improvement search."""

    if set(importances) != set(layer_sizes):
        raise ValueError("importances and layer_sizes must contain the same layers")
    if max_trials <= 0:
        raise ValueError("max_trials must be positive")
    bits = _normalize_bits(candidate_bits)
    names = list(importances)
    budget = _memory_budget(
        layer_sizes, max_memory_bits=max_memory_bits, max_average_bits=max_average_bits
    )
    _check_limit(max_8bit_layers)
    if not np.isfinite(exploration) or exploration < 0:
        raise ValueError("invalid exploration offset")
    rng = np.random.default_rng(seed)
    start = (
        dict(init_config)
        if init_config is not None
        else allocate_bitwidths(
            importances,
            layer_sizes,
            candidate_bits=bits,
            max_memory_bits=budget,
            max_8bit_layers=max_8bit_layers,
        )
    )
    if any(b not in bits for b in start.values()):
        raise ValueError("init_config must use the candidate bitwidths")
    if not _within_limit(start, max_8bit_layers):
        raise ValueError("init_config exceeds 8-bit layer limit")
    if config_memory_bits(start, layer_sizes) > budget:
        raise ValueError("init_config exceeds memory budget")
    if len(bits) ** len(names) <= 4096:
        candidates = enumerate_bitwidth_configs(
            names, layer_sizes, candidate_bits=bits, max_memory_bits=budget
        )
    else:
        # Sampling starts at the cheapest feasible precision. Each additional
        # allocation is charged as it is drawn, so even a tight budget works.
        minimum = {name: bits[0] for name in names}
        slack = budget - config_memory_bits(minimum, layer_sizes)
        if slack < 0:
            raise ValueError("lowest precision exceeds memory budget")
        pool = {tuple(start[n] for n in names): start, tuple(minimum.values()): minimum}
        limit = max(128, max_trials * 8)
        if slack >= (bits[1] - bits[0]) * min(layer_sizes.values()):
            for _ in range(limit * 6):
                remaining = slack
                draw = dict(minimum)
                high = 0
                for idx in rng.permutation(len(names)):
                    name = names[idx]
                    affordable = [b for b in bits if (b - bits[0]) * layer_sizes[name] <= remaining]
                    if max_8bit_layers is not None and high >= max_8bit_layers:
                        affordable = [b for b in affordable if b != 8]
                    draw[name] = affordable[int(rng.integers(len(affordable)))]
                    high += int(draw[name] == 8)
                    remaining -= (draw[name] - bits[0]) * layer_sizes[name]
                pool[tuple(draw[n] for n in names)] = draw
                if len(pool) >= limit:
                    break
        candidates = list(pool.values())
    unevaluated = [
        dict(candidate) for candidate in candidates if _within_limit(candidate, max_8bit_layers)
    ]
    evaluations: list[BitwidthEvaluation] = []

    while unevaluated and len(evaluations) < min(max_trials, len(candidates)):
        if not evaluations:
            config = unevaluated.pop(unevaluated.index(start))
        else:
            train_x = np.vstack(
                [_config_features(item.config, names, bits) for item in evaluations]
            )
            train_y = np.asarray([item.score for item in evaluations], dtype=np.float64)
            remaining_x = np.vstack([_config_features(item, names, bits) for item in unevaluated])
            # Algorithm 1 fits the GP immediately after the MI initialization.
            # Centering makes the first acquisition independent of score offset.
            offset = train_y.mean()
            scale = train_y.std() if np.ptp(train_y) > 0 else 1.0
            mu, sigma = _gp_scores(remaining_x, train_x, (train_y - offset) / scale)
            mu = mu * scale + offset
            sigma *= scale
            best_score = float(np.max(train_y))
            acquisition = np.array(
                [
                    _expected_improvement(float(m), float(s), best_score, exploration)
                    for m, s in zip(mu, sigma)
                ]
            )
            best_value = float(np.max(acquisition))
            ties = np.flatnonzero(acquisition == best_value)
            chosen = int(rng.choice(ties))
            config = unevaluated.pop(chosen)

        score = float(objective(dict(config)))
        if not np.isfinite(score):
            raise ValueError("objective must return a finite score")
        evaluations.append(
            BitwidthEvaluation(dict(config), score, config_memory_bits(config, layer_sizes))
        )

    best = max(evaluations, key=lambda item: (item.score, -item.memory_bits))
    return BitwidthSearchResult(dict(best.config), best.score, best.memory_bits, tuple(evaluations))


def quantize_symmetric(values: np.ndarray, *, bits: int) -> QuantizedTensor:
    """Symmetric per-tensor quantization with dequantization support."""

    if not 2 <= bits <= 8:
        raise ValueError("bits must be in [2, 8]")
    array = np.asarray(values, dtype=np.float64)
    qmax = (1 << (bits - 1)) - 1
    max_abs = float(np.max(np.abs(array))) if array.size else 0.0
    if max_abs == 0.0:
        return QuantizedTensor(np.zeros_like(array, dtype=np.int64), 1.0, bits)
    scale = max_abs / qmax
    codes = np.clip(np.rint(array / scale), -qmax, qmax).astype(np.int64)
    return QuantizedTensor(codes=codes, scale=scale, bits=bits)

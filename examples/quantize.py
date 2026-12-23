"""Quantize a small, structurally pruned classifier with generated data."""

import json

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from qpruner import bayesian_refine_bitwidths, config_memory_bits
from qpruner.layers import (
    apply_mixed_precision_quantization,
    collect_linear_layer_sizes,
    collect_linear_mutual_information,
)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(23)
    x = torch.randn(640, 10)
    y = (x @ torch.randn(10, 4)).argmax(-1)
    train = slice(0, 320)
    calibration = slice(320, 448)
    validation = slice(448, 544)
    test = slice(544, None)

    dense = nn.Sequential(
        nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 8), nn.Tanh(), nn.Linear(8, 4)
    )
    optimizer = torch.optim.Adam(dense.parameters(), lr=0.025)
    for _ in range(65):
        optimizer.zero_grad(set_to_none=True)
        loss = cross_entropy(dense(x[train]), y[train])
        loss.backward()
        optimizer.step()

    # Keep 12 of 16 hidden channels using the trained incoming weight norms.
    pruned = nn.Sequential(
        nn.Linear(10, 12), nn.Tanh(), nn.Linear(12, 8), nn.Tanh(), dense[4]
    ).eval()
    with torch.no_grad():
        keep = dense[0].weight.norm(dim=1).topk(12).indices
        pruned[0].weight.copy_(dense[0].weight[keep])
        pruned[0].bias.copy_(dense[0].bias[keep])
        pruned[2].weight.copy_(dense[2].weight[:, keep])
        pruned[2].bias.copy_(dense[2].bias)
    mi = collect_linear_mutual_information(pruned, [x[calibration]], bins=8)
    sizes = collect_linear_layer_sizes(pruned)

    @torch.no_grad()
    def evaluate(config):
        trial = apply_mixed_precision_quantization(pruned, config)
        return -cross_entropy(trial(x[validation]), y[validation]).item()

    search = bayesian_refine_bitwidths(
        mi,
        sizes,
        candidate_bits=(4, 8),
        max_average_bits=6,
        objective=evaluate,
        max_trials=4,
        seed=10,
    )
    selected = apply_mixed_precision_quantization(pruned, search.config)

    with torch.no_grad():
        report = {
            "data": "synthetic_classification",
            "split_sizes": {"train": 320, "calibration": 128, "validation": 96, "test": 96},
            "mutual_information_nats": mi,
            "trials": [
                {"bits": r.config, "validation_cross_entropy": -r.score} for r in search.evaluations
            ],
            "selected_bits": search.config,
            "code_bits": config_memory_bits(search.config, sizes),
            "budget_bits": 6 * sum(sizes.values()),
            "pruned_test_cross_entropy": cross_entropy(pruned(x[test]), y[test]).item(),
            "quantized_test_cross_entropy": cross_entropy(selected(x[test]), y[test]).item(),
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

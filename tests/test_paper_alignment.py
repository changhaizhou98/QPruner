import torch
from torch import nn

torch.set_num_threads(1)

from qpruner.layers import (
    QuantizedLinear,
    collect_linear_mutual_information,
    run_qpruner_mixed_precision,
)


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 3)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(3, 2)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def test_qpruner_collects_mutual_information_from_pruned_model_outputs():
    torch.manual_seed(0)
    model = TinyBlock()
    batches = [torch.randn(8, 4), torch.randn(8, 4)]

    mi = collect_linear_mutual_information(model, batches, bins=4)

    assert set(mi) == {"fc1", "fc2"}
    assert all(value >= 0.0 for value in mi.values())


def test_qpruner_high_level_runner_matches_algorithm_flow():
    torch.manual_seed(1)
    model = TinyBlock()
    batches = [torch.randn(6, 4), torch.randn(6, 4)]

    result = run_qpruner_mixed_precision(
        model,
        batches,
        candidate_bits=(2, 4),
        max_average_bits=3.0,
        bins=4,
        seed=0,
    )

    assert set(result.importances) == {"fc1", "fc2"}
    assert set(result.plan.bitwidths) == {"fc1", "fc2"}
    assert isinstance(result.model.fc1, QuantizedLinear)
    assert isinstance(model.fc1, nn.Linear)

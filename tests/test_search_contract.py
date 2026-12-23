import numpy as np
import pytest
import torch
from torch import nn

from qpruner import bayesian_refine_bitwidths, config_memory_bits, qpruner_compress
from qpruner.layers import QuantizedLinear, _default_predictions, collect_linear_mutual_information


def test_high_dimensional_bayesian_search_only_returns_queried_configs():
    sizes = {f"layer.{i}": i + 1 for i in range(32)}
    scores = {k: 1.0 for k in sizes}
    calls = []

    def objective(config):
        calls.append(config)
        return -sum((b - 4) ** 2 for b in config.values())

    def run():
        return bayesian_refine_bitwidths(
            scores,
            sizes,
            objective=objective,
            candidate_bits=(2, 4, 8),
            max_average_bits=3.5,
            max_trials=7,
            seed=17,
        )

    winner = run()
    assert len(calls) == len({tuple(c.items()) for c in calls}) == 7
    assert all(config_memory_bits(c, sizes) <= 3.5 * sum(sizes.values()) for c in calls)
    assert winner.config in calls and winner.score == max(v.score for v in winner.evaluations)
    assert run() == winner


def test_task_score_is_never_invented_if_objective_is_missing():
    model = nn.Sequential(nn.Linear(3, 1))
    with pytest.raises(ValueError, match="objective"):
        qpruner_compress(model=model, importances={"0": 1.0}, max_average_bits=4, refine_trials=2)
    with pytest.raises(ValueError, match="finite"):
        bayesian_refine_bitwidths(
            {"a": 1.0}, {"a": 8}, max_average_bits=4, objective=lambda _: np.nan
        )
    with pytest.raises(ValueError, match="candidate bitwidths"):
        bayesian_refine_bitwidths(
            {"a": 1.0}, {"a": 8}, max_average_bits=4, init_config={"a": 3}, objective=lambda _: 0
        )


def test_next_token_class_does_not_encode_position_or_padding():
    logits = torch.tensor(
        [
            [[100.0, 0, 0], [0.0, 1, 2], [0.0, 9, 0]],
            [[0.0, 1, 20], [0.0, 0.0, 1.0], [2.0, 4.0, 0.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
    assert _default_predictions(logits, mask).tolist() == [2, 1]
    assert _default_predictions(logits[:, :2])[0].item() == 2
    with pytest.raises(ValueError, match="at least one"):
        _default_predictions(logits, mask * 0)


def test_padding_invariance_bfloat16_and_restoration():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 3, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.proj.weight.copy_(torch.eye(3))

        def forward(self, input_ids, attention_mask):
            return {"logits": self.proj(input_ids)}

    model = Model()
    x = torch.tensor([[[2, 0, 0]], [[0, 4, 0]], [[2, 0, 0]], [[0, 4, 0]]], dtype=torch.bfloat16)

    def get(padding):
        ids = torch.cat([x, torch.ones(4, padding, 3, dtype=x.dtype) * 99], dim=1)
        mask = torch.zeros(4, 1 + padding, dtype=torch.long)
        mask[:, 0] = 1
        return collect_linear_mutual_information(
            model, [{"input_ids": ids, "attention_mask": mask}], bins=2
        )

    assert get(0) == get(3)
    assert np.isclose(get(0)["proj"], np.log(2))
    assert model.training and not model.proj._forward_hooks


@pytest.mark.parametrize("bits", range(2, 9))
def test_bitpacking_partial_byte(bits):
    base = nn.Linear(13, 7, bias=False)
    packed = QuantizedLinear.from_linear(base, bits=bits)
    assert packed.packed_weight_codes.numel() == (91 * bits + 7) // 8
    qmax = (1 << (bits - 1)) - 1
    expected = (base.weight / packed.scale).round().clamp(-qmax, qmax).to(torch.int8)
    assert torch.equal(packed.weight_codes, expected)

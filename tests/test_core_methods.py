import numpy as np

from qpruner import (
    allocate_bitwidths,
    bayesian_refine_bitwidths,
    config_memory_bits,
    discrete_mutual_information,
    enumerate_bitwidth_configs,
    quantize_symmetric,
)


def test_qpruner_mi_and_bitwidth_allocation_prioritize_informative_layer():
    rng = np.random.default_rng(0)
    y = rng.normal(size=256)
    informative = y[:, None] + 0.05 * rng.normal(size=(256, 3))
    noise = rng.normal(size=(256, 3))

    mi_informative = discrete_mutual_information(informative, y, bins=8)
    mi_noise = discrete_mutual_information(noise, y, bins=8)
    config = allocate_bitwidths(
        {"informative": mi_informative, "noise": mi_noise},
        {"informative": 100, "noise": 100},
        candidate_bits=(2, 4, 8),
        max_average_bits=4,
    )

    assert mi_informative > mi_noise
    assert config["informative"] >= config["noise"]


def test_qpruner_symmetric_quantization_roundtrips_shape_and_bounds():
    tensor = np.array([-1.0, -0.2, 0.2, 1.0])
    quantized = quantize_symmetric(tensor, bits=4)

    assert quantized.codes.shape == tensor.shape
    assert quantized.codes.min() >= -7
    assert quantized.codes.max() <= 7
    assert np.allclose(quantized.dequantize(), tensor, atol=quantized.scale / 2 + 1e-12)


def test_qpruner_bayesian_refinement_evaluates_feasible_configs_and_keeps_best():
    importances = {"layers.0": 0.2, "layers.1": 1.4, "layers.2": 0.7}
    layer_sizes = {name: 64 for name in importances}
    candidates = enumerate_bitwidth_configs(
        list(importances),
        layer_sizes,
        candidate_bits=(2, 4, 8),
        max_average_bits=4,
    )

    def objective(config):
        return sum(importances[name] * np.log2(config[name]) for name in config)

    result = bayesian_refine_bitwidths(
        importances,
        layer_sizes,
        objective=objective,
        candidate_bits=(2, 4, 8),
        max_average_bits=4,
        max_trials=5,
        seed=0,
    )

    assert result.config in candidates
    assert config_memory_bits(result.config, layer_sizes) <= sum(layer_sizes.values()) * 4
    assert result.config["layers.1"] >= result.config["layers.0"]
    assert len(result.evaluations) == 5
    assert result.score == max(item.score for item in result.evaluations)

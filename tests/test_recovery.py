"""QPruner Algorithm 1 with genuine low-bit weights and adapter updates."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from qpruner import (
    LoftQLinear,
    bayesian_refine_bitwidths,
    config_memory_bits,
    discrete_mutual_information,
    prune_gated_mlp,
    search_qpruner,
)


def test_categorical_mi_cannot_merge_nearby_vocabulary_ids():
    x = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    for y in ([1, 1, 2, 2, 1, 1, 99999, 99999], [90, 90, 1, 1, 90, 90, 30, 30]):
        assert discrete_mutual_information(x, np.array(y), bins=2) == pytest.approx(np.log(2))


def test_gp_guides_the_first_proposal_and_respects_both_limits(monkeypatch):
    from qpruner import core

    calls = []
    original = core._gp_scores

    def traced(pool, training, scores):
        calls.append(len(scores))
        return original(pool, training, scores)

    monkeypatch.setattr(core, "_gp_scores", traced)
    sizes = {str(i): i + 1 for i in range(32)}
    result = bayesian_refine_bitwidths(
        {n: 1.0 for n in sizes},
        sizes,
        candidate_bits=(4, 8),
        objective=lambda cfg: -sum(cfg.values()),
        max_8bit_layers=7,
        max_average_bits=5.0,
        max_trials=6,
        seed=5,
    )
    assert calls == [1, 2, 3, 4, 5]
    for row in result.evaluations:
        assert sum(b == 8 for b in row.config.values()) <= 7
        assert row.memory_bits == config_memory_bits(row.config, sizes) <= 5 * sum(sizes.values())


@pytest.mark.parametrize("bits", [4, 8])
def test_loftq_one_iteration_is_the_rank_r_truncated_residual(bits):
    pytest.importorskip("bitsandbytes")
    linear = nn.Linear(17, 19)
    layer = LoftQLinear(linear, bits, rank=4, dropout=0.0).eval()
    base = layer.dequantize()
    residual = linear.weight.detach() - base
    error = (residual - layer.B @ layer.A).norm()
    torch.testing.assert_close(
        error, torch.linalg.svdvals(residual)[4:].norm(), rtol=1e-4, atol=1e-7
    )
    if bits == 4:
        assert layer.levels.shape == (16,) and layer.levels[7] == 0
        assert layer.codes.dtype == torch.uint8 and layer.codes.numel() == 192
    else:
        assert layer.codes.dtype == torch.int8 and layer.scales.numel() == 19
    x = torch.randn(2, 17)
    torch.testing.assert_close(
        layer(x), nn.functional.linear(x, base + layer.B @ layer.A, linear.bias)
    )


def test_pruning_and_recovery_retain_the_measured_winning_model():
    pytest.importorskip("bitsandbytes")
    transformers = pytest.importorskip("transformers")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(15)
        dense = transformers.LlamaForCausalLM(
            transformers.LlamaConfig(
                vocab_size=24,
                hidden_size=16,
                num_hidden_layers=5,
                intermediate_size=32,
                num_attention_heads=2,
                num_key_value_heads=2,
                use_cache=False,
            )
        )

        def batch(n):
            ids = torch.randint(0, 24, (n, 8))
            return {"input_ids": ids, "labels": ids.clone()}

        train = [batch(4), batch(4)]
        calibration, valid = batch(12), batch(8)
    model = prune_gated_mlp(dense, calibration, keep=24)
    assert dense.model.layers[0].mlp.gate_proj.out_features == 32
    for block in model.model.layers:
        mlp = block.mlp
        assert (
            mlp.gate_proj.out_features
            == mlp.up_proj.out_features
            == mlp.down_proj.in_features
            == 24
        )
    original = deepcopy(model.state_dict())
    scores = []

    def evaluate(candidate):
        assert not candidate.training
        assert all(
            name.endswith((".A", ".B"))
            for name, p in candidate.named_parameters()
            if p.requires_grad
        )
        for block in candidate.model.layers:
            assert block.mlp.down_proj.bits == block.self_attn.q_proj.bits
        score = -float(candidate(**valid).loss)
        scores.append(score)
        return score

    result = search_qpruner(
        model,
        calibration_batches=[calibration],
        train_batches=train,
        evaluate=evaluate,
        steps=2,
        max_average_bits=4.8,
        max_trials=5,
        seed=19,
    )
    assert len(scores) == len(result.search.evaluations) == 5 and max(scores) == result.search.score
    assert all(len(log) == 2 for log in result.train_losses)
    assert all(list(e.config.values()).count(8) <= 1 for e in result.search.evaluations)
    assert all(torch.equal(original[k], v) for k, v in model.state_dict().items())
    with torch.no_grad():
        assert -float(result.model(**valid).loss) == pytest.approx(result.search.score)
    fitted = result.model.model.layers[0].self_attn.q_proj
    initial = LoftQLinear(model.model.layers[0].self_attn.q_proj, fitted.bits)
    assert not torch.equal(initial.A, fitted.A)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_paged_adam_recovers_low_bit_candidates():
    pytest.importorskip("bitsandbytes")

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(
                nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 16)) for _ in range(5)
            )

        def forward(self, x):
            for block in self.layers:
                x = x + block(x)
            return x

    torch.manual_seed(27)
    model = Network().cuda().half()
    x = torch.randn(32, 16, device="cuda", dtype=torch.float16)

    def loss(net, batch):
        return (net(batch).float() - batch.float()).square().mean()

    result = search_qpruner(
        model,
        block_prefix="layers",
        calibration_batches=[x[:16]],
        train_batches=[x[16:20], x[20:24]],
        steps=2,
        loss_fn=loss,
        evaluate=lambda net: -float(loss(net, x[24:])),
        max_average_bits=4.8,
        max_trials=3,
    )
    assert len(result.search.evaluations) == 3
    with torch.no_grad():
        assert -float(loss(result.model, x[24:])) == pytest.approx(result.search.score)
    assert all(isinstance(block[0], LoftQLinear) for block in result.model.layers)

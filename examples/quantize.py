"""QPruner on a tiny Llama model and disjoint generated token sequences."""

import json

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from qpruner import prune_gated_mlp, search_qpruner
from qpruner.data import causal_lm_loss


def main():
    torch.set_num_threads(1)
    torch.manual_seed(23)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=5,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            use_cache=False,
            tie_word_embeddings=False,
        )
    )
    # Each example follows an arithmetic progression modulo the vocabulary.
    start, step = torch.cartesian_prod(torch.arange(64), torch.arange(1, 9)).T
    ids = (start[:, None] + step[:, None] * torch.arange(12)) % 64
    ids = ids[torch.randperm(len(ids))]

    def batch(rows):
        return {"input_ids": rows, "labels": rows.clone()}

    train, calibration, validation, test = ids.split([256, 128, 64, 64])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    for rows in train.split(8):
        optimizer.zero_grad(set_to_none=True)
        causal_lm_loss(model, batch(rows)).backward()
        optimizer.step()
    pruned = prune_gated_mlp(model, batch(calibration[:16]), keep=24)
    result = search_qpruner(
        pruned,
        calibration_batches=[batch(rows) for rows in calibration.split(16)],
        train_batches=[batch(rows) for rows in train.split(4)],
        evaluate=lambda candidate: -causal_lm_loss(candidate, batch(validation)).item(),
        steps=4,
        max_trials=5,
        max_average_bits=4.8,
        seed=10,
    )
    with torch.no_grad():
        report = {
            "data": "synthetic_token_sequences",
            "split_sizes": {"train": 256, "calibration": 128, "validation": 64, "test": 64},
            "mutual_information_nats": result.importances,
            "trials": [
                {
                    "bits": r.config,
                    "train_losses": losses,
                    "validation_nll": -r.score,
                    "code_bits": r.memory_bits,
                }
                for r, losses in zip(result.search.evaluations, result.train_losses, strict=True)
            ],
            "selected_bits": result.search.config,
            "pruned_test_nll": causal_lm_loss(pruned, batch(test)).item(),
            "recovered_test_nll": causal_lm_loss(result.model, batch(test)).item(),
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

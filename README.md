# QPruner

Recover a structurally pruned language model under a weight budget. Choose precision per decoder block using mutual information and Bayesian optimization, then validate every candidate after training fresh adapters.

[Paper · Findings of NAACL 2025](https://aclanthology.org/2025.findings-naacl.240/) · [Method source](qpruner/core.py) · [Origin in TIDAL](https://github.com/changhaizhou98/tidal-ai/tree/9862c8a34197972ebc11b5e29feda035bfee7d9e/tidal/methods/qpruner) · [BibTeX](citation.bib)

This repository provides a standalone reference implementation derived from TIDAL. It contains no original experiment logs, checkpoints or benchmark outputs. The example runs a new CPU experiment on synthetic inputs. Its scores describe that example only.

## Run the example

Use Python 3.10 or newer in a fresh environment. After installation the example runs offline.

```bash
git clone https://github.com/changhaizhou98/QPruner.git
cd QPruner
python -m pip install -e ".[hf,method,test]"
python examples/quantize.py
python -m pytest -q
```

The [CPU example](examples/quantize.py) trains a five-block Llama model on generated sequences. It removes coupled MLP channels, measures mutual information, trains adapters for every candidate, selects on validation loss and runs the selected model on a separate test split. The code exercises the full procedure with small inputs.

## Paper method

Use [`search_qpruner`](qpruner/recovery.py) for [Algorithm 1](https://aclanthology.org/2025.findings-naacl.240.pdf). Start from a structurally pruned checkpoint. Section 3.1 permits different pruning algorithms. The included [`prune_gated_mlp`](qpruner/pruning.py) is a scoped implementation for gated MLPs. It groups each gate and up row with its matching down column. It sums first-order Taylor importance by default and accepts Hessian diagonals for Eq. 6. It leaves attention heads unchanged.

```python
from qpruner import search_qpruner


def recover(pruned_model, calibration, training, validate):
    return search_qpruner(
        pruned_model,
        calibration_batches=calibration,
        train_batches=training,
        evaluate=validate,
        block_prefix="model.layers",
        max_average_bits=5,
        max_trials=16,
        steps=100,
        rank=8,
        dropout=0.05,
        learning_rate=3e-4,
        accumulation=2,
        seed=10,
    )
```

Provide separate sequences of calibration and training microbatches on the model device. For causal LMs each batch contains `input_ids`, `attention_mask` and training `labels` with padding and unsupervised positions marked `-100`. The default loss uses the model's causal LM loss. `validate(model)` must score the supplied model on independent validation data and return one finite number, with larger values preferred. Use the test split only after selection.

1. **Calibration.** Estimate Eq. 7 from the output vector of each block and the model's predicted class or token ID, both at the last valid position for sequence models. Discretize the vectors by deterministic clustering with up to `bins` centers. Class IDs are categorical. The estimator is sensitive to sample count and the number of bins.
2. **Allocation.** Start at four bits and spend available bits on upgrades using MI gain per added bit. Count weight elements from the actual projections. Enforce both the supplied total or average bit limit and the paper's strict limit of fewer than 25% eight-bit blocks. For 32 blocks this allows seven upgrades. Use `name_filter` to restrict projections.
3. **Recovery.** Use bitsandbytes groupwise NF4 and row-wise INT8. Initialize rank-8 adapters from the truncated SVD of the quantization residual (one LoftQ iteration). Each trial, including the initial one, uses fresh adapter weights, an independent optimizer and the same training order, seed and update count. The default dropout is 0.05 and the learning rate is 0.0003. Two microbatches of four give the paper's batch size of eight. Use sequences up to 256 tokens for that setting. CUDA uses paged AdamW with 32-bit optimizer state. CPU uses PyTorch AdamW.
4. **Search.** Fit the Gaussian process after the initial evaluation and choose subsequent feasible allocations by maximum expected improvement. Small spaces are enumerated. Larger spaces use a seeded feasible pool. The GP guides evaluation only. `result.model` retains the trained model for the highest measured validation score, with ties favoring fewer weight bits. `result.search.evaluations` and `result.train_losses` align one-to-one.

The clustering rule, GP kernel, example budgets and update counts are implementation choices. The budget charges the selected weights at their assigned bit widths. It excludes padding, quantization metadata, adapters, fixed layers, optimizer state and activations. The reference path reconstructs weights for dense multiplication and reuses untrained quantization and SVD templates, so the logical budget does not predict peak device memory.

## Allocation utility

The older `qpruner_compress` interface and CLI support separate per-linear planning with symmetric packed codes. Without an evaluator and refinement trials this produces a plan with a null score. It does not run the recovery procedure above.

```bash
python -m qpruner --model-id "$MODEL_DIR" --local-files-only \
  --pruner-targets targets.txt --calibration-data calibration.txt \
  --calibration-max-samples 128 --candidate-bits 4,8 \
  --max-average-bits 6 --output runs/plan
```

## Provenance

The history before the standalone package tracks the method files and shared helpers from [TIDAL at `9862c8a`](https://github.com/changhaizhou98/tidal-ai/tree/9862c8a34197972ebc11b5e29feda035bfee7d9e). Filtering by path preserves authors and dates and changes commit IDs. The [source map](HISTORY.md) links each imported revision to its original commit.

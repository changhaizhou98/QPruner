# QPruner

Choose a bit width for each linear map of a pruned model. A calibration pass estimates layer importance from mutual information. An optional Gaussian process proposes alternative configurations under the same weight budget.

[Paper · Findings of NAACL 2025](https://aclanthology.org/2025.findings-naacl.240/) · [Method source](qpruner/core.py) · [Origin in TIDAL](https://github.com/changhaizhou98/tidal-ai/tree/9862c8a34197972ebc11b5e29feda035bfee7d9e/tidal/methods/qpruner) · [BibTeX](citation.bib)

This repository provides a standalone reference implementation derived from TIDAL. It contains no original experiment logs, checkpoints or benchmark outputs. The example runs a new CPU experiment on synthetic inputs. Its scores describe that example only.

## Run the example

Use Python 3.10 or newer in a fresh environment. After installation the example runs offline.

```bash
git clone https://github.com/changhaizhou98/QPruner.git
cd QPruner
python -m pip install -e ".[hf,test]"
python examples/quantize.py
python -m pytest -q
```

The [example](examples/quantize.py) trains a small classifier on generated data and removes hidden channels. It uses separate splits for training, mutual information calibration, Bayesian search and testing. Each trial replaces the selected weights and computes validation cross-entropy. The final report includes the held-out error for both models.

## Calibrate a pruned model

Set `MODEL_DIR` to a local Hugging Face causal language model. Put module names in `targets.txt`, one per line. Use a separate `calibration.txt` with one sample per line. Start with a small subset of layers and representative texts.

```bash
python -m qpruner --model-id "$MODEL_DIR" --local-files-only \
  --pruner-targets targets.txt --calibration-data calibration.txt \
  --calibration-max-samples 128 --candidate-bits 4,8 \
  --max-average-bits 6 --output runs/plan
```

The CLI writes a plan in `summary.json` with the selected bit widths and their cost. Use the Python interface to keep the transformed model in memory or to supply a validation callback.

```python
from qpruner import qpruner_compress


def refine(pruned_model, calibration_batches, evaluate_config):
    return qpruner_compress(
        model=pruned_model,
        calibration_batches=calibration_batches,
        candidate_bits=(4, 8),
        max_average_bits=6,
        objective=evaluate_config,
        refine_trials=8,
        seed=10,
        target_roles="modern",
    )
```

The callback receives a mapping from module name to bit width. Apply that mapping to a fresh copy of the same model, perform any required recovery training and return a finite validation score. Larger scores are better. The [example](examples/quantize.py) uses negative cross-entropy. Without refinement, the reported score is null.

## Implementation scope

- Calibration uses a histogram estimate of mutual information in nats. For sequence logits, each sample contributes a mean activation and a predicted class at the last unmasked position. A custom `prediction_fn` can supply a different statistic. Small samples and the number of bins affect the estimate.
- Search starts with a greedy allocation and uses expected improvement for optional refinement. It enumerates small search spaces and samples a bounded set of feasible candidates for larger ones.
- The reference backend packs symmetric per-tensor codes using 2 to 8 bits. It differs from an NF4 or BitsAndBytes kernel. Adapter initialization and recovery fine-tuning are caller responsibilities.
- The budget counts selected weight codes. Packed byte counts include final-byte padding per matrix. Neither quantity measures activation memory, allocator peaks, or the storage for scales, biases and optional inference caches.

## Provenance

The history before the standalone package tracks the method files and shared helpers from [TIDAL at `9862c8a`](https://github.com/changhaizhou98/tidal-ai/tree/9862c8a34197972ebc11b5e29feda035bfee7d9e). Filtering by path preserves authors and dates and changes commit IDs. The [source map](HISTORY.md) links each imported revision to its original commit.

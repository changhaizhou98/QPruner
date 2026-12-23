from __future__ import annotations

import argparse
import json
from pathlib import Path

from qpruner.workflow import qpruner_compress


def parse_int_list(value: str) -> tuple[int, ...]:
    bits = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not bits:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return bits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qpruner",
        description="Mutual information and Bayesian search for mixed-precision quantization of pruned language models.",
    )
    parser.add_argument(
        "--model-id", required=True, help="Hugging Face model id or local model path."
    )
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--target-roles", default="modern")
    parser.add_argument(
        "--pruner-targets",
        default=None,
        help="Text, JSON, JSONL, or Torch state file with pruned target names.",
    )
    parser.add_argument(
        "--calibration-data",
        required=True,
        help="Plain text or JSONL file for MI calibration batches.",
    )
    parser.add_argument("--calibration-text-field", default="text")
    parser.add_argument("--calibration-max-samples", type=int, default=8)
    parser.add_argument("--calibration-max-length", type=int, default=128)
    parser.add_argument("--calibration-batch-size", type=int, default=1)
    parser.add_argument(
        "--candidate-bits",
        type=parse_int_list,
        default=(2, 4, 8),
        help="Comma-separated bitwidth candidates, e.g. 2,4,8.",
    )
    parser.add_argument(
        "--max-memory-bits",
        type=int,
        default=None,
        help="Global mixed-precision memory budget in bits.",
    )
    parser.add_argument(
        "--max-average-bits",
        type=float,
        default=None,
        help="Average bitwidth budget across selected weights.",
    )
    parser.add_argument(
        "--bins", type=int, default=16, help="Discretization bins for mutual information."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--device",
        default=None,
        help="Target device: cpu, cuda[:N], or npu[:N]. Auto-detects when omitted.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="Compute dtype: float32, float16, bfloat16, or auto. Device-aware default when omitted.",
    )
    parser.add_argument(
        "--output", default=None, help="Optional run directory. Writes summary.json when supplied."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = qpruner_compress(
        model_id=args.model_id,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
        pruner_targets=args.pruner_targets,
        calibration_data=args.calibration_data,
        calibration_text_field=args.calibration_text_field,
        calibration_max_samples=args.calibration_max_samples,
        calibration_max_length=args.calibration_max_length,
        calibration_batch_size=args.calibration_batch_size,
        target_roles=args.target_roles,
        candidate_bits=args.candidate_bits,
        max_memory_bits=args.max_memory_bits,
        max_average_bits=args.max_average_bits,
        bins=args.bins,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
    )

    if args.output:
        result.save(Path(args.output))
    print(json.dumps(result.summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

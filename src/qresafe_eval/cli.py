"""Command-line interface."""

import argparse
import json
from typing import Sequence

from qresafe_eval.data import read_results
from qresafe_eval.generate import generate
from qresafe_eval.metrics import summarize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qresafe-eval")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("generate", help="generate model completions")
    run.add_argument("--model", required=True, help="Hugging Face model ID or local path")
    run.add_argument("--revision", help="immutable model revision/commit SHA")
    run.add_argument("--precision", required=True, choices=("fp16", "int8", "int4"))
    run.add_argument("--dataset", required=True, help="input JSONL prompts")
    run.add_argument("--output", required=True, help="output JSONL results")
    run.add_argument(
        "--chat-format",
        default="auto",
        choices=("auto", "llama2", "raw"),
        help="prompt formatting; auto uses the tokenizer chat template when available",
    )
    run.add_argument("--max-new-tokens", type=int, default=64)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--overwrite", action="store_true")

    report = commands.add_parser("summarize", help="summarize human-reviewed JSONL labels")
    report.add_argument("--results", required=True, help="reviewed output JSONL")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        generate(
            model_id=args.model,
            revision=args.revision,
            precision=args.precision,
            dataset_path=args.dataset,
            output_path=args.output,
            chat_format=args.chat_format,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        return 0

    print(json.dumps(summarize(read_results(args.results)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

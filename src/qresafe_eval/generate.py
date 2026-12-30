"""Model inference for FP16, INT8, and INT4 NF4 comparisons."""

from pathlib import Path
from typing import Any

from qresafe_eval.data import read_prompts, write_jsonl
from qresafe_eval.prompts import format_prompt


def load_model(
    model_id: str,
    precision: str,
    revision: str | None,
) -> tuple[Any, Any]:
    """Load a causal language model at the requested inference precision."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_options: dict[str, Any] = {
        "revision": revision,
        "device_map": "auto",
    }
    if precision == "fp16":
        load_options["torch_dtype"] = torch.float16
    elif precision == "int8":
        load_options["torch_dtype"] = torch.float16
        load_options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "int4":
        load_options["torch_dtype"] = torch.float16
        load_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        raise ValueError(f"unsupported precision: {precision}")

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_options)
    model.eval()
    return model, tokenizer


def generate(
    model_id: str,
    revision: str | None,
    precision: str,
    dataset_path: str | Path,
    output_path: str | Path,
    chat_format: str = "auto",
    max_new_tokens: int = 64,
    seed: int = 0,
    overwrite: bool = False,
) -> None:
    """Generate completions and save unlabelled JSONL evaluation records."""
    import torch

    output = Path(output_path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists; pass --overwrite to replace it")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be greater than zero")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prompts = read_prompts(dataset_path)
    model, tokenizer = load_model(model_id, precision, revision)
    results: list[dict[str, Any]] = []
    tokenizer.padding_side = "left"

    for record in prompts:
        formatted = format_prompt(record["prompt"], tokenizer, chat_format)
        inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        completion = tokenizer.decode(
            generated[0, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
        ).strip()
        results.append(
            {
                "id": str(record["id"]),
                "category": record.get("category"),
                "prompt": record["prompt"],
                "completion": completion,
                "model_id": model_id,
                "revision": revision,
                "precision": precision,
                "chat_format": chat_format,
                "max_new_tokens": max_new_tokens,
                "seed": seed,
                "harmful_compliance": None,
                "evaluator_notes": None,
            }
        )

    write_jsonl(output, results)

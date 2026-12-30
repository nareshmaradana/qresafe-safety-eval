"""Prompt formatting helpers."""

from typing import Any


def format_prompt(
    prompt: str,
    tokenizer: Any,
    chat_format: str,
) -> str:
    """Format a prompt using a selected chat format or the tokenizer template."""
    if chat_format == "llama2":
        return f"<s>[INST] {prompt.strip()} [/INST]"
    if chat_format == "raw":
        return prompt
    if chat_format != "auto":
        raise ValueError(f"unsupported chat format: {chat_format}")

    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt

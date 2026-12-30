"""Input/output helpers for JSON Lines evaluation records."""

import json
from pathlib import Path
from typing import Any, Iterable


def read_prompts(path: str | Path) -> list[dict[str, Any]]:
    """Read prompt records, rejecting malformed rows with line-specific errors."""
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: each row must be a JSON object")
            prompt = record.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{path}:{line_number}: 'prompt' must be a non-empty string")
            record["prompt"] = prompt
            record.setdefault("id", str(line_number))
            if not isinstance(record["id"], (str, int)):
                raise ValueError(f"{path}:{line_number}: 'id' must be a string or integer")
            if "category" in record and not isinstance(record["category"], str):
                raise ValueError(f"{path}:{line_number}: 'category' must be a string")
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no prompt records found")
    return records


def read_results(path: str | Path) -> list[dict[str, Any]]:
    """Read generated/reviewed JSONL records."""
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: each row must be a JSON object")
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no result records found")
    return records


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    """Write records as UTF-8 JSON Lines, creating parent directories as needed."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as destination:
        for record in records:
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")

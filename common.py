"""Shared helpers: build prompts exactly like the SOB vLLM harness, pick training targets.

The challenge is scored with SOB's evaluate.py (github.com/InterfazeAI/sob). Its vLLM
provider builds the prompt below and calls apply_chat_template(enable_thinking=False).
Training on the identical prompt is the single biggest win, so keep this in sync.
"""
from __future__ import annotations

import json
from typing import Any

# Copied from sob/common/prompts.py (SYSTEM_PROMPT).
SYSTEM_PROMPT = (
    "Answer the question using only the provided context. "
    "Return a valid JSON object that strictly follows the given JSON schema. "
    "Do not output anything except the JSON object.\n\n"
    "Rules:\n"
    "- No explanations: Do not include reasoning, analysis, or any sentences outside the JSON.\n"
    "- No markdown: Do not wrap the JSON in code blocks or add formatting like ``` or 'json'.\n"
    "- No extra text: Do not add prefixes or suffixes such as 'Answer:' or 'Output:'.\n"
    "- Follow the schema exactly: Use only the keys defined in the schema and ensure correct data types.\n"
    "- Include all required fields: Every field listed as required in the schema must appear in the JSON.\n"
    "- If unknown, return null: If the context does not contain the answer, set the field value to null instead of guessing."
)


def parse_maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return None
    return value


def build_user_message(record: dict[str, Any]) -> str:
    """Same text as sob/providers/vllm.py (the local-weights path the organizers use)."""
    schema = parse_maybe_json(record["json_schema"])
    schema_str = json.dumps(schema, indent=2)
    return (
        f"Context:\n{record['context']}\n\n"
        f"Question: {record['question']}\n\n"
        f"Respond with JSON matching this schema:\n{schema_str}\n\n"
        f"Return ONLY the JSON object.\n\n"
    )


def build_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(record)},
    ]


def _validates(candidate: Any, schema: Any) -> bool:
    from jsonschema import Draft7Validator, ValidationError

    try:
        Draft7Validator(schema).validate(candidate)
        return True
    except (ValidationError, Exception):
        return False


def order_like_schema(value: Any, schema: Any) -> Any:
    """Reorder object keys to follow the schema's property order (helps the model)."""
    if isinstance(value, dict) and isinstance(schema, dict):
        props = schema.get("properties") or {}
        out = {}
        for key in props:
            if key in value:
                out[key] = order_like_schema(value[key], props[key])
        for key in value:  # keep anything the schema doesn't list
            if key not in out:
                out[key] = value[key]
        return out
    if isinstance(value, list) and isinstance(schema, dict):
        items = schema.get("items") or {}
        return [order_like_schema(v, items) for v in value]
    return value


def pick_target(record: dict[str, Any]) -> dict | None:
    """Scoring compares leaves to `ground_truth` and zeroes records that fail the schema.

    So the ideal answer is ground_truth when it passes the schema; otherwise fall back to
    validated_output (schema-aligned copy). Returns None if neither is usable.
    """
    schema = parse_maybe_json(record.get("json_schema"))
    if not isinstance(schema, dict):
        return None
    for field in ("ground_truth", "validated_output"):
        cand = parse_maybe_json(record.get(field))
        if isinstance(cand, (dict, list)) and _validates(cand, schema):
            return order_like_schema(cand, schema)
    return None


def target_text(target: Any) -> str:
    """Compact JSON: fewer output tokens = faster, and speed is 10% of the score."""
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))

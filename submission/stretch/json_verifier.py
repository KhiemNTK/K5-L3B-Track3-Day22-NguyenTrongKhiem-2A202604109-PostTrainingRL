"""S3: verifier for a JSON completion with a single net_quantity field."""

import json

from rlvr.verifiers import verify_integer


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Check the exact JSON schema and score the integer against the C0 answer."""
    if not isinstance(text, str) or truncated is not False:
        return 0.0
    try:
        payload = json.loads(text, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(payload, dict) or payload.keys() != {"net_quantity"}:
        return 0.0
    quantity = payload["net_quantity"]
    return verify_integer(str(quantity), answer) if type(quantity) is int else 0.0

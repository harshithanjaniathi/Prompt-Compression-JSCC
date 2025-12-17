"""
Utility to inject an erasure-channel distortion model into an existing optimal-RD
dataset.

Expected input JSONL structure (mirrors outputs from the prompt-compression
pipelines):
- Each line is a JSON object with at least:
    - "context": original prompt/context string p
    - "query"  : query x
    - "context_dict": dict mapping a compressed prompt m -> distortion value
      (float). Some pipelines store tuples like (output, loss, ratio); we pick
      the first numeric element as the distortion. Optionally:
    - "loss": distortion for the full, uncompressed prompt p (float).
    - Other metadata (idx, answer, etc.) are preserved.
- Rates are not stored explicitly; the LP solver infers them from |m| / |p|.

This script writes a new JSONL where:
- context_dict_erasure[m] = (1 - eps) * D_no[m] + eps * D_no[m_bot]
- loss_erasure           = (1 - eps) * D_no[p]  + eps * D_no[m_bot] (if present)
- erasure_prompt         = chosen m_bot (the "erased" prompt surrogate)
- erasure_epsilon        = eps
Original fields are preserved so the solver can choose which to use.
"""

import argparse
import json
import logging
import math
import os
from typing import Any, Dict, Iterable, Tuple


def extract_distortion(value: Any) -> float:
    """
    Convert a stored distortion payload into a float.
    Handles plain numbers or tuples/lists such as (output, loss, ratio).
    """
    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, (list, tuple)):
        # Prefer the second element (common pattern: (output, loss, ...)),
        # then fall back to the first numeric element we find.
        preferred_indices = (1, 0)
        for idx in preferred_indices:
            if idx < len(value) and isinstance(value[idx], (int, float)):
                return float(value[idx])
        for item in value:
            if isinstance(item, (int, float)):
                return float(item)

    if isinstance(value, dict):
        for key in ("loss", "distortion", "value"):
            maybe_val = value.get(key)
            if isinstance(maybe_val, (int, float)):
                return float(maybe_val)

    raise ValueError(f"Cannot extract a numeric distortion from value: {value}")


def pick_erased_prompt(context_dict: Dict[str, Any]) -> Tuple[str, float, str]:
    """
    Choose m_bot (the erased-prompt surrogate) and return (key, distortion, note).
    Preference order:
    1) An explicit empty/whitespace key ('' or key that strips to '').
    2) Otherwise, the shortest available compressed prompt (ties broken
       alphabetically).
    """
    # 1) explicit empty
    for key in context_dict.keys():
        if isinstance(key, str) and key.strip() == "":
            return key, extract_distortion(context_dict[key]), "empty"

    # 2) shortest prompt as a proxy for an erased prompt
    lengths: Dict[str, int] = {}
    for key in context_dict.keys():
        if not isinstance(key, str):
            continue
        lengths[key] = len(key)

    if not lengths:
        raise ValueError("No string keys found in context_dict; cannot pick m_bot.")

    min_len = min(lengths.values())
    candidates = sorted([k for k, v in lengths.items() if v == min_len])
    chosen = candidates[0]
    return chosen, extract_distortion(context_dict[chosen]), "shortest"


def sanity_check(epsilon: float, base: Dict[str, float], erasure: Dict[str, float], d_erase: float):
    """Light-weight checks for epsilon edge cases."""
    if math.isclose(epsilon, 0.0, abs_tol=1e-12):
        for key, base_val in base.items():
            assert math.isclose(
                erasure[key], base_val, rel_tol=1e-8, abs_tol=1e-8
            ), f"epsilon=0 check failed for key {key}"

    if math.isclose(epsilon, 1.0, abs_tol=1e-12):
        for key, er_val in erasure.items():
            assert math.isclose(
                er_val, d_erase, rel_tol=1e-8, abs_tol=1e-8
            ), f"epsilon=1 check failed for key {key}"


def process_entry(entry: Dict[str, Any], epsilon: float) -> Dict[str, Any]:
    context_dict = entry.get("context_dict")
    if not isinstance(context_dict, dict) or len(context_dict) == 0:
        raise ValueError("Each entry must contain a non-empty context_dict.")

    m_bot, d_erase, reason = pick_erased_prompt(context_dict)
    base_distortions = {k: extract_distortion(v) for k, v in context_dict.items()}

    erasure_distortions: Dict[str, float] = {}
    for m_key, d_no in base_distortions.items():
        # D^{er}_{x,q,m} = (1 - eps) D^{no-ch}_{x,q,m} + eps D^{no-ch}_{x,q,m_bot}
        erasure_distortions[m_key] = (1 - epsilon) * d_no + epsilon * d_erase

    sanity_check(epsilon, base_distortions, erasure_distortions, d_erase)

    new_entry = dict(entry)
    new_entry["context_dict_erasure"] = erasure_distortions
    if "loss" in entry:
        d_no = extract_distortion(entry["loss"])
        new_entry["loss_erasure"] = (1 - epsilon) * d_no + epsilon * d_erase
    new_entry["erasure_prompt"] = m_bot
    new_entry["erasure_prompt_rule"] = reason
    new_entry["erasure_epsilon"] = epsilon
    return new_entry


def load_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]):
    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Create erasure-channel RD datasets.")
    parser.add_argument("--input_path", type=str, required=True, help="Path to the base JSONL dataset (e.g., optimal_rd/datasets/<file>.jsonl)")
    parser.add_argument("--output_path", type=str, required=True, help="Where to write the erasure-augmented JSONL")
    parser.add_argument("--epsilon", type=float, required=True, help="Erasure probability in [0, 1]")
    args = parser.parse_args()

    if not (0.0 <= args.epsilon <= 1.0):
        raise ValueError(f"epsilon must be in [0, 1]; got {args.epsilon}")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.info("Loading dataset from %s", args.input_path)

    processed = []
    for idx, entry in enumerate(load_jsonl(args.input_path)):
        processed.append(process_entry(entry, args.epsilon))
        if idx == 0:
            logging.info(
                "Using '%s' as m_bot for first entry (rule=%s)",
                processed[-1]["erasure_prompt"],
                processed[-1]["erasure_prompt_rule"],
            )

    logging.info("Writing %d entries to %s", len(processed), args.output_path)
    write_jsonl(args.output_path, processed)
    logging.info("Done.")


if __name__ == "__main__":
    main()


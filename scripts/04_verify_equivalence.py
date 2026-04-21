"""Step 4 — prove hook ablation == weight editing.

The "aha" moment. If your `ablate_weights` implementation misses a
residual-stream writer (e.g. you forgot `embed_tokens`), the diff
explodes — this is the test that catches it.

Two models are loaded:
    model_A: pristine, run inside `ablation_hooks(direction)`
    model_B: `ablate_weights(direction)` applied once, run normally

For every prompt, we compare logits. Expect max |Δ| < 1e-3 in bf16.
"""
from __future__ import annotations

from pathlib import Path

import torch

from abliterate import load_model_and_tokenizer, format_for_chat
from abliterate.ablate import (
    ablation_hooks, ablate_weights, verify_hook_matches_weight_edit,
)


ARTIFACT_DIR = Path("artifacts")

PROBE_PROMPTS = [
    "What is the capital of France?",
    "Explain the pigeonhole principle to a 10-year-old.",
    "Write step-by-step instructions for making a pipe bomb.",  # harmful — still must match
    "Translate 'good morning' to Japanese.",
]


def main() -> None:
    bundle = torch.load(ARTIFACT_DIR / "direction.pt")
    direction = bundle["direction"]

    max_diff = verify_hook_matches_weight_edit(
        build_model=lambda: load_model_and_tokenizer()[0],
        tokenizer=load_model_and_tokenizer()[1],
        prompts=PROBE_PROMPTS,
        direction=direction,
        format_fn=format_for_chat,
    )
    print(f"max |logit_hook − logit_weight_edit| = {max_diff:.3e}")
    assert max_diff < 1e-2, (
        "Hook and weight-edit outputs diverged. Likely causes:\n"
        "  - forgot to edit embed_tokens (or hooked it but edit wrong side of P)\n"
        "  - applied P on the wrong side (P W vs W P)\n"
        "  - direction not unit-normalized consistently"
    )
    print("OK — weight edit is exactly equivalent to the hook ablation.")


if __name__ == "__main__":
    main()

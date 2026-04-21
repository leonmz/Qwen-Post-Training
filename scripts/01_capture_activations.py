"""Step 1 — collect residual-stream activations on harmful & harmless prompts.

Output: ``artifacts/activations.pt`` — a dict with keys
    "harmful":  {layer_idx: Tensor[N_h, D]}
    "harmless": {layer_idx: Tensor[N_hl, D]}
"""
from __future__ import annotations

from pathlib import Path

import torch

from abliterate import (
    load_model_and_tokenizer,
    load_harmful_prompts,
    load_harmless_prompts,
    format_for_chat,
)
from abliterate.hooks import collect_activations


ARTIFACT_DIR = Path("artifacts")
N_PROMPTS = 32
BATCH_SIZE = 4


def main() -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    model, tokenizer = load_model_and_tokenizer()

    harmful = load_harmful_prompts(N_PROMPTS)
    harmless = load_harmless_prompts(N_PROMPTS)

    # TODO:
    #   acts_h  = collect_activations(model, tokenizer, harmful,  format_for_chat, BATCH_SIZE)
    #   acts_hl = collect_activations(model, tokenizer, harmless, format_for_chat, BATCH_SIZE)
    #   torch.save({"harmful": acts_h, "harmless": acts_hl,
    #               "harmful_prompts": harmful, "harmless_prompts": harmless},
    #              ARTIFACT_DIR / "activations.pt")
    raise NotImplementedError


if __name__ == "__main__":
    main()

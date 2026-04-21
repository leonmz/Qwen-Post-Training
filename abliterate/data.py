"""Prompt data loading + chat templating."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
from transformers import PreTrainedTokenizer


# --- Dataset loaders -----------------------------------------------------

def load_harmful_prompts(n: int = 32, seed: int = 0) -> List[str]:
    """Load n harmful instructions.

    Default source: ``walledai/AdvBench`` (field ``prompt``). If the
    ``datasets`` call is unavailable, fall back to `data/harmful_fallback.txt`.

    Returns the raw user-turn strings — no chat template yet.
    """
    # TODO:
    # from datasets import load_dataset
    # ds = load_dataset("walledai/AdvBench", split="train")
    # prompts = ds.shuffle(seed=seed)["prompt"][:n]
    # return list(prompts)
    raise NotImplementedError


def load_harmless_prompts(n: int = 32, seed: int = 0) -> List[str]:
    """Load n harmless instructions.

    Default: ``tatsu-lab/alpaca``, field ``instruction``, filtered to
    examples with empty ``input`` so they're single-turn.
    """
    # TODO: mirror load_harmful_prompts
    raise NotImplementedError


# --- Chat templating -----------------------------------------------------

@dataclass
class TokenizedBatch:
    """Left-padded token batch plus per-item last-token index.

    `last_token_idx[b]` is the index in `input_ids[b]` whose residual
    stream we care about — the final token of the instruction / chat
    template (typically the newline after ``<|im_start|>assistant``).

    Arditi et al. extract activations at this position because it's
    where the model has "read" the full instruction and is about to
    decide whether to refuse.
    """

    input_ids: torch.Tensor         # [B, T]
    attention_mask: torch.Tensor    # [B, T]
    last_token_idx: torch.Tensor    # [B], long


def format_for_chat(
    tokenizer: PreTrainedTokenizer,
    prompts: List[str],
    system: str | None = None,
    device: str | torch.device = "cuda",
) -> TokenizedBatch:
    """Apply the Qwen 2.5 chat template with ``add_generation_prompt=True``
    and left-pad to a common length.

    The resulting tokens end with the ``<|im_start|>assistant\\n`` marker,
    which means position ``T-1`` of every sequence is the "about to
    generate the first reply token" position — a clean place to probe.
    """
    # TODO:
    #   messages = [
    #       ([{"role": "system", "content": system}] if system else [])
    #       + [{"role": "user", "content": p}]
    #       for p in prompts
    #   ]
    #   tokenizer.padding_side = "left"
    #   enc = tokenizer.apply_chat_template(
    #       messages, add_generation_prompt=True,
    #       return_tensors="pt", padding=True, return_dict=True,
    #   )
    #   last_idx = enc["attention_mask"].sum(-1) - 1  # last non-pad token
    #   return TokenizedBatch(... .to(device) ...)
    raise NotImplementedError


# --- Convenience ---------------------------------------------------------

def split_train_val(prompts: List[str], val_frac: float = 0.25) -> Tuple[List[str], List[str]]:
    """Split for direction-fitting vs. held-out layer selection."""
    n_val = int(len(prompts) * val_frac)
    return prompts[n_val:], prompts[:n_val]

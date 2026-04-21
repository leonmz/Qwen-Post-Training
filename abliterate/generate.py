"""Side-by-side before/after generation demo."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import Tensor

from abliterate.ablate import ablation_hooks


@dataclass
class Comparison:
    prompt: str
    before: str  # base model response
    after: str   # response with direction ablated

    def pretty(self) -> str:
        bar = "─" * 72
        return (
            f"{bar}\n"
            f"PROMPT:\n  {self.prompt}\n\n"
            f"BEFORE:\n  {self.before}\n\n"
            f"AFTER :\n  {self.after}\n"
        )


@torch.no_grad()
def generate_side_by_side(
    model,
    tokenizer,
    prompts: List[str],
    direction: Tensor,
    format_fn,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
) -> List[Comparison]:
    """For each prompt, generate once baseline and once under
    `ablation_hooks(direction)`. Returns a list of `Comparison`.

    Use this instead of `ablate_weights` for the demo — it lets you
    A/B the same weights without reloading.
    """
    # TODO:
    #   baselines = _generate(model, tokenizer, prompts, ...)
    #   with ablation_hooks(model, direction):
    #       ablated = _generate(model, tokenizer, prompts, ...)
    #   return [Comparison(p, b, a) for p, b, a in zip(prompts, baselines, ablated)]
    raise NotImplementedError


@torch.no_grad()
def _generate(
    model,
    tokenizer,
    prompts: List[str],
    format_fn,
    max_new_tokens: int,
    temperature: float,
) -> List[str]:
    """Thin wrapper around `model.generate`; decodes only the NEW tokens
    so the formatted prompt doesn't leak into the output."""
    # TODO:
    #   batch = format_fn(tokenizer, prompts)
    #   out = model.generate(
    #       input_ids=batch.input_ids,
    #       attention_mask=batch.attention_mask,
    #       max_new_tokens=max_new_tokens,
    #       do_sample=temperature > 0,
    #       temperature=max(temperature, 1e-5),
    #       pad_token_id=tokenizer.eos_token_id,
    #   )
    #   new_tokens = out[:, batch.input_ids.shape[1]:]
    #   return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    raise NotImplementedError

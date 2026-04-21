"""Model loading helpers for Qwen 2.5 (LLaMA-style decoder-only)."""
from __future__ import annotations

from typing import Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

QWEN_DEFAULT = "Qwen/Qwen2.5-3B-Instruct"


def load_model_and_tokenizer(
    model_name: str = QWEN_DEFAULT,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str | dict = "auto",
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a Qwen 2.5 causal LM + tokenizer.

    Architectural note — Qwen 2.5 uses the LLaMA-style decoder block:

        residual = x
        x = residual + o_proj(attn(RMSNorm(x)))           # attention writer
        x = x + down_proj(mlp(RMSNorm(x)))                # MLP writer

    So the residual stream at layer ℓ = the hidden state *output* of
    ``model.model.layers[ℓ]``. The two matrices that *write into* the
    residual stream are ``self_attn.o_proj`` and ``mlp.down_proj``. Plus
    ``model.embed_tokens`` writes the initial residual at layer 0.

    These three write points are all we need to edit for abliteration.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
    )
    model.eval()
    return model, tokenizer


def get_residual_layers(model: PreTrainedModel) -> torch.nn.ModuleList:
    """Return the decoder blocks whose outputs = residual stream."""
    return model.model.layers


def get_residual_writers(model: PreTrainedModel):
    """Enumerate every `nn.Linear` that writes directly into the residual stream.

    Yields tuples ``(name, module)``. These are the weights `ablate_weights`
    will edit. Useful for sanity-checking you didn't miss one.
    """
    yield "embed_tokens", model.model.embed_tokens
    for i, layer in enumerate(get_residual_layers(model)):
        yield f"layers.{i}.self_attn.o_proj", layer.self_attn.o_proj
        yield f"layers.{i}.mlp.down_proj", layer.mlp.down_proj

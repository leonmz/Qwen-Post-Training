"""Residual-stream activation capture via PyTorch forward hooks.

Why hook the *output* of each decoder block?
  In a LLaMA/Qwen block the attention and MLP sub-layers each add to the
  residual stream, then the block's final return value IS the residual
  stream after layer ℓ. Hooking `model.model.layers[ℓ]` gives us exactly
  `x_ℓ`, which is what Arditi et al. probe.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterable, List

import torch
from torch import Tensor

from abliterate.model import get_residual_layers


@contextmanager
def capture_residual_stream(
    model,
    layers: Iterable[int] | None = None,
):
    """Context manager yielding a dict ``{layer_idx: Tensor[B, T, D]}``.

    The dict is populated on forward pass; it is stable after the block
    exits (hooks are removed, tensors are detached).

    Example::

        with capture_residual_stream(model) as acts:
            _ = model(input_ids=x)
        # acts[12] is the residual stream after layer 12
    """
    decoder_layers = get_residual_layers(model)
    if layers is None:
        layers = range(len(decoder_layers))
    layers = list(layers)

    captured: Dict[int, Tensor] = {}
    handles = []

    def _make_hook(idx: int):
        def hook(_module, _inputs, outputs):
            # Qwen block returns a tuple; element 0 = hidden state (= residual stream)
            hs = outputs[0] if isinstance(outputs, tuple) else outputs
            captured[idx] = hs.detach()
        return hook

    # TODO: register a forward hook on decoder_layers[i] for each i in `layers`
    # for i in layers:
    #     handles.append(decoder_layers[i].register_forward_hook(_make_hook(i)))

    try:
        yield captured
    finally:
        for h in handles:
            h.remove()


def last_token_activations(
    captured: Dict[int, Tensor],
    last_token_idx: Tensor,  # [B], long
) -> Dict[int, Tensor]:
    """Gather the activation at each prompt's final instruction token.

    Input  captured[ℓ] : [B, T, D]
    Output acts[ℓ]     : [B, D]

    Using `torch.gather` along dim=1, broadcasting last_token_idx over D.
    """
    out: Dict[int, Tensor] = {}
    # TODO:
    # for layer, hs in captured.items():
    #     B, T, D = hs.shape
    #     idx = last_token_idx.view(B, 1, 1).expand(B, 1, D)
    #     out[layer] = hs.gather(dim=1, index=idx).squeeze(1)
    return out


# --- Batched driver ------------------------------------------------------

@torch.no_grad()
def collect_activations(
    model,
    tokenizer,
    prompts: List[str],
    format_fn,                 # e.g. abliterate.data.format_for_chat
    batch_size: int = 4,
    layers: Iterable[int] | None = None,
) -> Dict[int, Tensor]:
    """Run prompts through the model in batches, collect last-token
    residual-stream activations at every requested layer.

    Returns ``{layer_idx: Tensor[N, D]}`` stacked across batches.
    """
    # TODO: iterate prompts in chunks of batch_size;
    #       for each chunk: format_fn -> capture_residual_stream -> last_token_activations
    #       accumulate and finally torch.cat along dim=0 per layer.
    raise NotImplementedError

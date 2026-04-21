"""Directional ablation — the educational core.

Two equivalent implementations:

    (A) Inference-time hooks: every residual-stream activation has the
        direction's component subtracted on the fly.
    (B) Weight edit: every matrix that WRITES into the residual stream
        has its output projected to d⊥ once, then frozen.

These produce identical logits (up to fp error). (B) has zero runtime
overhead — the projection has been absorbed into the weights. This is
the key "weight editing = hooks baked in" intuition.

Contrast with LoRA SFT:
    SFT:         W ← W + A B           (add low-rank capacity)
    Abliterate:  W ← (I − d dᵀ) W      (remove rank-1 subspace from
                                        the column space of W)
Both are rank-based weight-space edits, but opposite in sign / intent.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, List

import torch
from torch import Tensor
import torch.nn as nn

from abliterate.model import get_residual_layers, get_residual_writers


# --- Core projection math ------------------------------------------------

def _unit(d: Tensor) -> Tensor:
    return d / d.norm().clamp(min=1e-8)


def _project_out(x: Tensor, d_unit: Tensor) -> Tensor:
    """Remove the component of x along d_unit.

        P x  =  x − (x · d) d            (for unit-norm d)

    Works for any trailing-dim layout: x has shape [..., D], d_unit: [D].
    """
    # (x · d) has shape [...]; broadcast to subtract
    coeff = (x * d_unit).sum(dim=-1, keepdim=True)
    return x - coeff * d_unit


# --- (A) Inference-time ablation via hooks -------------------------------

@contextmanager
def ablation_hooks(model, direction: Tensor):
    """Install forward hooks that project `direction` out of every
    residual-stream write.

    Hook targets: every decoder block output + the embedding output.
    (Same set as `get_residual_writers`, but we hook the modules' outputs
    rather than editing their weights.)

    Upon exit, hooks are removed and the model is pristine.
    """
    d = _unit(direction.to(next(model.parameters()).device,
                           dtype=next(model.parameters()).dtype))

    handles: List[torch.utils.hooks.RemovableHandle] = []

    def _block_hook(_module, _inputs, outputs):
        # Decoder block returns (hidden_state, ...) — replace element 0.
        if isinstance(outputs, tuple):
            hs = outputs[0]
            return (_project_out(hs, d),) + outputs[1:]
        return _project_out(outputs, d)

    def _embed_hook(_module, _inputs, outputs):
        return _project_out(outputs, d)

    # TODO: register hooks
    # handles.append(model.model.embed_tokens.register_forward_hook(_embed_hook))
    # for layer in get_residual_layers(model):
    #     handles.append(layer.register_forward_hook(_block_hook))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


# --- (B) Permanent weight editing ---------------------------------------

@torch.no_grad()
def ablate_weights(model, direction: Tensor) -> None:
    """Permanently remove `direction` from every residual-stream writer.

    Which matrices? In a Qwen / LLaMA block:

        residual ← residual + o_proj(attn_out)    # [D, D_attn_inner]
        residual ← residual + down_proj(mlp_out)  # [D, D_mlp_inner]

    And once, at the bottom:

        residual_0 = embed_tokens[input_ids]      # [Vocab, D] — rows are writes

    For o_proj and down_proj (weight shape [D_out = D, D_in]):
        W ← P W            where P = I − d dᵀ  on the LEFT
    This ensures every column of the output lives in d⊥.

    For embed_tokens (weight shape [V, D], where each ROW is a write):
        E ← E P            where P = I − d dᵀ  on the RIGHT
    This ensures every row (= per-token embedding) lives in d⊥.

    After this runs, the model produces the same logits as the hooked
    version, and inference cost is unchanged.
    """
    param0 = next(model.parameters())
    d = _unit(direction.to(param0.device, dtype=param0.dtype))
    D = d.shape[0]
    P = torch.eye(D, device=d.device, dtype=d.dtype) - torch.outer(d, d)

    # TODO: iterate writers and apply the correct side of P
    # for name, module in get_residual_writers(model):
    #     W = module.weight
    #     if name == "embed_tokens":
    #         # W shape [V, D] — rows are residual-space vectors
    #         W.data.copy_(W.data @ P.T)   # equivalent, since P symmetric
    #     else:
    #         # o_proj / down_proj — W shape [D, D_in] — columns live in residual space
    #         W.data.copy_(P @ W.data)


# --- (C) Equivalence check ----------------------------------------------

@torch.no_grad()
def verify_hook_matches_weight_edit(
    build_model: Callable[[], nn.Module],
    tokenizer,
    prompts: List[str],
    direction: Tensor,
    format_fn,
    atol: float = 1e-3,
) -> float:
    """Sanity check: (A) hook-ablated logits == (B) weight-edited logits.

    Loads the base model TWICE (hence `build_model` is a factory):
      - model_A: run with `ablation_hooks`
      - model_B: run after `ablate_weights`
    and returns the max |logit_A − logit_B| across all tokens.

    Expect < 1e-3 in bf16. If it's much larger, you missed a writer
    (embed_tokens is the easy one to forget) or got the P side wrong.

    This is the "aha moment" test — weight editing IS hooks, compiled.
    """
    # TODO: implement; two forward passes, compare logits.
    raise NotImplementedError

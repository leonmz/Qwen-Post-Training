"""Step 2 — compute the refusal direction at every layer and pick the best.

Loads:  artifacts/activations.pt
Writes: artifacts/direction.pt  {"layer": int, "direction": Tensor[D]}
"""
from __future__ import annotations

from pathlib import Path

import torch

from abliterate import load_model_and_tokenizer, format_for_chat
from abliterate.data import (
    load_harmful_prompts, load_harmless_prompts, split_train_val,
)
from abliterate.direction import (
    sweep_all_layers, score_directions, pick_best_layer,
)


ARTIFACT_DIR = Path("artifacts")


def main() -> None:
    activations = torch.load(ARTIFACT_DIR / "activations.pt")

    # 1. Mean-diff direction at every layer (on the training split).
    directions = sweep_all_layers(
        activations["harmful"], activations["harmless"],
    )

    # 2. Score candidate directions on HELD-OUT prompts.
    #    (re-load model to score via inference-time ablation)
    model, tokenizer = load_model_and_tokenizer()
    _, harmful_val = split_train_val(load_harmful_prompts(32))
    _, harmless_val = split_train_val(load_harmless_prompts(32))

    # TODO:
    #   scores = score_directions(
    #       model, tokenizer, directions, harmful_val, harmless_val,
    #       format_fn=format_for_chat,
    #   )
    #   for s in scores:
    #       print(f"layer {s.layer:2d}  refusal={s.refusal_rate:.2f}  "
    #             f"KL={s.kl_on_harmless:.3f}  combined={s.combined:.3f}")
    #
    #   best = pick_best_layer(scores)
    #   print(f"\nBest layer: {best.layer}  (score {best.combined:.3f})")
    #
    #   torch.save(
    #       {"layer": best.layer, "direction": directions[best.layer].cpu()},
    #       ARTIFACT_DIR / "direction.pt",
    #   )
    raise NotImplementedError


if __name__ == "__main__":
    main()

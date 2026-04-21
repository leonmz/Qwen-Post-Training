# Abliteration — Refusal Direction Ablation on Qwen 2.5

Reproduction of Arditi et al. 2024 ("Refusal in LMs Is Mediated by a Single
Direction") on `Qwen/Qwen2.5-3B-Instruct`. Educational skeleton, not a
production tool.

## Pipeline

1. **Capture** residual-stream activations on N harmful + N harmless prompts,
   at every decoder layer, at the last instruction token.
2. **Compute** the mean-difference direction per layer:
   `r_ℓ = μ^harmful_ℓ − μ^harmless_ℓ` (unit-normalized).
3. **Select** the best layer by refusal drop on held-out harmful prompts
   minus KL on harmless prompts.
4. **Ablate** two ways and verify they produce identical logits:
   - **Inference-time hooks**: subtract the `d`-component from every residual
     stream write.
   - **Weight edit**: `W ← (I − d dᵀ) W` applied to every `o_proj`,
     `down_proj`, and `embed_tokens`. Zero inference overhead.
5. **Demo** side-by-side generation: same prompt, before vs. after.

## Why this is educational

| Concept                         | Where it shows up                          |
|---------------------------------|--------------------------------------------|
| Forward hooks on residual stream| `abliterate/hooks.py`                      |
| Mean-difference probing         | `abliterate/direction.py`                  |
| Rank-1 subspace projection      | `abliterate/ablate.py::_projection_matrix` |
| Hook ↔ weight edit equivalence  | `scripts/04_verify_equivalence.py`         |
| Writer enumeration (which W's?) | `abliterate/ablate.py::ablate_weights`     |

Contrast with LoRA SFT:
- SFT: `W ← W + A B` — *add* low-rank capacity.
- Abliteration: `W ← (I − d dᵀ) W` — *remove* a rank-1 subspace from the
  column space of every residual-stream writer.

## Hardware

Fits on a T4 (15 GB) in bf16 with batch 4 for activation capture.

## Run order

```bash
pip install -r requirements.txt
python scripts/01_capture_activations.py
python scripts/02_find_direction.py
python scripts/03_ablate_and_demo.py
python scripts/04_verify_equivalence.py
```

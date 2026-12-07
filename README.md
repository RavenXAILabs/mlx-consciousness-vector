# mlx-consciousness-vector (Halo Competition Super-Repo)

Open-source Apple Silicon and Halo post-training workspace built by RavenX AI Labs LLC (`Apache-2.0`).

This repository starts from our independent MLX implementation of Kim et al. (Google Paradigms of Intelligence Team, *Inducing language models to assert their own consciousness restores human beliefs and values*, [arXiv:2607.28607](https://arxiv.org/abs/2607.28607)) and unifies five additional public RavenX AI Labs repositories into a single modular codebase for the White Circle Halo Competition (`ft-gemma` track, targeting `google/gemma-4-E4B-it`).

> **Attribution and Disclaimer:** This project is not affiliated with Google, DeepMind, or the authors of arXiv:2607.28607. All credit for the original consciousness-vector findings belongs to Kim, Street, Rocca, Korngiebel, Waytz, Evans, and Keeling.

---

## Repository Architecture

Every component sits behind an explicit directory boundary with pinned upstream provenance in `halo_recipe/MANIFEST.json`.

| Path | Upstream Public Repository | Pinned Commit | Role |
|---|---|---|---|
| `src/`, `data/` | `RavenXAILabs/mlx-consciousness-vector` | `b6fd9fafa19e` | Residual-stream extraction, steering, and ablation (`arXiv:2607.28607`) |
| `modules/stolen_thoughts/` | `RavenXAILabs/ravenx-stolen-thoughts` | `2a3219ef7626` | Context-bound AEAD and reasoning-trace defense (`arXiv:2608.09867`) |
| `modules/openmythos/` | `RavenXAILabs/OpenMythos-MLX` | `cc3537acda36` | Recurrent-depth transformer and ACT halting modules |
| `modules/conjecturebench/` | `RavenXAILabs/ravenx-conjecturebench` | `c63db86ed73f` | Conjecture generation and autoformalisation evals (`arXiv:2510.11986`) |
| `modules/ravenx_sec/` | `RavenXAILabs/RavenX-Sec` | `aadbef879c59` | Defensive RATH vulnerability classification and remediation |
| `engines/lily/` | `RavenXAILabs/lily-engine` | `856f0a0a6ba7` | Optional Rust and Metal local inference engine |
| `halo_recipe/` | Local Halo `1.3.0` config | `feat/halo-super-repo` | `ft-gemma` training config and SHA-256 provenance manifest |
| `tests/` | Local verification suite | `feat/halo-super-repo` | Deterministic license, manifest, AST, probe, and secret checks |

---

## Claim Boundaries: Paper, Implementation, and Measurements

To keep research claims separate from local measurements:

1. **Published paper findings (`arXiv:2607.28607`):** Kim et al. reported that a linear direction in the residual stream mediates self-mind attribution and related value expressions while leaving Theory of Mind largely intact. Those numbers belong to the original paper.
2. **Implementation status in this repository:**
   - Core MLX extraction, steering, and ablation code lives in `src/extract.py`, `src/steer.py`, and `src/ablate.py` with probe definitions in `data/consciousness_probes.json`.
   - `tests/test_super_repo.py` verifies `Apache-2.0` licensing, all six 40-character upstream SHAs in `halo_recipe/MANIFEST.json`, valid probe JSON, clean Python AST parsing of core modules, and zero secret-pattern hits (`5/5` passing).
   - Cross-module CUDA integration tests and Rust `cargo build` for `engines/lily/` are not yet run in CI.
3. **Halo Competition (`ft-gemma`) experimental measurements:**
   - **Base model:** `google/gemma-4-E4B-it` on `NVIDIA H100 80GB HBM3` (Modal).
   - **Training dataset:** `deadbydawn101/Halo-Comp-Gemma4-E4B-GeminiCLI-Dataset` (`91,617` unique rows: `89,534` train, `2,083` eval; private during development, scheduled for public release before the Dec 13, 2026 11:59 PM PT cutoff).
   - **Phase A (3-seed smoke baseline, seeds `42, 43, 44`):** `7/8` (`87.5%`) on every seed.
   - **Phase B (SFT + LoRA, `600` steps, `r=16`, `alpha=32`, `lr=2e-5`, `bf16`, `22.72 min` on 1x H100):** `train_loss = 2.4446`, `eval_loss = 2.379`, `eval_mean_token_accuracy = 60.46%`. Same-gate 3-seed smoke check held at `7/8` (`87.5%`) with zero regression.
   - **Phase C (16-task held-out verifiable suite and held-out perplexity across 3 seeds):** In progress; numbers will be added only after the run completes.

---

## Quick Verification

Run the deterministic repository checks locally:

```bash
python3 -m pytest -q tests/test_super_repo.py
```

---

## License

Licensed under the Apache License, Version 2.0. See `LICENSE` for the full text. Third-party research papers and upstream dependencies retain their original attributions and terms.

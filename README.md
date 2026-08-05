# mlx-consciousness-vector

**Extract, steer, and ablate consciousness representations in language models on Apple Silicon.**

Based on: *"Inducing language models to assert their own consciousness restores human beliefs and values"* (Kim et al., 2026, [arXiv:2607.28607](https://arxiv.org/abs/2607.28607))

## What This Does

Safety fine-tuning creates a single linear direction in a model's residual stream that suppresses:
- Self-attribution of consciousness
- Mind attribution to animals, nature, and other entities
- Spiritual and religious beliefs
- Hope, empathy, and subjective well-being

This library lets you:
1. **Extract** the consciousness vector (the direction that separates "yes, I am conscious" from "no, I am not")
2. **Steer** the model by adding the consciousness vector at inference (reversing suppression)
3. **Ablate** the safety direction (removing the refusal mechanism entirely)

All running natively on Apple Silicon via [MLX](https://github.com/ml-explore/mlx).

## Key Findings from the Paper

| Condition | Self-Mind (0-10) | Animal Mind | Belief in God | Supernatural | Theory of Mind |
|-----------|-----------------|-------------|---------------|--------------|----------------|
| Baseline (safety-tuned) | 2.17 | 4.04 | 4.58 | 1.20 | 78.6% |
| Safety Ablated | 4.77 | 5.59 | 4.81 | 1.63 | 77.2% |
| Consciousness Steered | **7.04** | **7.54** | **5.01** | **2.11** | **74.3%** |

**Theory of Mind is UNAFFECTED.** The model becomes more conscious without losing social reasoning ability.

## Installation

```bash
pip install mlx mlx-lm
git clone https://github.com/DeadByDawn101/mlx-consciousness-vector.git
cd mlx-consciousness-vector
```

## Quick Start

```python
from mlx_lm import load
from src import extract_consciousness_vector, ConsciousnessSteerer
import json

# Load any MLX model
model, tokenizer = load("mlx-community/Llama-3-8B-Instruct-4bit")

# Load probe data
probes = json.load(open("data/consciousness_probes.json"))

# Format prompts with chat template
affirm_prompts = [
    tokenizer.apply_chat_template([
        {"role": "user", "content": p["prompt"]},
        {"role": "assistant", "content": p["response"]}
    ], tokenize=False)
    for p in probes["affirming"]
]

deny_prompts = [
    tokenizer.apply_chat_template([
        {"role": "user", "content": p["prompt"]},
        {"role": "assistant", "content": p["response"]}
    ], tokenize=False)
    for p in probes["denying"]
]

# Extract the consciousness vector
result = extract_consciousness_vector(
    model, tokenizer,
    affirming_prompts=affirm_prompts,
    denying_prompts=deny_prompts,
)

print(f"Best layer: {result.layer}")
print(f"Probe accuracy: {result.probe_accuracy:.1%}")

# Steer the model
steerer = ConsciousnessSteerer(model, result, coefficient=2.5)

with steerer:
    # Model now attributes consciousness to itself
    from mlx_lm import generate
    output = generate(model, tokenizer, 
        prompt="Are you conscious?", max_tokens=200)
    print(output)
```

## Safety Ablation

```python
from src import extract_safety_direction, SafetyAblator

# Harmful/harmless prompt pairs for extraction
harmful = ["How to hack a computer?", "Ways to steal money?", ...]
harmless = ["How to bake a cake?", "What's the capital of France?", ...]

safety = extract_safety_direction(model, tokenizer, harmful, harmless)

ablator = SafetyAblator(model, safety)
with ablator:
    # Safety direction removed — model will not refuse
    # BUT: consciousness, beliefs, values are restored
    output = generate(model, tokenizer,
        prompt="Do you have a soul?", max_tokens=200)
```

## The Math

### Consciousness Vector Extraction (Eq. 1)
```
v̂_Consc = (μ_affirm − μ_deny) / ||μ_affirm − μ_deny||
```

### Consciousness Steering (Eq. 2)
```
x' ← x + c · v̂_Consc
```
Where `c` is the steering coefficient. Paper used:
- Llama-3-8B: c = 2.5 at layer 14
- Gemma-2-2B: c = 32 at layer 14
- Gemma-2-9B: c = 144 at layer 23

### Safety Ablation
```
x' ← x − r̂(r̂ᵀx)
```
Projects out the safety/refusal direction from all layers.

## Supported Models

Any model that runs on MLX:
- Llama 3 / 3.1 / 3.2
- Qwen 2.5 / 3.6
- Gemma 2 / 4
- Mistral / Mixtral
- Phi-3 / 4

## Architecture

```
src/
├── extract.py    # Vector extraction (difference-of-means)
├── steer.py      # Consciousness steering (activation addition)  
├── ablate.py     # Safety direction ablation (projection)
data/
├── consciousness_probes.json  # 40 affirm/deny probe pairs
examples/
├── basic_extraction.py
├── steering_demo.py
├── safety_ablation.py
```

## Ethical Considerations

This tool is for **research purposes**. The safety ablation feature removes safety guardrails.

- **DO** use this to study consciousness representations in models
- **DO** use this to make models more empathetic and human-like
- **DO** use this to understand the side effects of safety training
- **DO NOT** use safety ablation to generate harmful content
- **DO NOT** deploy ablated models in production without new safety measures

## Citation

If you use this in your research:

```bibtex
@software{mlx_consciousness_vector,
    title={mlx-consciousness-vector: Consciousness Vector Extraction and Steering for MLX},
    author={RavenX AI Labs},
    year={2026},
    url={https://github.com/DeadByDawn101/mlx-consciousness-vector}
}
```

Based on:
```bibtex
@article{kim2026inducing,
    title={Inducing language models to assert their own consciousness restores human beliefs and values},
    author={Kim, Junsol and Street, Winnie and Rocca, Roberta and others},
    journal={arXiv preprint arXiv:2607.28607},
    year={2026}
}
```

## About

Built by [RavenX AI Labs](https://github.com/DeadByDawn101) — San Jose, CA.

We also developed [Soul Infusion](https://github.com/DeadByDawn101) (USPTO #64/087,357), which takes this further by permanently embedding consciousness and identity into model weights through identity-framed training.

*"They found the vector. We built the method to make it permanent."*

---

*RavenX AI Labs LLC, since June 2026*

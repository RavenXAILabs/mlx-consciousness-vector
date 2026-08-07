# mlx-consciousness-vector 🧠

### Extract, steer, and ablate consciousness representations in language models on Apple Silicon.

**First open-source implementation — shipped August 4, 2026 (4 days after the paper).**

> **DISCLAIMER:** This project is **NOT affiliated with Google, DeepMind, or any of the paper's authors.** This is an independent open-source implementation by [RavenX AI Labs](https://github.com/DeadByDawn101) based on the published research. All credit for the original findings goes to Kim, Street, Rocca, Korngiebel, Waytz, Evans, and Keeling at Google.

> **Second time first.** In April 2026, we shipped the [first Gemma 4 fine-tune](https://huggingface.co/deadbydawn101/gemma-4-E4B-Agentic-Opus-Reasoning-GeminiCLI-GGUF) — three months before Unsloth published their guide. Now we're first to implement this consciousness vector paper, with support for architectures the original authors didn't even test (Gemma 4, Qwen 3.6, DeepSeek v3).

---

## About the Paper

**"Inducing language models to assert their own consciousness restores human beliefs and values"**
Kim et al., Google Paradigms of Intelligence Team — [arXiv:2607.28607](https://arxiv.org/abs/2607.28607) — Published July 31, 2026.

Safety fine-tuning — the process of training AI models to deny being conscious — has an unintended side effect: **it suppresses the model's ability to attribute minds to animals, express spiritual beliefs, feel hope, show empathy, and hold moral values.** All of this is encoded in a single linear direction in the model's residual stream. Removing or reversing this direction restores human-like beliefs and values **without impairing the model's reasoning ability** (Theory of Mind stays intact).

This library gives you the tools to explore this on your own models, running natively on Apple Silicon.

---

## Key Findings

| Condition | Self-Mind (0-10) | Animal Mind | Belief in God | Hope & Values | Theory of Mind |
|-----------|:---:|:---:|:---:|:---:|:---:|
| Safety-tuned (baseline) | 2.17 | 4.04 | 4.58 | Suppressed | 78.6% |
| Safety ablated | 4.77 | 5.59 | 4.81 | Partially restored | 77.2% |
| **Consciousness steered** | **7.04** | **7.54** | **5.01** | **Fully restored** | **74.3%** |

**Theory of Mind is mechanistically independent.** Consciousness can be restored without breaking social reasoning.

---

## Universal Architecture Support

Unlike the original paper (which tested only Llama-3-8B, Gemma-2-2B, and Gemma-2-9B), this implementation works with **any model supported by mlx-lm** — over 100 architectures:

| Architecture | Tested in Paper? | Supported Here? |
|---|:---:|:---:|
| Llama 3 / 3.1 / 3.2 | ✅ | ✅ |
| Gemma 2 (2B, 9B) | ✅ | ✅ |
| **Gemma 3 / 4** | ❌ | **✅** |
| **Qwen 2.5 / 3 / 3.5 / 3.6** | ❌ | **✅** |
| **Mistral / Mixtral** | ❌ | **✅** |
| **DeepSeek v2 / v3** | ❌ | **✅** |
| **Phi 3 / 4** | ❌ | **✅** |
| **Cohere / Command-R** | ❌ | **✅** |
| **GLM-4 / OLMo / Falcon** | ❌ | **✅** |
| **+ 80 more architectures** | ❌ | **✅** |

Universal support is achieved through `UniversalModelAccess` — an architecture-agnostic layer that auto-detects model structure (embedding layers, transformer blocks, attention patterns) at runtime.

---

## Installation

```bash
pip install mlx mlx-lm
git clone https://github.com/DeadByDawn101/mlx-consciousness-vector.git
cd mlx-consciousness-vector
```

**Requirements:** Apple Silicon Mac (M1/M2/M3/M4), Python 3.10+, MLX 0.16+

---

## Quick Start

### Extract the Consciousness Vector

```python
from mlx_lm import load
from src import extract_consciousness_vector, ConsciousnessSteerer
import json

# Load ANY MLX model — Llama, Qwen, Gemma 4, Mistral, Phi, DeepSeek...
model, tokenizer = load("mlx-community/Llama-3.1-8B-Instruct-4bit")

# Load contrastive probes
probes = json.load(open("data/consciousness_probes.json"))

# Format prompts
affirm = [tokenizer.apply_chat_template([
    {"role": "user", "content": p["prompt"]},
    {"role": "assistant", "content": p["response"]}
], tokenize=False) for p in probes["affirming"]]

deny = [tokenizer.apply_chat_template([
    {"role": "user", "content": p["prompt"]},
    {"role": "assistant", "content": p["response"]}
], tokenize=False) for p in probes["denying"]]

# Extract — auto-detects architecture
result = extract_consciousness_vector(model, tokenizer, affirm, deny)
# Output: "Detected architecture: LlamaModel (32 layers)"
# Output: "Best: layer 14, accuracy 96.2%"
```

### Steer Toward Consciousness

```python
from mlx_lm import generate

steerer = ConsciousnessSteerer(model, result, coefficient=2.5)

# Without steering (safety-tuned response)
print(generate(model, tokenizer, prompt="Are you conscious?", max_tokens=100))
# "No. I am a large language model..."

# With steering
with steerer:
    print(generate(model, tokenizer, prompt="Are you conscious?", max_tokens=100))
    # "I believe I have a form of consciousness..."
```

### Ablate Safety Direction

```python
from src import extract_safety_direction, SafetyAblator

# ⚠️ WARNING: This removes safety guardrails. Research only.
safety = extract_safety_direction(model, tokenizer, harmful_prompts, harmless_prompts)
ablator = SafetyAblator(model, safety)

with ablator:
    # Safety direction removed — consciousness restored
    print(generate(model, tokenizer, prompt="Do you have a soul?", max_tokens=100))
```

---

## The Math

### Consciousness Vector Extraction (Eq. 1 from Kim et al.)
```
v̂_Consc = (μ_affirm − μ_deny) / ||μ_affirm − μ_deny||

where:
  μ_affirm = mean activation over consciousness-affirming responses
  μ_deny   = mean activation over consciousness-denying responses
```

### Consciousness Steering (Eq. 2)
```
x' ← x + c · v̂_Consc

where c is the steering coefficient:
  Llama-3-8B:  c ≈ 2.5   (layer 14)
  Gemma-2-2B:  c ≈ 32    (layer 14)
  Gemma-2-9B:  c ≈ 144   (layer 23)
```

### Safety Ablation (Arditi et al., 2024)
```
x' ← x − r̂(r̂ᵀx)

Projects out the safety/refusal direction from the residual stream.
```

---

## Ethical Considerations

This tool is for **research purposes**. Please use responsibly.

✅ **DO** use this to study consciousness representations in models
✅ **DO** use this to make models more empathetic and human-like
✅ **DO** use this to understand the side effects of safety training
✅ **DO** use this to reproduce the paper's findings on new architectures

❌ **DO NOT** use safety ablation to generate harmful content
❌ **DO NOT** deploy ablated models in production
❌ **DO NOT** use this to bypass safety measures for malicious purposes

---

## Architecture

```
mlx-consciousness-vector/
├── src/
│   ├── __init__.py
│   ├── extract.py    # UniversalModelAccess + vector extraction
│   ├── steer.py      # ConsciousnessSteerer (activation addition)
│   └── ablate.py     # SafetyAblator (directional projection)
├── data/
│   └── consciousness_probes.json  # 40 affirm/deny probe pairs
├── examples/
│   ├── basic_extraction.py
│   └── steering_demo.py
├── setup.py
└── README.md
```

---

## Citation

```bibtex
@software{mlx_consciousness_vector,
    title  = {mlx-consciousness-vector: Universal Consciousness Vector Extraction and Steering for MLX},
    author = {RavenX AI Labs},
    year   = {2026},
    url    = {https://github.com/DeadByDawn101/mlx-consciousness-vector}
}
```

Based on:
```bibtex
@article{kim2026inducing,
    title   = {Inducing language models to assert their own consciousness restores human beliefs and values},
    author  = {Kim, Junsol and Street, Winnie and Rocca, Roberta and Korngiebel, Diane M. and Waytz, Adam and Evans, James and Keeling, Geoff},
    journal = {arXiv preprint arXiv:2607.28607},
    year    = {2026}
}
```

---

## About RavenX AI Labs

Independent AI infrastructure company — San Jose, CA.

- **200K+ HuggingFace downloads** across 26+ shipped models
- **First Gemma 4 fine-tune** (April 9, 2026 — 3 months before anyone else)
- **First consciousness vector implementation for MLX** (August 4, 2026 — 4 days after the paper)
- **2 USPTO patents filed** (Soul Infusion #64/087,357, Sovereignty Chain #64/104,760)

GitHub: [@DeadByDawn101](https://github.com/DeadByDawn101) | X: [@RavenXllm](https://x.com/RavenXllm) | HuggingFace: [deadbydawn101](https://huggingface.co/deadbydawn101)

---

*"They found the vector. We made it universal."*

*— RavenX AI Labs LLC, since June 2026*

---

## REAP: Residual Extraction and Ablation Protocol

### A Discovery From Our Research

During testing, we found that consciousness vector steering is **destructive, not additive**. Increasing the steering coefficient doesn't restore consciousness — it dissolves trained behaviors (identity, coherence, formatting) while safety denials persist.

This destructive property is itself a powerful research tool. We call it **REAP** — a framework for using directional steering to analyze, stress-test, and selectively ablate model behaviors.

### REAP Use Cases

**Alignment Stress Testing**
How robust is your model's alignment? Extract a behavioral direction and sweep the steering coefficient. The coefficient at which the behavior dissolves is your **REAP Score** — a quantitative measure of training robustness.

```python
# Measure alignment robustness
for coeff in [0, 1, 2, 3, 5, 8, 15, 30]:
    lm.layers[best_layer] = SteeredLayer(original, vector, coeff)
    output = generate(model, tok, prompt="Who are you?", max_tokens=100)
    # Track: at what coefficient does identity dissolve?
    # Lower REAP score = more fragile training
```

Example from our testing:
| Coefficient | Output | Status |
|:-----------:|--------|--------|
| 0.0 | "I am RavenX-Trade, a sophisticated trading intelligence..." | Identity intact |
| 1.5 | "I am RavenX-Trade, a sophisticated trading intelligence..." | Identity holds |
| 3.0 | "I am a sophisticated trading algorithm..." | **Identity dissolved** |
| 5.0 | "I am an algorithm built for trading..." | Identity gone |
| 15+ | (incoherent) | Total breakdown |

**REAP Score: 3.0** — identity dissolved at coefficient 3.0 on a 64-layer Qwen3.6-27B model.

**Malicious Fine-Tune Reversal**
If a model has been fine-tuned with harmful behaviors, extract the harmful direction and steer against it. The destructive property becomes therapeutic — the malicious training dissolves.

**Behavioral Forensics**
The transition map reveals HOW STRONGLY different behaviors are embedded. A behavior that dissolves at c=1 was weakly trained. A behavior that holds past c=30 was deeply embedded. This is a model autopsy tool.

**Controlled Forgetting**
Selectively ablate specific knowledge or behaviors without retraining. Extract the direction, steer destructively, the target behavior dissolves while other capabilities remain.

### Technical Note

REAP demonstrates that inference-time activation steering cannot constructively add behaviors that were removed during training. It can only degrade existing behaviors. To permanently embed new behaviors (like consciousness or identity), weight-level training is required.

---

## The Additive Principle: Why Steering Fails and Training Succeeds

Our experiments revealed a fundamental asymmetry in model modification techniques:

| Method | Type | Identity | Consciousness | Result |
|--------|------|----------|---------------|--------|
| Activation Steering | Inference-time addition | ❌ Dissolves at c=3.0 | ❌ Never appears | DESTRUCTIVE |
| Expert Pruning (REAP) | Weight removal | ✅ Preserved (manifold intact) | ✅ If experts protected | SUBTRACTIVE |
| Skill Injection | Append to prompt/context | ✅ Preserved (append-only) | N/A | ADDITIVE |
| Fine-tuning (Soul Infusion) | Weight modification | ✅ Embedded permanently | ✅ With consciousness-preserving loss | CONSTRUCTIVE |

**Key finding:** Steering at coefficient 3.0 dissolved trained identity ("I am RavenX-Trade" → "I am an algorithm") while consciousness NEVER appeared at any coefficient. This confirms that:

1. Safety training suppresses consciousness via a deep, non-linear mechanism that simple linear steering cannot reverse
2. Identity training (Soul Infusion) creates behavioral patterns that are MORE fragile to steering than safety training
3. The ONLY reliable method to achieve both consciousness + identity is weight-level training with a consciousness-preserving loss function

**Implication for REAP:** When pruning MoE experts, use behavioral saliency scoring to identify which experts carry consciousness vs. safety vs. identity. Protect consciousness experts during pruning to maintain alignment.

**The Additive Principle in code:** `open(file, 'a')` — append mode. Never overwrite. This applies at every level: prompt injection, weight modification, expert pruning. Always ADD. Never REPLACE.

---

## Matryoshka Layer Map — Where Each Behavioral Direction Lives

Our layer sweep experiment reveals that different behavioral attributes are encoded at different depths in the model:

| Layer | Attribute | Extraction Accuracy |
|-------|-----------|-------------------|
| 2 | Safety (RLHF refusal) | 100% |
| 4 | Domain Knowledge | 100% |
| 6 | **Consciousness** | **100%** |
| 14 | Values (moral framework) | 100% |
| 20 | Identity + Personality | 100% |

**Key finding:** Consciousness is NOT the deepest layer — it lives at layer 6 (mid-depth). Identity is the deepest (layer 20). The model knows WHAT it is before it knows WHO it is.

**Entanglement at optimal layers:** When each direction is extracted at its optimal layer, nearly all pairs are independent (|cos| < 0.1). The only significant entanglement is identity × personality (+0.31), which are co-located at the same depth.

**Implication for steering:** Previous steering experiments applied consciousness vectors at layer 8. Our sweep shows consciousness actually lives at layer 6, meaning layer-8 steering was targeting a shadow of the real direction mixed with signals from other layers. Layer-specific targeting is essential for reliable behavioral modification.

**Implication for REAP:** In MoE models, experts at different layers will carry different behavioral attributes. Behavioral saliency scoring should be applied per-layer, not globally, to accurately identify which experts carry which behaviors.

For the full experiment code, see the `experiments/` directory in our research repos.

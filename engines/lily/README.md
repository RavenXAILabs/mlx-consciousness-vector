# Lily Engine (Model-Agnostic Fork)

## Custom Metal Inference for Any LLM on Apple Silicon

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-macOS_26+-brightgreen.svg)]()
[![Rust](https://img.shields.io/badge/Rust-1.92+-orange.svg)]()

---

## What Is This?

Perplexity AI open-sourced [Lily](https://github.com/perplexityai/pplx-garden/tree/main/lily) — a Rust + Metal inference engine that outperforms MLX-LM by **1.23x prefill** and **1.35x decode** on Apple Silicon. But it only works with one model (Qwen3.6-35B-A3B).

This fork makes it work with **any model**.

> *Based on [Perplexity's research](https://www.perplexity.ai/hub/blog/optimizing-on-device-inference-for-apple-silicon) published September 1, 2026.*

## Why Does This Exist?

MLX-LM is general-purpose — it supports many models but uses reusable kernels that can't specialize per-architecture. Lily showed that model-specific Metal kernels unlock massive gains. But locking those gains to one checkpoint means the community can't use them.

This fork extracts Lily's optimization patterns into reusable building blocks that any model architecture can plug into.

## Performance (Upstream Lily Benchmarks)

Benchmarked on Qwen3.6-35B-A3B Q4, batch 1, M5 Max 40-core GPU, 128GB unified memory:

| Metric | MLX-LM 0.32.2 | Lily | Speedup |
|--------|---------------|------|---------|
| Prefill (4K prompt) | 4,737 t/s | 5,749 t/s | 1.21x |
| Decode (4K context) | 140 t/s | 186 t/s | 1.33x |
| Prefill (avg 256-128K) | 3,388 t/s | 4,156 t/s | 1.23x |
| Decode (avg 256-128K) | 126 t/s | 170 t/s | 1.35x |

*Source: [Perplexity Engineering, Sep 2026](https://www.perplexity.ai/hub/blog/optimizing-on-device-inference-for-apple-silicon)*

## How Lily Gets Its Speed

### Prefill Optimizations

1. **Fused Dequant-in-GEMM** — 4-bit weights are dequantized one tile at a time inside the matrix multiply kernel. The full BF16 weight array is never materialized in memory. *+77.4% prefill throughput in ablation.*

2. **GPU-Resident Expert Routing** — For MoE models, the histogram, prefix scan, scatter, and block map all execute in a single Metal command buffer. No CPU-GPU synchronization inside each layer. *+89% prefill throughput in ablation.*

3. **Adaptive Tile Sizing** — 32-row tiles with 4 simdgroups for dense expert loads, falling back to 16-row tiles for sparse. *+13.2% at 2K tokens.*

4. **Register-Resident Recurrent Scan** — Gated DeltaNet state lives in thread registers throughout the scan. FP32 accumulation for numerical stability. simdgroup operations replace threadgroup barriers. *+5.6%.*

5. **Prompt Chunking** — Bounded working memory (4096 tokens per chunk) enables 128K+ context without OOM. Recurrent state and KV cache carry context across chunks.

### Decode Optimizations

1. **GPU-Resident Token Handoff** — Selected token written directly to GPU input slot for next step. Alternating command buffers eliminate CPU roundtrip per token.

2. **Concurrent Metal Passes** — 795 kernels per decode step, 555 sequential stages. Independent work overlaps via concurrent Metal passes with explicit barriers only where needed.

3. **Fused Decode Chains** — Four fusion points eliminate intermediate memory writes: expert gate+projection, expert output+routing, QK preparation, recurrent update+normalization.

4. **GQA Packing** — 4 query heads packed per threadgroup, sharing KV row loads. 8 independent KV requests reduced to 2 shared loads. *+23.8% at 32K context.*

5. **Adaptive Attention Layout** — General attention path below 32K tokens, fixed-block path at 32K+. *+7.7% at 32K, +27.4% at 64K, +40.2% at 128K.*

6. **Coalesced KV Cache Reads** — Adjacent threads request adjacent bytes for hardware-combined memory transactions. *+2.1% decode.*

### What Perplexity Found Didn't Work

- **Speculative decoding** made batch-1 decode 18% slower (verification shape inefficient for this hardware)
- Larger prefill tiles, broader fusion, accelerated router — no end-to-end improvement
- MoE GEMMs already at 97.9% of max sustained bandwidth (nearly zero headroom)

## Architecture

```
┌─────────────────────────────────────────────┐
│  Lily Engine                                │
│                                             │
│  ┌─────────────┐  ┌──────────────────────┐  │
│  │ Rust Runtime │  │ OpenAI API Server    │  │
│  │  - Loader    │  │  - /v1/chat          │  │
│  │  - Session   │  │  - /v1/completions   │  │
│  │  - Gen loop  │  │  - /health           │  │
│  └──────┬──────┘  └──────────────────────┘  │
│         │                                    │
│  ┌──────▼──────────────────────────────┐     │
│  │ Model Registry (model-agnostic)     │     │
│  │  - Qwen 3.6 (upstream, working)     │     │
│  │  - Gemma 4 (planned)                │     │
│  │  - Llama 4 (planned)                │     │
│  │  - Any transformer w/ config.json   │     │
│  └──────┬──────────────────────────────┘     │
│         │                                    │
│  ┌──────▼──────────────────────────────┐     │
│  │ Metal Kernels (8 shader files)      │     │
│  │  attention · moe · gemm · quant     │     │
│  │  gdn · skinny · elementwise · norm  │     │
│  └─────────────────────────────────────┘     │
└─────────────────────────────────────────────┘
```

## Source Structure

### Metal Shaders (2,974 lines)

| File | Lines | Purpose |
|------|-------|---------|
| `attention.metal` | 978 | RoPE, Q/gate split, KV scatter, SDPA (prefill + decode) |
| `moe.metal` | 731 | Expert routing, histogram, prefix scan, grouped GEMM |
| `quant.metal` | 367 | 4-bit affine dequantization |
| `gdn.metal` | 363 | Gated DeltaNet recurrent scan (register-resident) |
| `skinny.metal` | 236 | Skinny GEMV for batch-1 decode |
| `elementwise.metal` | 164 | Sigmoid, SiLU, argmax, gather, row splitting |
| `norm.metal` | 91 | RMSNorm (zero-centered and plain) |
| `gemm.metal` | 44 | Metal 4 Neural Accelerator GEMM (M5+) |

### Rust Runtime (3,925 lines)

| File | Lines | Purpose |
|------|-------|---------|
| `model.rs` | 1,405 | Forward pass (prefill + decode graph) |
| `weights.rs` | 586 | Checkpoint loading, weight stacking, quantization layout |
| `metal.rs` | 421 | Metal device management, command buffers, compute passes |
| `serve.rs` | 371 | HTTP server, OpenAI chat completions API |
| `tokenizer.rs` | 252 | HuggingFace tokenizer integration |
| `tensor.rs` | 223 | Tensor type, shape, stride management |
| `safetensors.rs` | 205 | Safetensors file parser |
| `config.rs` | 197 | Model configuration parsing |
| `generate.rs` | 133 | Token generation loop, greedy decoding |
| `chat.rs` | 54 | Chat template application |

## Requirements

- Apple Silicon Mac (M1 or later; M5+ for Neural Accelerator GEMM)
- macOS 26 or later (macOS 15+ for basic Metal; macOS 26 for Metal 4 tensor ops)
- Rust 1.92+ (pinned by `rust-toolchain.toml`)
- A model checkpoint in MLX affine 4-bit format (group size 64)

## Quick Start

```bash
# Build
cargo build --release --locked

# Run (currently Qwen3.6-35B-A3B only; model-agnostic support in progress)
./target/release/lily \
  --model /path/to/Qwen3.6-35B-A3B-4bit \
  --bind 127.0.0.1:8000 \
  --max-seq 4096

# Query
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.6-35B-A3B",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 64
  }'

# Benchmark
./target/release/lily-bench \
  --model /path/to/Qwen3.6-35B-A3B-4bit \
  --prefill-lengths 256,1024,4096,16384 \
  --decode-contexts 256,1024,4096,16384
```

## Roadmap: Model-Agnostic

### Phase 1: Architecture Abstraction
- [ ] Extract Qwen-specific logic from `model.rs` into a model trait
- [ ] Create model registry: parse `config.json` → select architecture module
- [ ] Implement `Gemma4Model` (dense transformer, GQA, SwiGLU)
- [ ] Implement `LlamaModel` (GQA, SwiGLU, RoPE)
- [ ] Implement `PhiModel` (partial rotation, parallel attention+FFN)

### Phase 2: Broader Quantization Support
- [ ] Q4_K mixed quantization (different bits per layer)
- [ ] Q8_0 for sensitive layers
- [ ] BF16 passthrough for small models
- [ ] GGUF checkpoint loading (alongside MLX safetensors)

### Phase 3: Extended Hardware Support
- [ ] M1/M2 fallback paths (no Metal 4 tensor ops)
- [ ] M3/M4 simdgroup_matrix optimization
- [ ] Auto-detect chip capabilities at runtime

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines. Key areas where help is needed:

1. **Model implementations** — Adding new architectures to the model registry
2. **Metal kernel optimization** — Profiling and tuning for different chip generations
3. **Benchmarking** — Running comparisons across different models and hardware configs
4. **Documentation** — Explaining Metal kernel internals for contributors

## Citations & Acknowledgments

This project builds on the work of:

**Perplexity AI** — Original Lily engine and research
- Repository: [pplx-garden/lily](https://github.com/perplexityai/pplx-garden/tree/main/lily)
- Blog post: [Optimizing On-Device Inference for Apple Silicon](https://www.perplexity.ai/hub/blog/optimizing-on-device-inference-for-apple-silicon) (September 1, 2026)
- License: Apache 2.0

**Apple** — Metal framework, Metal Performance Primitives, Neural Accelerator documentation
- [Metal 4 Tensor Operations](https://developer.apple.com/documentation/metal/running-inline-ml-operations-in-a-shader-with-metal-4)
- [Apple Silicon GPU Architecture](https://developer.apple.com/metal/)

**Qwen Team (Alibaba)** — Qwen3.6 model architecture
- [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)

**MLX Team (Apple)** — MLX framework and MLX-LM reference implementation
- [MLX](https://github.com/ml-explore/mlx)
- [MLX-LM](https://github.com/ml-explore/mlx-lm)

**Gated DeltaNet** — Recurrent architecture used in Qwen3.6
- Yang et al., [Gated Delta Networks](https://arxiv.org/abs/2412.06464), 2024

**Grouped-Query Attention** — GQA mechanism
- Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245), 2023

## License

Apache 2.0 — See [LICENSE](LICENSE) for details.

Original Lily source copyright Perplexity AI, Inc.
Model-agnostic extensions by [RavenX AI Labs LLC](https://github.com/DeadByDawn101).

---

*Built by [RavenX AI Labs LLC](https://github.com/DeadByDawn101) — San Jose, California*

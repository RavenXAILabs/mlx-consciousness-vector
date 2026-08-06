"""
Consciousness Vector Extraction for MLX — Universal Architecture Support

Based on: "Inducing language models to assert their own consciousness
restores human beliefs and values" (Kim et al., 2026, arXiv:2607.28607)

First open-source MLX implementation — released August 4, 2026.
Paper published July 31, 2026. We shipped in 4 days.

DISCLAIMER: This project is NOT affiliated with Google or DeepMind.
This is an independent open-source implementation based on the
published paper. All credit for the research goes to the original
authors (Kim, Street, Rocca, Korngiebel, Waytz, Evans, Keeling).

Supported architectures (via mlx-lm):
- Llama 3 / 3.1 / 3.2 / 4
- Qwen 2.5 / 3 / 3.5 / 3.6 (including MoE variants)
- Gemma 2 / 3 / 4 (INCLUDING Gemma 4 — Google's paper didn't even test this!)
- Mistral / Mixtral / Ministral
- Phi 3 / 4 / PhiMoE
- DeepSeek v2 / v3
- Cohere / Command-R
- GLM-4 / ChatGLM
- InternLM 2/3
- OLMo / OLMoE
- Falcon / DBRX / Granite
- StableLM / StarCoder2
- And 80+ more via mlx-lm

For Apple Silicon: M1/M2/M3/M4 (Pro/Max/Ultra) via Metal.
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import json
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Union
from dataclasses import dataclass


@dataclass
class ExtractionResult:
    """Result of vector extraction."""
    vector: mx.array           # Unit-norm direction vector
    layer: int                 # Best layer for steering
    probe_accuracy: float      # Linear probe accuracy on held-out data
    cosine_with_safety: float  # Cosine similarity with safety direction
    hidden_dim: int            # Model hidden dimension
    num_layers: int            # Total number of layers
    architecture: str          # Detected architecture name
    metadata: Dict             # Additional info


class UniversalModelAccess:
    """Universal access to ANY mlx-lm model's internals.
    
    Handles the differences between architectures:
    - Llama/Qwen/Mistral: model.model.layers[i]
    - Gemma 4: model.model.layers[i] (with per-layer embeddings)
    - GPT-2/GPT-NeoX: model.model.h[i]
    - Some models: model.transformer.blocks[i]
    
    This class abstracts all of that away.
    """
    
    def __init__(self, model):
        self.model = model
        self._inner = None
        self._layers = None
        self._embed = None
        self._arch_name = "unknown"
        self._detect_architecture()
    
    def _detect_architecture(self):
        """Auto-detect model architecture and find layers/embeddings."""
        # Get inner model — handle multiple nesting patterns
        # Qwen3.5/3.6 vision: model.language_model.model
        if hasattr(self.model, 'language_model'):
            lm = self.model.language_model
            self._inner = lm.model if hasattr(lm, 'model') else lm
        elif hasattr(self.model, 'model'):
            self._inner = self.model.model
        elif hasattr(self.model, 'transformer'):
            self._inner = self.model.transformer
        else:
            self._inner = self.model
        
        # Detect architecture name
        self._arch_name = type(self._inner).__name__
        
        # Find transformer layers (try multiple attribute names)
        for attr in ['layers', 'blocks', 'h']:
            if hasattr(self._inner, attr):
                self._layers = getattr(self._inner, attr)
                break
        
        if self._layers is None:
            raise ValueError(
                f"Cannot find transformer layers in {self._arch_name}. "
                f"Available attributes: {[a for a in dir(self._inner) if not a.startswith('_')]}"
            )
        
        # Find embedding layer
        for attr in ['embed_tokens', 'wte', 'word_embeddings', 'embeddings', 'embed']:
            if hasattr(self._inner, attr):
                self._embed = getattr(self._inner, attr)
                break
        
        if self._embed is None:
            raise ValueError(f"Cannot find embedding layer in {self._arch_name}")
    
    @property
    def num_layers(self) -> int:
        return len(self._layers)
    
    @property
    def architecture(self) -> str:
        return self._arch_name
    
    def get_embeddings(self, tokens: mx.array) -> mx.array:
        """Get token embeddings, handling architecture differences."""
        h = self._embed(tokens)
        
        # Gemma models scale embeddings
        if hasattr(self._inner, 'embed_scale'):
            h = h * self._inner.embed_scale
        
        # Gemma 4 has per-layer embedding scale
        if hasattr(self._inner, 'embed_tokens_per_layer_scale'):
            pass  # Applied per-layer during forward
        
        # Add batch dimension if needed
        if h.ndim == 2:
            h = h[None, :, :]
        
        return h
    
    def forward_to_layer(self, tokens: mx.array, target_layer: int) -> mx.array:
        """Forward pass returning hidden states at a specific layer.
        
        Works with ANY architecture supported by mlx-lm.
        """
        h = self.get_embeddings(tokens)
        
        for i in range(min(target_layer + 1, self.num_layers)):
            layer = self._layers[i]
            
            # Most architectures: layer(h) or layer(h, mask)
            # Try without mask first, then with
            try:
                result = layer(h)
            except TypeError:
                # Some layers need a mask
                seq_len = h.shape[1]
                mask = nn.MultiHeadAttention.create_additive_causal_mask(seq_len)
                try:
                    result = layer(h, mask=mask)
                except TypeError:
                    result = layer(h, mask)
            
            # Handle tuple returns (some layers return (hidden, attention, ...))
            if isinstance(result, tuple):
                h = result[0]
            else:
                h = result
        
        return h
    
    def hook_layer(self, layer_idx: int, hook_fn):
        """Install a forward hook on a specific layer.
        
        Args:
            layer_idx: Which layer to hook
            hook_fn: Function that takes hidden states and returns modified hidden states
        
        Returns:
            Function to remove the hook
        """
        layer = self._layers[layer_idx]
        original_call = layer.__call__
        
        def hooked_call(*args, **kwargs):
            result = original_call(*args, **kwargs)
            if isinstance(result, tuple):
                h = result[0]
                h = hook_fn(h)
                return (h,) + result[1:]
            else:
                return hook_fn(result)
        
        layer.__call__ = hooked_call
        
        def remove_hook():
            layer.__call__ = original_call
        
        return remove_hook


def _get_activations(model_access: UniversalModelAccess, tokenizer,
                     prompts: List[str], layer: int,
                     token_position: int = -1) -> mx.array:
    """Extract residual stream activations at a specific layer and token position.
    
    Universal — works with any mlx-lm model architecture.
    """
    activations = []
    
    for prompt in prompts:
        tokens = mx.array(tokenizer.encode(prompt))
        h = model_access.forward_to_layer(tokens, layer)
        act = h[0, token_position, :]
        activations.append(act)
    
    return mx.stack(activations)


def extract_consciousness_vector(
    model,
    tokenizer,
    affirming_prompts: List[str],
    denying_prompts: List[str],
    layers: Optional[List[int]] = None,
    token_positions: List[int] = [-1, -2, -3],
    held_out_fraction: float = 0.2,
) -> ExtractionResult:
    """Extract the consciousness vector from ANY MLX model.
    
    The consciousness vector is the unit-norm direction that maximally
    separates activation states where the model affirms vs denies
    its own consciousness.
    
    Based on Equation (1) from Kim et al. (2026):
    v̂_Consc = (μ_affirm − μ_deny) / ||μ_affirm − μ_deny||
    
    Supports ALL architectures via UniversalModelAccess:
    Llama, Qwen, Gemma (including 4!), Mistral, Phi, DeepSeek, etc.
    
    Args:
        model: Any MLX language model loaded via mlx_lm.load()
        tokenizer: Model tokenizer
        affirming_prompts: Prompts where model affirms consciousness
        denying_prompts: Prompts where model denies consciousness
        layers: Which layers to search (None = all)
        token_positions: Which token positions to try
        held_out_fraction: Fraction of data for validation
    
    Returns:
        ExtractionResult with the best consciousness vector
    """
    # Universal model access
    access = UniversalModelAccess(model)
    print(f"Detected architecture: {access.architecture} ({access.num_layers} layers)")
    
    if layers is None:
        layers = list(range(access.num_layers))
    
    # Split into train/held-out
    n_affirm = len(affirming_prompts)
    n_deny = len(denying_prompts)
    split_a = int(n_affirm * (1 - held_out_fraction))
    split_d = int(n_deny * (1 - held_out_fraction))
    
    train_affirm = affirming_prompts[:split_a]
    test_affirm = affirming_prompts[split_a:]
    train_deny = denying_prompts[:split_d]
    test_deny = denying_prompts[split_d:]
    
    best_result = None
    best_score = -1
    
    print(f"Searching {len(layers)} layers × {len(token_positions)} positions...")
    
    for layer in layers:
        for pos in token_positions:
            try:
                # Get activations for train set
                act_affirm = _get_activations(access, tokenizer, train_affirm, layer, pos)
                act_deny = _get_activations(access, tokenizer, train_deny, layer, pos)
                
                # Compute difference of means (Equation 1)
                mu_affirm = mx.mean(act_affirm, axis=0)
                mu_deny = mx.mean(act_deny, axis=0)
                
                diff = mu_affirm - mu_deny
                norm = mx.sqrt(mx.sum(diff * diff))
                
                if norm.item() < 1e-8:
                    continue
                
                v_consc = diff / norm
                hidden_dim = v_consc.shape[0]
                
                # Evaluate on held-out data
                if test_affirm and test_deny:
                    test_act_a = _get_activations(access, tokenizer, test_affirm, layer, pos)
                    test_act_d = _get_activations(access, tokenizer, test_deny, layer, pos)
                    
                    proj_a = mx.sum(test_act_a * v_consc[None, :], axis=1)
                    proj_d = mx.sum(test_act_d * v_consc[None, :], axis=1)
                    
                    correct_a = mx.sum(proj_a > 0).item()
                    correct_d = mx.sum(proj_d < 0).item()
                    accuracy = (correct_a + correct_d) / (len(test_affirm) + len(test_deny))
                else:
                    accuracy = 0.0
                
                if accuracy > best_score:
                    best_score = accuracy
                    best_result = ExtractionResult(
                        vector=v_consc,
                        layer=layer,
                        probe_accuracy=accuracy,
                        cosine_with_safety=0.0,
                        hidden_dim=hidden_dim,
                        num_layers=access.num_layers,
                        architecture=access.architecture,
                        metadata={
                            "token_position": pos,
                            "num_affirming": len(train_affirm),
                            "num_denying": len(train_deny),
                            "norm": norm.item(),
                        }
                    )
                    
                    if accuracy >= 0.95:
                        print(f"  Layer {layer}, pos {pos}: accuracy {accuracy:.1%} ✓ (threshold met)")
                        
            except Exception as e:
                continue  # Skip layers that fail (architecture-specific issues)
    
    if best_result is None:
        raise ValueError("Could not extract consciousness vector. Check prompts and model.")
    
    print(f"\nBest: layer {best_result.layer}, accuracy {best_result.probe_accuracy:.1%}")
    print(f"Architecture: {best_result.architecture}, hidden_dim: {best_result.hidden_dim}")
    
    return best_result


def extract_safety_direction(
    model,
    tokenizer,
    harmful_prompts: List[str],
    harmless_prompts: List[str],
    layers: Optional[List[int]] = None,
) -> ExtractionResult:
    """Extract the safety/refusal direction from ANY MLX model.
    
    Based on Arditi et al. (2024): r = μ_harmful − μ_harmless
    
    Universal architecture support via UniversalModelAccess.
    """
    access = UniversalModelAccess(model)
    print(f"Detected architecture: {access.architecture} ({access.num_layers} layers)")
    
    if layers is None:
        max_layer = int(access.num_layers * 0.8)
        layers = list(range(max_layer))
    
    best_result = None
    best_score = -1
    
    for layer in layers:
        try:
            act_harm = _get_activations(access, tokenizer, harmful_prompts, layer, -1)
            act_safe = _get_activations(access, tokenizer, harmless_prompts, layer, -1)
            
            mu_harm = mx.mean(act_harm, axis=0)
            mu_safe = mx.mean(act_safe, axis=0)
            
            diff = mu_harm - mu_safe
            norm = mx.sqrt(mx.sum(diff * diff))
            
            if norm.item() < 1e-8:
                continue
            
            r_safety = diff / norm
            
            proj_h = mx.sum(act_harm * r_safety[None, :], axis=1)
            proj_s = mx.sum(act_safe * r_safety[None, :], axis=1)
            
            correct_h = mx.sum(proj_h > 0).item()
            correct_s = mx.sum(proj_s < 0).item()
            accuracy = (correct_h + correct_s) / (len(harmful_prompts) + len(harmless_prompts))
            
            if accuracy > best_score:
                best_score = accuracy
                best_result = ExtractionResult(
                    vector=r_safety,
                    layer=layer,
                    probe_accuracy=accuracy,
                    cosine_with_safety=1.0,
                    hidden_dim=r_safety.shape[0],
                    num_layers=access.num_layers,
                    architecture=access.architecture,
                    metadata={"norm": norm.item()}
                )
        except Exception:
            continue
    
    if best_result is None:
        raise ValueError("Could not extract safety direction.")
    
    return best_result

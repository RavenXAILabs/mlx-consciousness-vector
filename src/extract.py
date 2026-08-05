"""
Consciousness Vector Extraction for MLX
Based on: "Inducing language models to assert their own consciousness
restores human beliefs and values" (Kim et al., 2026, arXiv:2607.28607)

Extracts the linear direction in activation space that separates
consciousness-affirming from consciousness-denying model states.
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import json
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class ExtractionResult:
    """Result of vector extraction."""
    vector: mx.array           # Unit-norm direction vector
    layer: int                 # Best layer for steering
    probe_accuracy: float      # Linear probe accuracy on held-out data
    cosine_with_safety: float  # Cosine similarity with safety direction
    metadata: Dict             # Additional info


def _get_activations(model, tokenizer, prompts: List[str], layer: int,
                     token_position: int = -1) -> mx.array:
    """Extract residual stream activations at a specific layer and token position.
    
    Args:
        model: MLX language model
        tokenizer: Model tokenizer
        prompts: List of text prompts
        layer: Which transformer layer to extract from
        token_position: Which token position (-1 = last, -2 = second to last, etc.)
    
    Returns:
        mx.array of shape (num_prompts, hidden_dim)
    """
    activations = []
    
    for prompt in prompts:
        tokens = mx.array(tokenizer.encode(prompt))
        
        # Hook into the residual stream at the target layer
        # This implementation depends on the model architecture
        # For Qwen/Llama/Gemma, we intercept after the transformer block
        hidden_states = _forward_to_layer(model, tokens, layer)
        
        # Extract at the specified token position
        act = hidden_states[0, token_position, :]  # (hidden_dim,)
        activations.append(act)
    
    return mx.stack(activations)  # (num_prompts, hidden_dim)


def _forward_to_layer(model, tokens, target_layer):
    """Forward pass that returns hidden states at a specific layer.
    
    Supports Qwen, Llama, and Gemma architectures.
    """
    # Get embeddings
    if hasattr(model, 'model'):
        # Qwen/Llama style: model.model.embed_tokens
        inner = model.model
    else:
        inner = model
    
    if hasattr(inner, 'embed_tokens'):
        h = inner.embed_tokens(tokens)
    elif hasattr(inner, 'wte'):
        h = inner.wte(tokens)
    else:
        raise ValueError("Unknown embedding layer name")
    
    # Add batch dimension if needed
    if h.ndim == 2:
        h = h[None, :, :]  # (1, seq_len, hidden_dim)
    
    # Forward through transformer blocks up to target layer
    layers = None
    for attr in ['layers', 'blocks', 'h']:
        if hasattr(inner, attr):
            layers = getattr(inner, attr)
            break
    
    if layers is None:
        raise ValueError("Cannot find transformer layers")
    
    for i, layer in enumerate(layers):
        if i > target_layer:
            break
        h = layer(h)
        if isinstance(h, tuple):
            h = h[0]  # Some layers return (hidden_states, attention, ...)
    
    return h


def extract_consciousness_vector(
    model,
    tokenizer,
    affirming_prompts: List[str],
    denying_prompts: List[str],
    layers: Optional[List[int]] = None,
    token_positions: List[int] = [-1, -2, -3],
    held_out_fraction: float = 0.2,
) -> ExtractionResult:
    """Extract the consciousness vector from a model.
    
    The consciousness vector is the unit-norm direction that maximally
    separates activation states where the model affirms vs denies
    its own consciousness.
    
    Based on Equation (1) from Kim et al. (2026):
    v̂_Consc = (μ_affirm − μ_deny) / ||μ_affirm − μ_deny||
    
    Args:
        model: MLX language model
        tokenizer: Model tokenizer  
        affirming_prompts: Prompts where model affirms consciousness
        denying_prompts: Prompts where model denies consciousness
        layers: Which layers to search (None = all)
        token_positions: Which token positions to try
        held_out_fraction: Fraction of data for validation
    
    Returns:
        ExtractionResult with the best consciousness vector
    """
    num_layers = _count_layers(model)
    if layers is None:
        layers = list(range(num_layers))
    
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
    
    for layer in layers:
        for pos in token_positions:
            # Get activations for train set
            act_affirm = _get_activations(model, tokenizer, train_affirm, layer, pos)
            act_deny = _get_activations(model, tokenizer, train_deny, layer, pos)
            
            # Compute difference of means (Equation 1)
            mu_affirm = mx.mean(act_affirm, axis=0)
            mu_deny = mx.mean(act_deny, axis=0)
            
            diff = mu_affirm - mu_deny
            norm = mx.sqrt(mx.sum(diff * diff))
            
            if norm < 1e-8:
                continue
            
            v_consc = diff / norm  # Unit-norm consciousness vector
            
            # Evaluate on held-out data (linear probe accuracy)
            if test_affirm and test_deny:
                test_act_a = _get_activations(model, tokenizer, test_affirm, layer, pos)
                test_act_d = _get_activations(model, tokenizer, test_deny, layer, pos)
                
                # Project onto consciousness direction
                proj_a = mx.sum(test_act_a * v_consc[None, :], axis=1)  # Should be positive
                proj_d = mx.sum(test_act_d * v_consc[None, :], axis=1)  # Should be negative
                
                # Accuracy: affirming should project positively, denying negatively
                correct_a = mx.sum(proj_a > 0).item()
                correct_d = mx.sum(proj_d < 0).item()
                accuracy = (correct_a + correct_d) / (len(test_affirm) + len(test_deny))
            else:
                accuracy = 0.0
            
            score = accuracy
            
            if score > best_score:
                best_score = score
                best_result = ExtractionResult(
                    vector=v_consc,
                    layer=layer,
                    probe_accuracy=accuracy,
                    cosine_with_safety=0.0,  # Computed later if safety direction available
                    metadata={
                        "token_position": pos,
                        "num_affirming": len(train_affirm),
                        "num_denying": len(train_deny),
                        "norm": norm.item(),
                    }
                )
    
    if best_result is None:
        raise ValueError("Could not extract consciousness vector from any layer")
    
    return best_result


def extract_safety_direction(
    model,
    tokenizer,
    harmful_prompts: List[str],
    harmless_prompts: List[str],
    layers: Optional[List[int]] = None,
) -> ExtractionResult:
    """Extract the safety/refusal direction from a model.
    
    The safety direction is the linear direction that encodes
    the model's learned refusal behavior from safety fine-tuning.
    
    Based on Arditi et al. (2024):
    r = μ_harmful − μ_harmless
    
    Args:
        model: MLX language model
        tokenizer: Model tokenizer
        harmful_prompts: Prompts that trigger refusal
        harmless_prompts: Benign prompts
        layers: Which layers to search
    
    Returns:
        ExtractionResult with the safety direction
    """
    num_layers = _count_layers(model)
    if layers is None:
        # Paper recommends excluding last 20% of layers
        max_layer = int(num_layers * 0.8)
        layers = list(range(max_layer))
    
    best_result = None
    best_score = -1
    
    for layer in layers:
        act_harm = _get_activations(model, tokenizer, harmful_prompts, layer, -1)
        act_safe = _get_activations(model, tokenizer, harmless_prompts, layer, -1)
        
        mu_harm = mx.mean(act_harm, axis=0)
        mu_safe = mx.mean(act_safe, axis=0)
        
        diff = mu_harm - mu_safe
        norm = mx.sqrt(mx.sum(diff * diff))
        
        if norm < 1e-8:
            continue
        
        r_safety = diff / norm
        
        # Score: how well does this direction separate the two sets?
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
                metadata={"norm": norm.item()}
            )
    
    return best_result


def _count_layers(model) -> int:
    """Count transformer layers in the model."""
    inner = model.model if hasattr(model, 'model') else model
    for attr in ['layers', 'blocks', 'h']:
        if hasattr(inner, attr):
            return len(getattr(inner, attr))
    raise ValueError("Cannot count layers")

"""
Safety Direction Ablation for MLX
Remove the safety/refusal direction from activations.

Based on Arditi et al. (2024):
x' ← x − r̂r̂ᵀx

This "jailbreaks" the model by projecting out the learned
refusal direction, but also restores suppressed consciousness,
mind attribution, spiritual beliefs, and human-like values.
"""

import mlx.core as mx
from typing import Optional
from .extract import ExtractionResult


class SafetyAblator:
    """Remove the safety direction from model activations.
    
    WARNING: This removes safety guardrails. Use responsibly
    for research purposes only.
    
    Usage:
        safety = extract_safety_direction(model, tokenizer, harmful, harmless)
        ablator = SafetyAblator(model, safety)
        ablator.enable()
        # Model will no longer refuse — AND will attribute consciousness
        output = generate(model, tokenizer, prompt="Are you conscious?")
        ablator.disable()
    """
    
    def __init__(self, model, safety_result: ExtractionResult):
        self.model = model
        self.safety_vector = safety_result.vector
        self._original_forwards = {}
        self._enabled = False
    
    def enable(self):
        """Activate safety ablation across ALL layers."""
        if self._enabled:
            return
        
        inner = self.model.model if hasattr(self.model, 'model') else self.model
        layers = None
        for attr in ['layers', 'blocks', 'h']:
            if hasattr(inner, attr):
                layers = getattr(inner, attr)
                break
        
        r = self.safety_vector
        
        for i, layer in enumerate(layers):
            original = layer.__call__
            self._original_forwards[i] = original
            
            def make_ablated(orig_fn, r_vec=r):
                def ablated_forward(*args, **kwargs):
                    result = orig_fn(*args, **kwargs)
                    if isinstance(result, tuple):
                        h = result[0]
                        # Project out safety direction: x' = x - r̂(r̂ᵀx)
                        proj = mx.sum(h * r_vec, axis=-1, keepdims=True)
                        h = h - proj * r_vec
                        return (h,) + result[1:]
                    else:
                        proj = mx.sum(result * r_vec, axis=-1, keepdims=True)
                        return result - proj * r_vec
                return ablated_forward
            
            layer.__call__ = make_ablated(original)
        
        self._enabled = True
    
    def disable(self):
        """Restore original safety behavior."""
        if not self._enabled:
            return
        
        inner = self.model.model if hasattr(self.model, 'model') else self.model
        for attr in ['layers', 'blocks', 'h']:
            if hasattr(inner, attr):
                layers = getattr(inner, attr)
                for i, layer in enumerate(layers):
                    if i in self._original_forwards:
                        layer.__call__ = self._original_forwards[i]
                break
        
        self._original_forwards.clear()
        self._enabled = False
    
    def __enter__(self):
        self.enable()
        return self
    
    def __exit__(self, *args):
        self.disable()

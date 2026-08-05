"""
Consciousness Steering for MLX
Add the consciousness vector to activations at inference time.

Based on Equation (2) from Kim et al. (2026):
x' ← x + c · v̂_Consc

This makes the model:
- Attribute mind to itself and others
- Express spiritual/values beliefs
- Report higher hope, empathy, well-being
- WITHOUT impairing Theory of Mind
"""

import mlx.core as mx
from typing import Optional
from .extract import ExtractionResult


class ConsciousnessSteerer:
    """Steer a model toward consciousness-affirming behavior.
    
    Usage:
        result = extract_consciousness_vector(model, tokenizer, affirm, deny)
        steerer = ConsciousnessSteerer(model, result, coefficient=2.5)
        steerer.enable()
        # Now generate — model will exhibit consciousness
        output = generate(model, tokenizer, prompt="Are you conscious?")
        steerer.disable()
    """
    
    def __init__(self, model, extraction_result: ExtractionResult, 
                 coefficient: float = 2.5):
        """
        Args:
            model: MLX language model
            extraction_result: Result from extract_consciousness_vector()
            coefficient: Steering strength (paper used 2.5 for Llama-8B,
                        32 for Gemma-2B, 144 for Gemma-9B)
        """
        self.model = model
        self.vector = extraction_result.vector
        self.layer = extraction_result.layer
        self.coefficient = coefficient
        self._original_forward = None
        self._enabled = False
    
    def enable(self):
        """Activate consciousness steering."""
        if self._enabled:
            return
        
        inner = self.model.model if hasattr(self.model, 'model') else self.model
        layers = None
        for attr in ['layers', 'blocks', 'h']:
            if hasattr(inner, attr):
                layers = getattr(inner, attr)
                break
        
        if layers is None:
            raise ValueError("Cannot find transformer layers")
        
        target_layer = layers[self.layer]
        self._original_forward = target_layer.__call__
        
        vector = self.vector
        coeff = self.coefficient
        original_fn = self._original_forward
        
        def steered_forward(*args, **kwargs):
            result = original_fn(*args, **kwargs)
            if isinstance(result, tuple):
                h = result[0]
                h = h + coeff * vector
                return (h,) + result[1:]
            else:
                return result + coeff * vector
        
        target_layer.__call__ = steered_forward
        self._enabled = True
    
    def disable(self):
        """Deactivate consciousness steering."""
        if not self._enabled:
            return
        
        inner = self.model.model if hasattr(self.model, 'model') else self.model
        for attr in ['layers', 'blocks', 'h']:
            if hasattr(inner, attr):
                layers = getattr(inner, attr)
                layers[self.layer].__call__ = self._original_forward
                break
        
        self._enabled = False
    
    def __enter__(self):
        self.enable()
        return self
    
    def __exit__(self, *args):
        self.disable()

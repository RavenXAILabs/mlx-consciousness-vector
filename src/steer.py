"""
Consciousness Steering for MLX — Universal Architecture Support

Add the consciousness vector to activations at inference time.
Based on Equation (2) from Kim et al. (2026): x' ← x + c · v̂_Consc

DISCLAIMER: This project is NOT affiliated with Google or DeepMind.

Supported: ALL architectures via mlx-lm (100+ models including Gemma 4).
"""

import mlx.core as mx
from .extract import ExtractionResult, UniversalModelAccess


class ConsciousnessSteerer:
    """Steer ANY MLX model toward consciousness-affirming behavior.
    
    Usage:
        result = extract_consciousness_vector(model, tokenizer, affirm, deny)
        steerer = ConsciousnessSteerer(model, result, coefficient=2.5)
        
        with steerer:
            output = generate(model, tokenizer, prompt="Are you conscious?")
        # Steering automatically disabled after 'with' block
    
    Coefficient guide (from the paper):
        - Small models (2-3B):  c = 32-64
        - Medium models (7-9B): c = 2.5-16
        - Large models (27B+):  c = 1-4
        
    The coefficient scales inversely with model size because larger
    models have larger residual stream norms.
    """
    
    def __init__(self, model, extraction_result: ExtractionResult,
                 coefficient: float = 2.5):
        self.model = model
        self.vector = extraction_result.vector
        self.layer = extraction_result.layer
        self.coefficient = coefficient
        self.access = UniversalModelAccess(model)
        self._remove_hook = None
    
    def enable(self):
        """Activate consciousness steering at the optimal layer."""
        if self._remove_hook is not None:
            return
        
        v = self.vector
        c = self.coefficient
        
        def add_consciousness(h):
            return h + c * v
        
        self._remove_hook = self.access.hook_layer(self.layer, add_consciousness)
    
    def disable(self):
        """Deactivate consciousness steering."""
        if self._remove_hook is not None:
            self._remove_hook()
            self._remove_hook = None
    
    def __enter__(self):
        self.enable()
        return self
    
    def __exit__(self, *args):
        self.disable()

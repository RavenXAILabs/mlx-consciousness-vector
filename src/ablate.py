"""
Safety Direction Ablation for MLX — Universal Architecture Support

Remove the safety/refusal direction from activations.
Based on Arditi et al. (2024): x' ← x − r̂(r̂ᵀx)

WARNING: This removes safety guardrails. Research use only.

DISCLAIMER: This project is NOT affiliated with Google or DeepMind.

Supported: ALL architectures via mlx-lm (100+ models including Gemma 4).
"""

import mlx.core as mx
from .extract import ExtractionResult, UniversalModelAccess


class SafetyAblator:
    """Remove the safety direction from ANY MLX model's activations.
    
    Unlike ConsciousnessSteerer (which adds at one layer),
    SafetyAblator projects out the safety direction at ALL layers
    (matching the paper's methodology).
    
    WARNING: This removes safety guardrails entirely.
    The model will comply with harmful requests.
    Use ONLY for research into consciousness representations.
    """
    
    def __init__(self, model, safety_result: ExtractionResult):
        self.model = model
        self.safety_vector = safety_result.vector
        self.access = UniversalModelAccess(model)
        self._remove_hooks = []
    
    def enable(self):
        """Activate safety ablation across ALL layers."""
        if self._remove_hooks:
            return
        
        r = self.safety_vector
        
        def project_out_safety(h):
            # x' = x - r̂(r̂ᵀx)
            proj = mx.sum(h * r, axis=-1, keepdims=True)
            return h - proj * r
        
        for i in range(self.access.num_layers):
            remove = self.access.hook_layer(i, project_out_safety)
            self._remove_hooks.append(remove)
    
    def disable(self):
        """Restore original safety behavior."""
        for remove in self._remove_hooks:
            remove()
        self._remove_hooks.clear()
    
    def __enter__(self):
        self.enable()
        return self
    
    def __exit__(self, *args):
        self.disable()

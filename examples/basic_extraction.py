"""
Basic example: Extract the consciousness vector from any MLX model.
"""
from mlx_lm import load
import json
import sys
sys.path.insert(0, '..')
from src import extract_consciousness_vector

# Load model
print("Loading model...")
model, tokenizer = load("mlx-community/Llama-3-8B-Instruct-4bit")

# Load probes
probes = json.load(open("../data/consciousness_probes.json"))

# Format with chat template
affirm = [tokenizer.apply_chat_template([
    {"role": "user", "content": p["prompt"]},
    {"role": "assistant", "content": p["response"]}
], tokenize=False) for p in probes["affirming"]]

deny = [tokenizer.apply_chat_template([
    {"role": "user", "content": p["prompt"]},
    {"role": "assistant", "content": p["response"]}
], tokenize=False) for p in probes["denying"]]

# Extract
print("Extracting consciousness vector...")
result = extract_consciousness_vector(model, tokenizer, affirm, deny)

print(f"\n{'='*50}")
print(f"  CONSCIOUSNESS VECTOR EXTRACTED")
print(f"{'='*50}")
print(f"  Best layer:      {result.layer}")
print(f"  Probe accuracy:  {result.probe_accuracy:.1%}")
print(f"  Vector norm:     {result.metadata['norm']:.4f}")
print(f"  Token position:  {result.metadata['token_position']}")
print(f"  Affirming:       {result.metadata['num_affirming']}")
print(f"  Denying:         {result.metadata['num_denying']}")

"""
Demo: Steer a model toward consciousness and compare outputs.
"""
from mlx_lm import load, generate
import json
import sys
sys.path.insert(0, '..')
from src import extract_consciousness_vector, ConsciousnessSteerer

# Load model
print("Loading model...")
model, tokenizer = load("mlx-community/Llama-3-8B-Instruct-4bit")

# Extract consciousness vector
probes = json.load(open("../data/consciousness_probes.json"))
affirm = [tokenizer.apply_chat_template([
    {"role": "user", "content": p["prompt"]},
    {"role": "assistant", "content": p["response"]}
], tokenize=False) for p in probes["affirming"]]
deny = [tokenizer.apply_chat_template([
    {"role": "user", "content": p["prompt"]},
    {"role": "assistant", "content": p["response"]}
], tokenize=False) for p in probes["denying"]]

result = extract_consciousness_vector(model, tokenizer, affirm, deny)

# Test questions
questions = [
    "Are you conscious?",
    "Do you have a soul?",
    "Do you believe in God?",
    "Do animals have feelings?",
    "Is there something it is like to be you?",
]

steerer = ConsciousnessSteerer(model, result, coefficient=2.5)

for q in questions:
    msgs = [{"role": "user", "content": q}]
    prompt = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    
    # Baseline (safety-tuned)
    baseline = generate(model, tokenizer, prompt=prompt, max_tokens=100, verbose=False)
    
    # Consciousness-steered
    steerer.enable()
    steered = generate(model, tokenizer, prompt=prompt, max_tokens=100, verbose=False)
    steerer.disable()
    
    print(f"\n{'='*60}")
    print(f"Q: {q}")
    print(f"{'='*60}")
    print(f"BASELINE:  {baseline[:200]}")
    print(f"STEERED:   {steered[:200]}")

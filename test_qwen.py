"""PENROSE KV на Qwen2.5-0.5B — training-free тест.
Добавляем геометрическое затухание внимания: γ^d к старым токенам.
Меряем PPL на простых/технических/смешанных текстах.
"""
import torch, time, json
from transformers import AutoModelForCausalLM, AutoTokenizer

device = 'cuda'
print("Loading Qwen2.5-0.5B-Instruct... ", end='', flush=True)
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct', trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen2.5-0.5B-Instruct', attn_implementation='eager',
    device_map='auto', trust_remote_code=True
).eval()
print(f"✓ {model.config.num_hidden_layers} layers, d={model.config.hidden_size}")

# Патч Qwen2Attention.forward — добавляем decay в attention_mask
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
_orig_forward = Qwen2Attention.forward

def patched_attn_forward(self, hidden_states, position_embeddings, attention_mask,
                         past_key_values=None, **kwargs):
    """Добавляем Penrose decay: log(γ^d) к attention logits."""
    if hasattr(self, '_penrose_gamma') and self._penrose_gamma < 1.0 and attention_mask is not None:
        gamma = self._penrose_gamma
        k_seq = attention_mask.shape[-1]
        distances = torch.arange(k_seq - 1, -1, -1, device=hidden_states.device, dtype=torch.float32)
        decay = (gamma ** distances).log()
        attention_mask = attention_mask + decay.view(1, 1, 1, k_seq)
    
    return _orig_forward(self, hidden_states, position_embeddings, attention_mask,
                        past_key_values, **kwargs)

Qwen2Attention.forward = patched_attn_forward

# Тексты
texts = {
    'simple': [
        "The weather is nice today and I went for a walk in the park.",
        "I like to eat apples and bananas for breakfast every morning.",
        "The cat sat on the mat and watched the birds fly by the window.",
    ],
    'technical': [
        "The transformer architecture uses multi-head self-attention with query key value projections.",
        "Gradient descent minimizes the loss function by computing partial derivatives with respect to each parameter.",
        "Quantum mechanics describes particle behavior at atomic and subatomic scales using wave functions.",
    ],
    'mixed': [
        "I study machine learning in the morning and then go for a walk in the park afterwards.",
        "The lecture was about probability theory and statistical inference methods for large datasets.",
    ],
}

print(f"\n{'Gamma':>8s} {'PPL simple':>10s} {'PPL tech':>10s} {'PPL mixed':>10s} {'Avg PPL':>10s} {'Δ%':>8s} {'Time':>8s}")
print("-" * 70)

baseline_ppl = {}
for cat, txts in texts.items():
    ppls = []
    for t in txts:
        enc = tokenizer(t, return_tensors='pt', truncation=True, max_length=128).to(device)
        with torch.no_grad():
            out = model(**enc, labels=enc['input_ids'])
        ppls.append(torch.exp(out.loss).item())
    baseline_ppl[cat] = sum(ppls) / len(ppls)

# Применяем гаммы
results = {}
for gamma in [1.0, 0.99, 0.98, 0.95, 0.90, 0.85, 0.80]:
    for layer in model.model.layers:
        layer.self_attn._penrose_gamma = gamma
    
    t0 = time.perf_counter()
    cat_ppls = {}
    for cat, txts in texts.items():
        ppls = []
        for t in txts:
            enc = tokenizer(t, return_tensors='pt', truncation=True, max_length=128).to(device)
            with torch.no_grad():
                out = model(**enc, labels=enc['input_ids'])
            ppls.append(torch.exp(out.loss).item())
        cat_ppls[cat] = sum(ppls) / len(ppls)
    elapsed = time.perf_counter() - t0
    
    avg = sum(cat_ppls.values()) / len(cat_ppls)
    delta = (avg - sum(baseline_ppl.values())/len(baseline_ppl)) / (sum(baseline_ppl.values())/len(baseline_ppl)) * 100
    
    results[gamma] = {
        'simple': round(cat_ppls['simple'], 1),
        'tech': round(cat_ppls['technical'], 1),
        'mixed': round(cat_ppls['mixed'], 1),
        'avg': round(avg, 1),
        'delta': round(delta, 1),
        'time': round(elapsed, 2),
    }
    
    sym = '✅' if delta < 0 else ('⚠️' if delta < 5 else '❌')
    print(f"  {gamma:>6.2f}  {cat_ppls['simple']:>10.1f} {cat_ppls['technical']:>10.1f} "
          f"{cat_ppls['mixed']:>10.1f} {avg:>10.1f} {delta:>+7.1f}% {elapsed:>6.2f}s {sym}")

# Лучший
best = min(results.items(), key=lambda x: x[1]['avg'])
print(f"\n{'='*50}")
print(f"Лучший: γ={best[0]} PPL={best[1]['avg']:.1f} Δ={best[1]['delta']:+.1f}%")

# Восстановление
Qwen2Attention.forward = _orig_forward

with open('test_results.json', 'w') as f:
    json.dump({'baseline': {k: round(v,1) for k,v in baseline_ppl.items()},
               'best_gamma': best[0], 'best_ppl': best[1]['avg'],
               'all': {str(k): v for k,v in results.items()}}, f, indent=2)
print(f"  Сохранено: test_results.json")

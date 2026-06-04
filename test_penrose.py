"""PENROSE KV-СЖАТИЕ — тест на GPT-2.
Патчим attention_mask добавляя геометрическое затухание старых токенов.
Сравниваем: full context vs sliding window vs Penrose decay.
"""
import torch, time, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention

device = 'cuda'
print("Loading GPT-2... ", end='', flush=True)
tokenizer = AutoTokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained('gpt2', attn_implementation='eager').to(device).eval()
print(f"✓ {model.config.n_layer} layers")

texts_long = [
    "The weather is nice today and I went for a walk in the park. Birds were singing.",
    """The transformer architecture has revolutionized natural language processing. It uses multi-head 
self-attention mechanisms to capture contextual relationships between tokens. The key innovation is 
that it processes all tokens in parallel rather than sequentially. This enables training on much larger 
datasets. The attention mechanism computes weighted combinations of value vectors.""",
    """Deep learning has made remarkable progress in recent years. Neural networks with many layers 
can learn hierarchical representations of data. Convolutional networks excel at image recognition 
tasks. Recurrent networks handle sequential data effectively. The backpropagation algorithm computes 
gradients through the chain rule. Optimization methods like Adam and SGD update parameters.""",
]

# ============================================================
# Патч: добавляем decay в attention_mask
# ============================================================
orig_forward = GPT2Attention.forward

def patched_forward(self, hidden_states, past_key_values=None, attention_mask=None,
                    encoder_hidden_states=None, encoder_attention_mask=None,
                    output_attentions=False, **kwargs):
    """Добавляем KV-затухание к attention_mask."""
    
    # Penrose decay: добавляем log(γ^d) к attention logits
    if hasattr(self, '_penrose_gamma') and self._penrose_gamma < 1.0 and attention_mask is not None:
        gamma = self._penrose_gamma
        k_seq = attention_mask.shape[-1]
        distances = torch.arange(k_seq - 1, -1, -1, device=device, dtype=torch.float32)
        decay = (gamma ** distances).log()  # [k_seq]
        # Добавляем к causal mask (которая уже -inf для будущих токенов, 0 для доступных)
        decay_mask = decay.view(1, 1, 1, k_seq)
        attention_mask = attention_mask + decay_mask
    
    # Sliding window: маскируем всё что дальше N токенов
    if hasattr(self, '_sliding_window') and self._sliding_window > 0 and attention_mask is not None:
        w = self._sliding_window
        k_seq = attention_mask.shape[-1]
        if k_seq > w:
            window_mask = torch.zeros(1, 1, 1, k_seq, device=device)
            window_mask[:, :, :, :k_seq - w] = -float('inf')
            attention_mask = attention_mask + window_mask
    
    return orig_forward(self, hidden_states, past_key_values, attention_mask,
                       encoder_hidden_states, encoder_attention_mask, output_attentions, **kwargs)

GPT2Attention.forward = patched_forward

# ============================================================
# Бенчмарк
# ============================================================
def measure(texts, gamma=None, window=None):
    attns = [m for m in model.modules() if isinstance(m, GPT2Attention)]
    for a in attns:
        a._penrose_gamma = gamma if gamma is not None else 1.0
        a._sliding_window = window if window is not None else 0
    
    ppls, t0 = [], time.perf_counter()
    for text in texts:
        enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=256).to(device)
        with torch.no_grad():
            out = model(**enc, labels=enc['input_ids'])
        ppls.append(torch.exp(out.loss).item())
    elapsed = time.perf_counter() - t0
    return sum(ppls)/len(ppls), elapsed, ppls

# Baseline
ppl_base, t_base, _ = measure(texts_long, gamma=1.0)
print(f"\n{'Стратегия':<20s} {'PPL':>8s} {'ΔPPL':>8s} {'Время':>8s}")
print("-" * 48)
print(f"  {'Full context':<20s} {ppl_base:>8.1f} {'':>8s} {t_base:>7.3f}s ◀ baseline")

best_penrose = (None, float('inf'), 0)

for gamma in [0.995, 0.99, 0.98, 0.95, 0.90, 0.80]:
    ppl, t, _ = measure(texts_long, gamma=gamma)
    delta = (ppl - ppl_base) / ppl_base * 100
    if ppl < best_penrose[1]:
        best_penrose = (gamma, ppl, delta)
    print(f"  {'Penrose γ='+str(gamma):<20s} {ppl:>8.1f} {delta:>+7.1f}% {t:>7.3f}s")

for w in [16, 32, 64, 128]:
    ppl, t, _ = measure(texts_long, window=w)
    delta = (ppl - ppl_base) / ppl_base * 100
    print(f"  {'Window='+str(w):<20s} {ppl:>8.1f} {delta:>+7.1f}% {t:>7.3f}s")

print(f"\n{'═'*48}")
print(f"  Лучший Penrose: γ={best_penrose[0]} PPL={best_penrose[1]:.1f} Δ={best_penrose[2]:+.1f}%")
print(f"  Baseline:       PPL={ppl_base:.1f}")

verdict = '✅ TIER A' if abs(best_penrose[2]) < 15 else '❌'
print(f"  Вердикт:        {verdict}")

result = {
    'baseline_ppl': round(ppl_base, 1),
    'best_penrose': {'gamma': best_penrose[0], 'ppl': round(best_penrose[1],1), 'delta_pct': round(best_penrose[2],1)},
    'verdict': verdict,
}
with open('test_results.json', 'w') as f:
    json.dump(result, f, indent=2)

GPT2Attention.forward = orig_forward
print(f"\n  Сохранено: test_results.json")

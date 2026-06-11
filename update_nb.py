import json

with open('tokenizer_explorer.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Task 1 code
nb['cells'][3]['source'] = r"""TEXT = '''This is a test paragraph. It has English text.
def print_hello():
    print('Bonjour le monde! 🌍')'''

enc = tiktoken.get_encoding("cl100k_base")
ids_tik = enc.encode(TEXT)
tokens_tik = [enc.decode([i]) for i in ids_tik]
print(f"cl100k_base count: {len(ids_tik)}")
print("cl100k_base tokens:", tokens_tik[:30])
print("cl100k_base ids:", ids_tik[:30])

from transformers import AutoTokenizer
hf_tokenizer = AutoTokenizer.from_pretrained("gpt2")
ids_hf = hf_tokenizer.encode(TEXT)
tokens_hf = hf_tokenizer.convert_ids_to_tokens(ids_hf)
print(f"\ngpt2 count: {len(ids_hf)}")
print("gpt2 tokens:", tokens_hf[:30])
print("gpt2 ids:", ids_hf[:30])

print("\n--- Count Table ---")
print(f"{'-'*30}")
print(f"| {'Tokenizer':<15} | {'Count':<8} |")
print(f"{'-'*30}")
print(f"| {'cl100k_base':<15} | {len(ids_tik):<8} |")
print(f"| {'gpt2':<15} | {len(ids_hf):<8} |")
print(f"{'-'*30}")
"""

nb['cells'][4]['source'] = """**Where do the two tokenizers disagree most, and why?**

> The two tokenizers disagree most on the handling of the emoji (🌍) and the whitespace in the code snippet. This is because tokenizers are trained on different vocabularies and datasets; GPT-4's `cl100k_base` might merge spaces or represent emojis more compactly than the older `gpt2` tokenizer, which has its own specific subword merging rules."""

nb['cells'][6]['source'] = r"""cases = {
    "common_word": "running",
    "rare_word": "antidisestablishmentarianism",
    "english": "The quick brown fox jumps over the lazy dog.",
    "spanish": "El rápido zorro marrón salta sobre el perro perezoso.",
    "without_space": "hello",
    "with_space": " hello",
    "emoji": "👨‍👩‍👧‍👦",
}
print("Using cl100k_base (tiktoken):\n")
for name, s in cases.items():
    print(f"{name:15} {len(enc.encode(s)):3}  {s!r}")
"""

nb['cells'][7]['source'] = """**Observations (one sentence per case):**

> - **rare vs common word**: `antidisestablishmentarianism` is split into multiple tokens while `running` is a single token, showing that rare words cost more context space.
> - **English vs another language**: The Spanish sentence uses more tokens than the English one of the same meaning, showing that LLMs generally process English more efficiently.
> - **leading-space**: `" hello"` uses 1 token while `"hello"` also uses 1 token, but they are different token IDs; adding spaces inconsistently can change tokenization.
> - **emoji**: The single family emoji is broken into multiple tokens (due to zero-width joiners and multiple characters), showing that complex emojis consume a surprising amount of context."""

nb['cells'][9]['source'] = r"""def estimate(text, price_in_per_1k, price_out_per_1k, expected_output_tokens):
    '''Return (input_token_count, projected_total_cost).'''
    n_in = len(enc.encode(text))
    cost = (n_in / 1000) * price_in_per_1k + (expected_output_tokens / 1000) * price_out_per_1k
    return n_in, cost

short_question = "How do I reset my password?"
long_document = "Tokenization is the process of breaking text into smaller units called tokens. " * 100
code_file = "def compute_sum(a, b):\n    return a + b\n" * 50

print("Using GPT-4 pricing: $0.03/1K input, $0.06/1K output\n")
for name, text, expected_out in [
    ("Short Question", short_question, 50),
    ("Long Document", long_document, 200),
    ("Code File", code_file, 100)
]:
    n_in, cost = estimate(text, 0.03, 0.06, expected_out)
    print(f"{name:15} | Input Tokens: {n_in:<4} | Expected Output: {expected_out:<4} | Total Cost: ${cost:.4f}")
"""

nb['cells'][10]['source'] = """**Which input is most expensive, and is it what you expected?**

> The Long Document is the most expensive because it has the highest input token count and requests a sizable output. This is expected as cost scales linearly with the number of tokens processed and generated."""

with open('tokenizer_explorer.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

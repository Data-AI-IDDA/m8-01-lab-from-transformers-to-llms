import tiktoken
from transformers import AutoTokenizer

enc = tiktoken.get_encoding("cl100k_base")
gpt2 = AutoTokenizer.from_pretrained("gpt2")

def print_case(name, text1, text2):
    print(f"--- Case: {name} ---")
    for t in [text1, text2]:
        ids_c = enc.encode(t)
        ids_g = gpt2.encode(t)
        print(f"Text: {t!r}")
        print(f"  cl100k_base: {len(ids_c)} tokens -> {ids_c} {[enc.decode([i]) for i in ids_c]}")
        print(f"  gpt2:        {len(ids_g)} tokens -> {ids_g} {[gpt2.decode([i]) for i in ids_g]}")
    print()

# Case 1: Rare/made-up vs Common
print_case("Rare vs Common Word", "congratulations", "congretulatiens")

# Case 2: English vs Chinese vs Spanish
print_case("English vs Spanish vs Chinese", 
           "Deep learning models require a significant amount of computational resources to train.",
           "Los modelos de aprendizaje profundo requieren una cantidad significativa de recursos computacionales para entrenarse.")

# Case 3: Code vs Prose
print_case("Code vs Prose",
           "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n-1) + fib(n-2)",
           "To find the Fibonacci number, return n if n is less than or equal to one, otherwise sum the two previous Fibonacci numbers.")

# Case 4: Leading space
print_case("Leading Space", "hello", " hello")
print_case("Leading Space Code", "def", " def")

# Case 5: Emoji
print_case("Emoji", "🚀", "🚀🚀🚀")

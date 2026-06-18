import tiktoken
from transformers import AutoTokenizer

TEXT = "AI models like GPT-4 are incredibly powerful and versatile. Let's write some code: `result = [x * 2 for x in range(10) if x % 2 == 0]`. Deep learning is fascinating: 'El aprendizaje profundo y el procesamiento del lenguaje natural son fascinantes.' 人工智能和机器学习正在改变世界。 🚀🤖🧠✨"

# cl100k_base (GPT-4)
enc_cl100k = tiktoken.get_encoding('cl100k_base')
ids_cl100k = enc_cl100k.encode(TEXT)
tokens_cl100k = [enc_cl100k.decode([i]) for i in ids_cl100k]

# gpt2
enc_gpt2 = AutoTokenizer.from_pretrained('gpt2')
ids_gpt2 = enc_gpt2.encode(TEXT)
tokens_gpt2 = [enc_gpt2.decode([i]) for i in ids_gpt2]

print('cl100k_base count:', len(ids_cl100k))
print('gpt2 count:', len(ids_gpt2))
print('\nTokens cl100k_base:', tokens_cl100k)
print('\nTokens gpt2:', tokens_gpt2)

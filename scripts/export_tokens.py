import json

from pathlib import Path
from tokenizers import Tokenizer


tokenizer_path = Path("models/smollm2-135m/tokenizer.json")

tokenizer = Tokenizer.from_file(str(tokenizer_path)).compile()


prompt = input("Enter your prompt: ")


encoded = tokenizer.encode(prompt,add_special_tokens=False)

token_ids = list(encoded.ids)

tokens = tokenizer.decode_tokens(token_ids)


if len(token_ids) == 0:
    raise ValueError("Prompt produced no tokens")


data = {
    "prompt": prompt,
    "tokens": tokens,
    "token_ids": token_ids,
    "num_tokens": len(token_ids)
}


output_path = Path("data/input_tokens.json")

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(data, file,indent=4,ensure_ascii=False)


print("\nOriginal prompt:", prompt)

print("Tokens:", tokens)

print("Token IDs:", token_ids)

print("Total tokens:", len(token_ids))

print("Saved to:", output_path)
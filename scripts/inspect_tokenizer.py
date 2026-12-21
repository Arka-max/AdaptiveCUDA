import json
from pathlib import Path


tokenizer_path = Path(
    "models/smollm2-135m/tokenizer.json"
)

with open(tokenizer_path, "r", encoding="utf-8") as file:

    tokenizer = json.load(file)


print("Tokenizer Inspection")
print("--------------------------")

print("\nTop-level keys:")

for key in tokenizer:
    print(key)


model = tokenizer["model"]

vocab = model["vocab"]

merges = model["merges"]


print("\nTokenizer type:", model["type"])

print("Vocabulary size:", len(vocab))

print("Total merge rules:", len(merges))


print("\nFirst 20 vocabulary entries:")
print("--------------------------")

for token, token_id in list(vocab.items())[:20]:

    print(repr(token), "->", token_id)


print("\nFirst 20 BPE merge rules:")
print("--------------------------")

for merge in merges[:20]:

    print(merge)


print("\nAdded tokens:")
print("--------------------------")

for token in tokenizer.get("added_tokens", []):

    print(
        "Token:", repr(token["content"]),
        "ID:", token["id"]
    )


print("\nPre-tokenizer:")
print(tokenizer.get("pre_tokenizer"))


print("\nDecoder:")
print(tokenizer.get("decoder"))
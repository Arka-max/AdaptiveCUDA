from tokenizers import Tokenizer
from pathlib import Path


tokenizer_path = Path("models/smollm2-135m/tokenizer.json")

tokenizer = Tokenizer.from_file(str(tokenizer_path)).compile()


prompts = [
    "Hello",
    " Hello",
    "I love CUDA",
    "I love programming",
    "What is artificial intelligence?",
    "NVIDIA RTX 5060",
    "AdaptiveCUDA"
]

all_passed = True

for prompt in prompts:

    encoded = tokenizer.encode(prompt,add_special_tokens=False)

    token_ids = list(encoded.ids)

    tokens = tokenizer.decode_tokens(token_ids)

    decoded = tokenizer.decode(
        token_ids,
        skip_special_tokens=False
    )

    print("\n------------------------------")

    print("Original text:", repr(prompt))

    print("Tokens:", tokens)

    print("Token IDs:", token_ids)

    print("Token count:", len(token_ids))

    print("Decoded text:", repr(decoded))

    if prompt == decoded:

        print("Round-trip test: PASSED")

    else:

        print("Round-trip test: FAILED")

        all_passed = False


if all_passed:

    print("\nAll round-trip tests passed!")

else:

    print("\nSome round-trip tests failed!")
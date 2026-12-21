import json
from pathlib import Path

data_dir = Path("data")

data_dir.mkdir(exist_ok=True)

invalid_inputs = {
    "negative_token.json": {
        "prompt": "I love CUDA",
        "token_ids": [57, -10, 39971, 4895],
        "num_tokens": 4
    },

    "out_of_range_token.json": {
        "prompt": "I love CUDA",
        "token_ids": [57, 49152, 39971, 4895],
        "num_tokens": 4
    },

    "empty_tokens.json": {
        "prompt": "",
        "token_ids": [],
        "num_tokens": 0
    },

    "invalid_count.json": {
        "prompt": "I love CUDA",
        "token_ids": [57, 2606, 39971, 4895],
        "num_tokens": 10
    },

    "invalid_token_type.json": {
        "prompt": "I love CUDA",
        "token_ids": [57, 2.5, 39971, 4895],
        "num_tokens": 4
    }
}

for filename, content in invalid_inputs.items():

    file_path = data_dir / filename

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(content, file, indent=4)

    print("Created:", file_path)
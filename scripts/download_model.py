from pathlib import Path
from urllib.request import urlretrieve


model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

model_directory = Path("models/smollm2-135m")

model_directory.mkdir(parents=True,exist_ok=True)

files = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json"
]

for filename in files:

    url = (
        f"https://huggingface.co/"
        f"{model_name}/resolve/main/{filename}"
    )

    output_path = model_directory / filename

    print(f"Downloading {filename}...")

    urlretrieve(url, output_path)

    size_mb = output_path.stat().st_size / (1024 * 1024)

    print(f"Downloaded: {size_mb:.2f} MiB")

print("\nModel download completed!")
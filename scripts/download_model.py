"""Explicit downloads only. Gated weights must be supplied separately."""
import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["smollm2", "qwen"], default="smollm2")
args = parser.parse_args()
entry = json.loads(Path("models/registry.json").read_text())[args.model]
directory = Path(entry["directory"])
directory.mkdir(parents=True, exist_ok=True)
files = ["config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "model.safetensors"]
if args.model == "smollm2":
    files.append("special_tokens_map.json")
for name in files:
    target = directory / name
    if not target.exists():
        print("Downloading", name)
        temporary = directory / (name + ".part")
        urlretrieve(f"https://huggingface.co/{entry['repo']}/resolve/main/{name}", temporary)
        temporary.replace(target)

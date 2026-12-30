"""Interactive tokenizer front end. All predictions come from AdaptiveCUDA."""
import argparse
import json
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

registry = json.loads(Path("models/registry.json").read_text())
root = None
tokenizer = None


def select_model(name):
    global root, tokenizer
    path = Path(registry[name]["directory"])
    for filename in ("tokenizer.json", "tokenizer_config.json", "config.json",
                     "generation_config.json", "model.safetensors"):
        if not (path / filename).is_file():
            hint = f"py scripts/download_model.py --model {name}"
            if name == "llama":
                hint = "Gated weights and scaled RoPE are not supported by this launcher."
            raise SystemExit(f"Missing {path / filename}. {hint}")
    new_tokenizer = Tokenizer.from_file(str(path / "tokenizer.json")).compile()
    root, tokenizer = path, new_tokenizer


def encode(text, chat):
    if tokenizer is None:
        select_model("smollm2")
    if not text.strip():
        raise ValueError("Please enter a nonempty prompt")
    if chat:
        from jinja2.sandbox import SandboxedEnvironment
        metadata = json.loads((root / "tokenizer_config.json").read_text(encoding="utf8"))
        template = SandboxedEnvironment().from_string(metadata["chat_template"])
        text = template.render(messages=[{"role": "user", "content": text}],
                               add_generation_prompt=True)
    return list(tokenizer.encode(text, add_special_tokens=False).ids)


def start_engine(cache="off", capacity=256, kernels="baseline", model="smollm2"):
    return subprocess.Popen(["build/Release/AdaptiveCUDA.exe", "--generate",
                             "--cache", cache, "--capacity", str(capacity), "--kernels", kernels,
                             "--model", model],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf8")


def request(engine, ids, budget, verify=False, fixed=False):
    payload = {"ids": ids, "max_new_tokens": budget, "verify": verify, "fixed": fixed}
    print(json.dumps(payload), file=engine.stdin, flush=True)
    line = engine.stdout.readline()
    if not line:
        raise RuntimeError("CUDA engine exited")
    result = json.loads(line)
    if "error" in result:
        raise ValueError(result["error"])
    return result


def unload(engine):
    print('{"unload":true}', file=engine.stdin, flush=True)
    return json.loads(engine.stdout.readline())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--cache", choices=["on", "off"], default="off")
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--kernels", choices=["baseline", "optimized"], default="baseline")
    parser.add_argument("--model", choices=registry, default="smollm2")
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()
    if args.list_models:
        subprocess.run(["build/Release/AdaptiveCUDA.exe", "--list-models"], check=True)
        return
    while args.model:
        args.model = session(args)


def session(args):
    select_model(args.model)
    with start_engine(args.cache, args.capacity, args.kernels, args.model) as engine:
        line = engine.stdout.readline()
        if not line:
            raise SystemExit("Model loading failed")
        info = json.loads(line)
        print(info)
        switch = None
        print("Chat" if args.chat else "Raw completion", "context limit", info["limit"])
        while True:
            try:
                text = input("> ") if args.prompt is None else args.prompt
                if args.prompt is None and text == "/quit":
                    break
                if args.prompt is None and text.startswith("/model "):
                    name = text.split(maxsplit=1)[-1]
                    if name not in registry:
                        print("Models", list(registry))
                        continue
                    switch = name
                    break
                result = request(engine, encode(text, args.chat), args.max_new_tokens)
                print(tokenizer.decode(result["ids"], skip_special_tokens=True))
                print("Stop", result["reason"], "tokens", result["generated"],
                      "tokens/s", round(result["tokens_s"], 2), "cached", result["cache_length"])
            except EOFError:
                break
            except ValueError as error:
                if args.prompt is not None:
                    raise
                print(error)
            if args.prompt is not None:
                break
        print(unload(engine))
        return switch


if __name__ == "__main__":
    main()

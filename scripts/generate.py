"""Interactive tokenizer front end. All predictions come from AdaptiveCUDA."""
import argparse
import json
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

root = Path("models/smollm2-135m")
tokenizer = Tokenizer.from_file(str(root / "tokenizer.json")).compile()


def encode(text, chat):
    if not text.strip():
        raise ValueError("Please enter a nonempty prompt")
    if chat:
        from jinja2.sandbox import SandboxedEnvironment
        metadata = json.loads((root / "tokenizer_config.json").read_text(encoding="utf8"))
        template = SandboxedEnvironment().from_string(metadata["chat_template"])
        text = template.render(messages=[{"role": "user", "content": text}],
                               add_generation_prompt=True)
    return list(tokenizer.encode(text, add_special_tokens=False).ids)


def start_engine(cache="off", capacity=256, kernels="baseline"):
    return subprocess.Popen(["build/Release/AdaptiveCUDA.exe", "--generate",
                             "--cache", cache, "--capacity", str(capacity), "--kernels", kernels],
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--cache", choices=["on", "off"], default="off")
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--kernels", choices=["baseline", "optimized"], default="baseline")
    args = parser.parse_args()
    with start_engine(args.cache, args.capacity, args.kernels) as engine:
        info = json.loads(engine.stdout.readline())
        print("Chat" if args.chat else "Raw completion", "context limit", info["limit"])
        while True:
            try:
                text = input("> ") if args.prompt is None else args.prompt
                if args.prompt is None and text == "/quit":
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


if __name__ == "__main__":
    main()

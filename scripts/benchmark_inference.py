"""Fixed generation budgets. Run from project root after the Release build."""
import json
import argparse
import time
import generate
from pathlib import Path
from generate import start_engine, request, encode


def benchmark(model):
    generate.select_model(model)
    results = []
    reference = {}
    start = time.perf_counter()
    seed = encode("I love CUDA", False)
    seed_ms = (time.perf_counter() - start) * 1000
    for cache, kernels in [("off", "baseline"), ("on", "baseline"), ("on", "optimized")]:
        with start_engine(cache, 256, kernels, model) as engine:
            info = json.loads(engine.stdout.readline())
            print(info, flush=True)
            request(engine, seed, 4, fixed=True)
            for length in [4, 16, 32, 64, 128]:
                prompt = (seed * length)[:length]
                for budget in [8, 16, 32]:
                    trials = []
                    for _ in range(3):
                        start = time.perf_counter()
                        result = request(engine, prompt, budget, fixed=True)
                        result["round_trip_ms"] = (time.perf_counter() - start) * 1000
                        start = time.perf_counter()
                        generate.tokenizer.decode(result["ids"], skip_special_tokens=True)
                        result["decode_text_ms"] = (time.perf_counter() - start) * 1000
                        trials.append(result)
                    trials.sort(key=lambda row: row["total_ms"])
                    row = trials[1]
                    key = length, budget
                    baseline = reference.setdefault(key, row)
                    correct = all(t["ids"] == baseline["ids"] and len(t["ids"]) == budget
                                  for t in trials)
                    speedup = baseline["total_ms"] / row["total_ms"]
                    results.append(dict(info, **row, seed_encode_ms=seed_ms,
                                        cache=cache, kernels=kernels, trials=trials, correct=correct,
                                        speedup=speedup, reduction=100 * (1 - 1 / speedup),
                                        improvement=100 * (row["tokens_s"] / baseline["tokens_s"] - 1)))
                    print(cache, kernels, length, budget, round(row["tokens_s"], 2),
                          round(speedup, 3), correct, flush=True)
            print(generate.unload(engine))
    Path(f"build/inference-{model}.json").write_text(json.dumps(results, indent=2))
    if not all(row["correct"] for row in results):
        raise RuntimeError("Different greedy sequences, see inference report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=generate.registry, default="smollm2")
    benchmark(parser.parse_args().model)

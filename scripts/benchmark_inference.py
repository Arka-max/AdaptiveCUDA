"""Fixed generation budgets. Run from project root after the Release build."""
import json
from pathlib import Path
from generate import start_engine, request, encode


def benchmark():
    results = []
    reference = {}
    seed = encode("I love CUDA", False)
    for cache in ["off", "on"]:
        with start_engine(cache, 256) as engine:
            info = json.loads(engine.stdout.readline())
            print(info, flush=True)
            request(engine, seed, 4, fixed=True)
            for length in [4, 16, 32, 64, 128]:
                prompt = (seed * length)[:length]
                for budget in [8, 16, 32]:
                    trials = [request(engine, prompt, budget, fixed=True) for _ in range(3)]
                    trials.sort(key=lambda row: row["total_ms"])
                    row = trials[1]
                    key = length, budget
                    baseline = reference.setdefault(key, row)
                    correct = all(t["ids"] == baseline["ids"] and len(t["ids"]) == budget
                                  for t in trials)
                    speedup = baseline["total_ms"] / row["total_ms"]
                    results.append(dict(info, **row, cache=cache, trials=trials, correct=correct,
                                        speedup=speedup, reduction=100 * (1 - 1 / speedup),
                                        improvement=100 * (row["tokens_s"] / baseline["tokens_s"] - 1)))
                    print(cache, length, budget, round(row["tokens_s"], 2),
                          round(speedup, 3), correct, flush=True)
    Path("build/inference.json").write_text(json.dumps(results, indent=2))
    if not all(row["correct"] for row in results):
        raise RuntimeError("Different greedy sequences, see inference report")


if __name__ == "__main__":
    benchmark()

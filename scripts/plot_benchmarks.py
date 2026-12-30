"""Plot fixed-budget medians from benchmark_inference.py."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt


def plot(model, budget):
    data = json.loads(Path(f"build/inference-{model}.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    metrics = [("tokens_s", "Throughput (tokens/s)"), ("total_ms", "Generation (ms)"),
               ("peak_used_mib", "Observed device use (MiB)"),
               ("occupied_bytes", "Logical KV usage (MiB)")]
    for (key, title), axis in zip(metrics, axes.flat):
        for cache, kernels in [("off", "baseline"), ("on", "baseline"), ("on", "optimized")]:
            rows = [r for r in data if r["cache"] == cache and r["kernels"] == kernels
                    and r["generated"] == budget and r["correct"]]
            scale = 1048576 if key == "occupied_bytes" else 1
            axis.plot([r["input"] for r in rows], [r[key] / scale for r in rows],
                      marker="o", label=f"cache {cache}, {kernels}")
        axis.set(title=title, xlabel="Prompt tokens")
        axis.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.suptitle(f"{model} | {budget} generated tokens | median of three trials")
    fig.savefig(f"build/inference-{model}-{budget}.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="smollm2")
    parser.add_argument("--budget", type=int, choices=[8, 16, 32], default=16)
    args = parser.parse_args()
    plot(args.model, args.budget)

# CUDA Embedding Kernel Benchmark

## Hardware

- GPU — NVIDIA GeForce RTX 5060 Laptop GPU
- Streaming multiprocessors — 26
- Warp size — 32
- CUDA Toolkit — 13.5

## Model

- SmolLM2-135M-Instruct
- Vocabulary size — 49152
- Hidden dimension — 576
- Original weight precision — BF16
- Execution precision — FP32
- Embedding matrix storage — 108 MiB

## Benchmark methodology

- Input prompt — I love CUDA
- Number of tokens — 4
- Output shape — 4 × 576
- Warm-up executions — 20 per trial
- Benchmark executions — 1000 per trial
- Trials per configuration — 5
- Timing method — CUDA Events
- Selection metric — Median of trial averages
- Correctness verification — CPU reference implementation

## Results

| Threads per block | Median (us) | Min (us) | Max (us) | Correctness |
|---:|---:|---:|---:|---|
| 64 | 8.2793 | 7.9975 | 8.5473 | PASS |
| 128 | 8.0852 | 7.4446 | 8.3169 | PASS |
| 256 | 7.9943 | 7.0902 | 13.9813 | PASS |
| 512 | 9.7795 | 6.4053 | 14.3683 | PASS |
| 576 | 14.4181 | 13.1267 | 14.8148 | PASS |

## Observations

- The lowest measured median latency was 7.9943 microseconds
  using 256 threads per block.
- All five configurations passed numerical verification.
- The 256-thread configuration achieved approximately 1.80x
  speedup over the 576-thread configuration.
- The 128-thread and 256-thread median latencies were close.
- Additional testing is required across different sequence
  lengths and GPU contention conditions.

## Limitations

The benchmark uses a repeated four-token input.
Cache reuse, kernel launch overhead and GPU scheduling
variability may influence the measurements.
These results establish an initial configuration baseline
for future adaptive kernel selection.
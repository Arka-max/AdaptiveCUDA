# CUDA RMSNorm Kernel Benchmark

## Hardware

- GPU — NVIDIA GeForce RTX 5060 Laptop GPU
- Streaming multiprocessors — 26
- Warp size — 32
- CUDA Toolkit — 13.5

## Model Configuration

- Model — SmolLM2-135M-Instruct
- Hidden dimension — 576
- Input tokens — 4
- Input shape — [4, 576]
- Output shape — [4, 576]
- Execution precision — FP32

## Implementation

Implemented a custom CUDA RMSNorm kernel using:

- Register-based local accumulation
- Dynamic shared memory
- Parallel tree reduction
- Thread synchronization
- Reciprocal square root
- Pretrained RMSNorm scaling weights

The RMSNorm kernel directly consumes the output of
the CUDA embedding lookup kernel without intermediate
host-device transfers.

## Benchmark Methodology

- Timing method — CUDA Events
- Warm-up executions per trial — 20
- Measured executions per trial — 1000
- Trials per configuration — 5
- Total measured executions — 20000
- Selection metric — Median of trial averages
- Reference implementation — CPU RMSNorm
- Absolute tolerance — 1e-6
- Relative tolerance — 1e-5

## Results

| Threads | Shared memory | Median (us) | Min (us) | Max (us) | Status |
|---:|---:|---:|---:|---:|---|
| 64 | 256 B | 14.4946 | 13.1846 | 14.8801 | PASS |
| 128 | 512 B | 12.0992 | 11.2936 | 13.0329 | PASS |
| 256 | 1024 B | 12.9702 | 12.4751 | 13.5305 | PASS |
| 512 | 2048 B | 12.5146 | 10.7408 | 13.5775 | PASS |

## Numerical Verification

- Compared 2304 output elements against CPU reference.
- Maximum reported absolute error was 5.9605e-08.
- All four configurations passed verification.

## Observations

- The lowest measured median latency was 12.0992
  microseconds using 128 threads per block.
- Median latency decreased by 6.72% compared with
  the original 256-thread configuration.
- Different transformer operations produced different
  best measured thread configurations.

## Limitations

The benchmark uses a repeated four-token workload.
Additional experiments are required across sequence
lengths, GPU utilization levels and memory contention
conditions to evaluate adaptive kernel selection.
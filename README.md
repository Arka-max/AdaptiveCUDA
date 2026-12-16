# AdaptiveCUDA

### Contention-Aware LLM Inference Engine

AdaptiveCUDA is a C++ and CUDA-based LLM inference engine designed to explore runtime kernel selection under changing GPU workload conditions.

Unlike conventional static kernel selection approaches, AdaptiveCUDA aims to dynamically select suitable handwritten CUDA kernels based on GPU resource availability, workload contention, and historical performance measurements.

## Planned Features

- Custom C++ and CUDA inference runtime
- Handwritten CUDA computational kernels
- Multi-model support for SmolLM2, Llama, and Qwen
- GPU tensor and memory management
- KV cache management
- Concurrent inference using CUDA streams
- Contention-aware adaptive kernel selection
- Real-time GPU telemetry
- GPU workload contention simulator
- Static versus adaptive performance benchmarking
- Live performance visualization dashboard

## Technology Stack

- C++
- CUDA C++
- Python
- CMake
- NVIDIA NVML
- NVIDIA Nsight
- cuBLAS (external benchmarking)

## Development Environment

- GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- GPU Architecture: Blackwell
- CUDA Compute Capability: 12.0
- Operating System: Windows 11

## Project Status

Currently under active development.

- [x] CUDA fundamentals and kernel experimentation
- [x] Initial project architecture
- [ ] Tensor and GPU memory management
- [ ] Custom inference runtime
- [ ] Transformer operations
- [ ] Pretrained model integration
- [ ] Multi-model support
- [ ] Concurrent inference
- [ ] Adaptive kernel dispatcher
- [ ] Workload simulation
- [ ] Performance dashboard
- [ ] End-to-end benchmarking

## Project Objective

To investigate and demonstrate whether contention-aware runtime kernel selection can improve inference performance compared with fixed kernel selection under varying GPU workload conditions.
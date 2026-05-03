# GPU-Accelerated Neural Network Inference Simulator

My implementation of matrix multiplication and neural network inference. I used C++ and OpenCL to simulate the compute patterns that's used by GPU-accelerated AI. I benchmarked on my local AMD Radeon Vega 3 GPU.

---

## Why?

Every neural network forward pass comes down to matrix multiplication (GEMM) at the hardware level. This project performs that operation in three ways: naive CPU, naive GPU, and tiled GPU. It measures the performance of each, and then applies the resulting kernels to run real neural network inference on GPU hardware.

---

## Part 1: Matrix Multiplication

Three implementations of 512×512 GEMM (benchmarked against each other).

**Naive CPU** — sequential triple-nested loop (very high time complexity). Does one operation at a time.

**Naive GPU** — one GPU thread per output element, which all run in parallel. Faster due to parallelism, but every thread retreives data independently from 
slow global memory.

**Tiled GPU** — threads load 16×16 blocks of the input matrices into fast on-chip local memory before computing. Each global memory value is read once and reused 16 times across the tile. This is the same memory optimization used in GPU math libraries like rocBLAS.

| Implementation | Time    | Speedup            |
|----------------|---------|--------------------|
| Naive CPU      | 6512 ms | 1× (baseline)      |
| Naive GPU      | 1262 ms | ~5×                |
| Tiled GPU      | 49 ms   | ~130×              |

The difference in naive to tiled GPU (~26×) is a software optimization (ie. optimized memory access) but same hardware and number of threads.

---

## Part 2: XOR Neural Network

A 2-layer neural network trained in C++ using backpropagation, with GPU-accelerated ReLU inference via OpenCL.

**Architecture:** Input (2) → Hidden (8, ReLU) → Output (1, Sigmoid)

Trained on all 4 XOR input combinations for 100,000 epochs. CPU and GPU 
inference results match exactly.

| Input    | Output  | Expected |
|----------|---------|----------|
| XOR(0,0) | 0.005   | 0 ✓      |
| XOR(0,1) | 0.999   | 1 ✓      |
| XOR(1,0) | 0.999   | 1 ✓      |
| XOR(1,1) | 0.001   | 0 ✓      |

---

## Build

```bash
cd project-directory
cmake -B build -G "MinGW Makefiles"
cmake --build build
build\matmul.exe
```

**Requirements:** g++, CMake 3.10+, OpenCL SDK, AMD GPU drivers
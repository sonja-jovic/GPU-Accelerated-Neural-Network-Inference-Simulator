#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include "cpu_matmul.h"
#include "gpu_matmul.h"
#include "neural_net.h"

int main() {
    int N = 512;
    std::vector<float> A(N * N, 1.0f);
    std::vector<float> B(N * N, 2.0f);
    std::vector<float> C_cpu(N * N, 0.0f);
    std::vector<float> C_gpu_naive(N * N, 0.0f);
    std::vector<float> C_gpu_tiled(N * N, 0.0f);

    // Naive CPU
    auto start = std::chrono::high_resolution_clock::now();
    matmul_naive_cpu(A, B, C_cpu, N);
    auto end = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "Naive CPU:        " << cpu_ms << " ms" << std::endl;

    // Naive GPU
    matmul_naive_gpu(A, B, C_gpu_naive, N, "kernels/matmul_naive.cl");

    // Tiled GPU
    matmul_tiled_gpu(A, B, C_gpu_tiled, N, "kernels/matmul_tiled.cl");

    // Verify all results match
    bool naive_ok = true, tiled_ok = true;
    for (int i = 0; i < N * N; i++) {
        if (std::fabs(C_gpu_naive[i] - C_cpu[i]) > 0.01f) naive_ok = false;
        if (std::fabs(C_gpu_tiled[i] - C_cpu[i]) > 0.01f) tiled_ok = false;
    }
    std::cout << "Naive GPU correct: " << (naive_ok ? "YES" : "NO") << std::endl;
    std::cout << "Tiled GPU correct: " << (tiled_ok ? "YES" : "NO") << std::endl;

        // --- XOR Neural Network ---
    std::cout << "\n--- XOR Neural Network ---" << std::endl;

    srand(7); // fixed seed for reproducibility
    Network net = create_network(2, 8, 1);

    // XOR training data
    std::vector<std::vector<float>> X = {{0,0}, {0,1}, {1,0}, {1,1}};
    std::vector<float> y = {0.0f, 1.0f, 1.0f, 0.0f};

    // Train on CPU
    std::cout << "Training..." << std::endl;
    train_cpu(net, X, y, 100000, 0.3f);

    // CPU inference
    std::cout << "\nCPU Inference:" << std::endl;
    for (int i = 0; i < 4; i++) {
        auto out = forward_cpu(net, X[i]);
        std::cout << "XOR(" << X[i][0] << "," << X[i][1] << ") = "
                << out[0] << " (expected " << y[i] << ")" << std::endl;
    }

    // GPU inference
    std::cout << "\nGPU Inference:" << std::endl;
    for (int i = 0; i < 4; i++) {
        auto out = forward_gpu(net, X[i],
                            "kernels/matmul_naive.cl",
                            "kernels/relu.cl");
        std::cout << "XOR(" << X[i][0] << "," << X[i][1] << ") = "
                << out[0] << " (expected " << y[i] << ")" << std::endl;
    }

    return 0;
}
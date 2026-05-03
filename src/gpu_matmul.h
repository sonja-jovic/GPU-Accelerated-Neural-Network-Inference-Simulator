#pragma once
#include <vector>
#include <string>

void matmul_naive_gpu(const std::vector<float>& A,
                      const std::vector<float>& B,
                      std::vector<float>& C,
                      int N,
                      const std::string& kernel_path);

void matmul_tiled_gpu(const std::vector<float>& A,
                      const std::vector<float>& B,
                      std::vector<float>& C,
                      int N,
                      const std::string& kernel_path);
#pragma once
#include <vector>

void matmul_naive_cpu(const std::vector<float>& A,
                      const std::vector<float>& B,
                      std::vector<float>& C,
                      int N);
#pragma once
#include <vector>
#include <string>

struct Network {
    int input_size;
    int hidden_size;
    int output_size;

    std::vector<float> W1; // hidden_size x input_size
    std::vector<float> b1; // hidden_size
    std::vector<float> W2; // output_size x hidden_size
    std::vector<float> b2; // output_size
};

Network create_network(int input_size, int hidden_size, int output_size);

std::vector<float> forward_cpu(const Network& net,
                                const std::vector<float>& input);

void train_cpu(Network& net,
               const std::vector<std::vector<float>>& X,
               const std::vector<float>& y,
               int epochs,
               float lr);

std::vector<float> forward_gpu(const Network& net,
                                const std::vector<float>& input,
                                const std::string& matmul_kernel,
                                const std::string& relu_kernel);
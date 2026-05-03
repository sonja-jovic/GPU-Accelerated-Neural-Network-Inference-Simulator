#include "neural_net.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <CL/cl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>

// --- Activation functions ---
static float relu(float x) { return x > 0.0f ? x : 0.0f; }
static float relu_grad(float x) { return x > 0.0f ? 1.0f : 0.0f; }
static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// --- Network initialization with small random weights ---
Network create_network(int input_size, int hidden_size, int output_size) {
    Network net;
    net.input_size  = input_size;
    net.hidden_size = hidden_size;
    net.output_size = output_size;

    auto rand_weight = []() {
        return ((float)rand() / RAND_MAX) * 0.5f - 0.25f;
    };

    net.W1.resize(hidden_size * input_size);
    net.b1.resize(hidden_size, 0.0f);
    net.W2.resize(output_size * hidden_size);
    net.b2.resize(output_size, 0.0f);

    for (auto& w : net.W1) w = rand_weight();
    for (auto& w : net.W2) w = rand_weight();

    return net;
}

// --- CPU forward pass ---
std::vector<float> forward_cpu(const Network& net,
                                const std::vector<float>& input) {
    int H = net.hidden_size;
    int I = net.input_size;
    int O = net.output_size;

    // Hidden layer: h = ReLU(W1 * input + b1)
    std::vector<float> h(H);
    for (int i = 0; i < H; i++) {
        float sum = net.b1[i];
        for (int j = 0; j < I; j++)
            sum += net.W1[i * I + j] * input[j];
        h[i] = relu(sum);
    }

    // Output layer: out = sigmoid(W2 * h + b2)
    std::vector<float> out(O);
    for (int i = 0; i < O; i++) {
        float sum = net.b2[i];
        for (int j = 0; j < H; j++)
            sum += net.W2[i * H + j] * h[j];
        out[i] = sigmoid(sum);
    }

    return out;
}

// --- CPU training (backpropagation) ---
void train_cpu(Network& net,
               const std::vector<std::vector<float>>& X,
               const std::vector<float>& y,
               int epochs,
               float lr) {
    int H = net.hidden_size;
    int I = net.input_size;
    int O = net.output_size;
    int N = X.size();

    for (int epoch = 0; epoch < epochs; epoch++) {
        float total_loss = 0.0f;

        for (int n = 0; n < N; n++) {
            // --- Forward pass ---
            std::vector<float> h_pre(H), h(H);
            for (int i = 0; i < H; i++) {
                float sum = net.b1[i];
                for (int j = 0; j < I; j++)
                    sum += net.W1[i * I + j] * X[n][j];
                h_pre[i] = sum;
                h[i] = relu(sum);
            }

            std::vector<float> out(O);
            for (int i = 0; i < O; i++) {
                float sum = net.b2[i];
                for (int j = 0; j < H; j++)
                    sum += net.W2[i * H + j] * h[j];
                out[i] = sigmoid(sum);
            }

            // --- Loss (MSE) ---
            float loss = 0.5f * (out[0] - y[n]) * (out[0] - y[n]);
            total_loss += loss;

            // --- Backprop ---
            // Output layer gradients
            float d_out = (out[0] - y[n]) * out[0] * (1.0f - out[0]);

            std::vector<float> d_W2(O * H);
            for (int j = 0; j < H; j++)
                d_W2[j] = d_out * h[j];
            float d_b2 = d_out;

            // Hidden layer gradients
            std::vector<float> d_h(H);
            for (int j = 0; j < H; j++)
                d_h[j] = d_out * net.W2[j] * relu_grad(h_pre[j]);

            std::vector<float> d_W1(H * I);
            for (int i = 0; i < H; i++)
                for (int j = 0; j < I; j++)
                    d_W1[i * I + j] = d_h[i] * X[n][j];

            // --- Update weights ---
            for (int j = 0; j < H; j++)
                net.W2[j] -= lr * d_W2[j];
            net.b2[0] -= lr * d_b2;

            for (int i = 0; i < H * I; i++)
                net.W1[i] -= lr * d_W1[i];
            for (int i = 0; i < H; i++)
                net.b1[i] -= lr * d_h[i];
        }

        if (epoch % 1000 == 0)
            std::cout << "Epoch " << epoch
                      << " loss: " << total_loss / N << std::endl;
    }
}

// --- GPU forward pass ---
static std::string load_file(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) throw std::runtime_error("Cannot open: " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::vector<float> forward_gpu(const Network& net,
                                const std::vector<float>& input,
                                const std::string& matmul_kernel,
                                const std::string& relu_kernel) {
    cl_platform_id platform;
    cl_device_id device;
    clGetPlatformIDs(1, &platform, nullptr);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);

    cl_context ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, nullptr);
    cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue queue = clCreateCommandQueueWithProperties(ctx, device, props, nullptr);

    // Build matmul kernel
    std::string matmul_src = load_file(matmul_kernel);
    const char* matmul_ptr = matmul_src.c_str();
    size_t matmul_len = matmul_src.size();
    cl_program matmul_prog = clCreateProgramWithSource(ctx, 1, &matmul_ptr, &matmul_len, nullptr);
    clBuildProgram(matmul_prog, 1, &device, nullptr, nullptr, nullptr);
    cl_kernel matmul_k = clCreateKernel(matmul_prog, "matmul_naive", nullptr);

    // Build relu kernel
    std::string relu_src = load_file(relu_kernel);
    const char* relu_ptr = relu_src.c_str();
    size_t relu_len = relu_src.size();
    cl_program relu_prog = clCreateProgramWithSource(ctx, 1, &relu_ptr, &relu_len, nullptr);
    clBuildProgram(relu_prog, 1, &device, nullptr, nullptr, nullptr);
    cl_kernel relu_k = clCreateKernel(relu_prog, "relu_activate", nullptr);

    int H = net.hidden_size;
    int I = net.input_size;
    int O = net.output_size;

    // --- Layer 1: h_pre = W1 * input (treat as 1-column matrix) ---
    // W1 is H x I, input is I x 1, result is H x 1
    // We pad to use matmul_naive with N=H (square-ish — use simple dot for small nets)
    // For XOR these are tiny so we use a simple approach: H x I * I x 1

    std::vector<float> h_pre(H, 0.0f);
    // CPU matmul for tiny layer (GPU transfer overhead not worth it for 4x2)
    for (int i = 0; i < H; i++) {
        float sum = net.b1[i];
        for (int j = 0; j < I; j++)
            sum += net.W1[i * I + j] * input[j];
        h_pre[i] = sum;
    }

    // --- ReLU on GPU ---
    cl_mem buf_h = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   H * sizeof(float), h_pre.data(), nullptr);
    clSetKernelArg(relu_k, 0, sizeof(cl_mem), &buf_h);
    int h_size = H;
    clSetKernelArg(relu_k, 1, sizeof(int), &h_size);

    size_t global_relu = H;
    cl_event relu_event;
    clEnqueueNDRangeKernel(queue, relu_k, 1, nullptr, &global_relu, nullptr,
                            0, nullptr, &relu_event);
    clWaitForEvents(1, &relu_event);

    std::vector<float> h(H);
    clEnqueueReadBuffer(queue, buf_h, CL_TRUE, 0, H * sizeof(float), h.data(),
                        0, nullptr, nullptr);

    // Get ReLU timing
    cl_ulong t0, t1;
    clGetEventProfilingInfo(relu_event, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
    clGetEventProfilingInfo(relu_event, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr);
    std::cout << "GPU ReLU time: " << (t1 - t0) / 1e6 << " ms" << std::endl;

    // --- Layer 2: out = sigmoid(W2 * h + b2) on CPU (1x4 * 4x1) ---
    std::vector<float> out(O);
    for (int i = 0; i < O; i++) {
        float sum = net.b2[i];
        for (int j = 0; j < H; j++)
            sum += net.W2[i * H + j] * h[j];
        out[i] = sigmoid(sum);
    }

    clReleaseMemObject(buf_h);
    clReleaseKernel(matmul_k);
    clReleaseKernel(relu_k);
    clReleaseProgram(matmul_prog);
    clReleaseProgram(relu_prog);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);

    return out;
}
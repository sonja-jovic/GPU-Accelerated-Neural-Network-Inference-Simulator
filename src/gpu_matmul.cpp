#include "gpu_matmul.h"
#include <CL/cl.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <stdexcept>

static std::string load_kernel(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) throw std::runtime_error("Cannot open kernel: " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void matmul_naive_gpu(const std::vector<float>& A,
                      const std::vector<float>& B,
                      std::vector<float>& C,
                      int N,
                      const std::string& kernel_path) {
    cl_platform_id platform;
    cl_device_id device;
    clGetPlatformIDs(1, &platform, nullptr);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);

    // Print device name so we can confirm it picks up the AMD GPU
    char device_name[128];
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(device_name), device_name, nullptr);
    std::cout << "GPU device: " << device_name << std::endl;

    cl_context ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, nullptr);
    // cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};

    cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue queue = clCreateCommandQueueWithProperties(ctx, device, props, nullptr);

    std::string src = load_kernel(kernel_path);
    const char* src_ptr = src.c_str();
    size_t src_len = src.size();
    cl_program program = clCreateProgramWithSource(ctx, 1, &src_ptr, &src_len, nullptr);

    if (clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr) != CL_SUCCESS) {
        char log[4096];
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
        throw std::runtime_error(std::string("Kernel build failed:\n") + log);
    }

    cl_kernel kernel = clCreateKernel(program, "matmul_naive", nullptr);

    size_t bytes = N * N * sizeof(float);
    cl_mem bufA = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, (void*)A.data(), nullptr);
    cl_mem bufB = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, (void*)B.data(), nullptr);
    cl_mem bufC = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, nullptr, nullptr);

    clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufA);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufB);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &bufC);
    clSetKernelArg(kernel, 3, sizeof(int), &N);

    size_t global[2] = {(size_t)N, (size_t)N};

    cl_event event;
    clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, nullptr, 0, nullptr, &event);
    clWaitForEvents(1, &event);

    // Get GPU-side execution time
    cl_ulong t_start, t_end;
    clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(t_start), &t_start, nullptr);
    clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(t_end), &t_end, nullptr);
    double ms = (t_end - t_start) / 1e6;
    std::cout << "Naive GPU kernel time: " << ms << " ms" << std::endl;

    clEnqueueReadBuffer(queue, bufC, CL_TRUE, 0, bytes, C.data(), 0, nullptr, nullptr);

    clReleaseMemObject(bufA);
    clReleaseMemObject(bufB);
    clReleaseMemObject(bufC);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);
}

void matmul_tiled_gpu(const std::vector<float>& A,
                      const std::vector<float>& B,
                      std::vector<float>& C,
                      int N,
                      const std::string& kernel_path) {
    cl_platform_id platform;
    cl_device_id device;
    clGetPlatformIDs(1, &platform, nullptr);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);

    cl_context ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, nullptr);
    cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue queue = clCreateCommandQueueWithProperties(ctx, device, props, nullptr);

    std::string src = load_kernel(kernel_path);
    const char* src_ptr = src.c_str();
    size_t src_len = src.size();
    cl_program program = clCreateProgramWithSource(ctx, 1, &src_ptr, &src_len, nullptr);

    if (clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr) != CL_SUCCESS) {
        char log[4096];
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
        throw std::runtime_error(std::string("Kernel build failed:\n") + log);
    }

    cl_kernel kernel = clCreateKernel(program, "matmul_tiled", nullptr);

    size_t bytes = N * N * sizeof(float);
    cl_mem bufA = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, (void*)A.data(), nullptr);
    cl_mem bufB = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, (void*)B.data(), nullptr);
    cl_mem bufC = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, nullptr, nullptr);

    clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufA);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufB);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &bufC);
    clSetKernelArg(kernel, 3, sizeof(int), &N);

    size_t global[2] = {(size_t)N, (size_t)N};
    size_t local[2]  = {16, 16};

    cl_event event;
    clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr, &event);
    clWaitForEvents(1, &event);

    cl_ulong t_start, t_end;
    clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(t_start), &t_start, nullptr);
    clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(t_end), &t_end, nullptr);
    double ms = (t_end - t_start) / 1e6;
    std::cout << "Tiled GPU kernel time: " << ms << " ms" << std::endl;

    clEnqueueReadBuffer(queue, bufC, CL_TRUE, 0, bytes, C.data(), 0, nullptr, nullptr);

    clReleaseMemObject(bufA);
    clReleaseMemObject(bufB);
    clReleaseMemObject(bufC);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);
}
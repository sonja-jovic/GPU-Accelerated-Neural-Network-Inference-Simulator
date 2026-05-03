cmake_minimum_required(VERSION 3.10)
project(matmul)

set(CMAKE_CXX_STANDARD 17)

set(OPENCL_INCLUDE "C:/opencl-sdk/include")
set(OPENCL_LIB "C:/opencl-sdk/lib/OpenCL.lib")

add_executable(matmul src/main.cpp src/cpu_matmul.cpp src/gpu_matmul.cpp src/neural_net.cpp)

target_include_directories(matmul PRIVATE ${OPENCL_INCLUDE})
target_link_libraries(matmul PRIVATE ${OPENCL_LIB})
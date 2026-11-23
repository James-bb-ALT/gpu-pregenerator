cmake_minimum_required(VERSION 3.20)
project(gpu_pregen_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)

find_package(JNI REQUIRED)

add_library(gpu_pregen_cuda SHARED
    terrain_density.cu
    gpu_pregen_cuda_jni.cpp
)

target_include_directories(gpu_pregen_cuda PRIVATE ${JNI_INCLUDE_DIRS})
set_target_properties(gpu_pregen_cuda PROPERTIES
    OUTPUT_NAME "gpu_pregen_cuda"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../src/main/resources/natives/windows/x86_64"
)

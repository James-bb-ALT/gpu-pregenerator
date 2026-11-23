cmake_minimum_required(VERSION 3.24)
project(cuda_worldgen LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(JNI REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_library(cuda_worldgen SHARED
    src/cuda_driver_backend.cpp
    src/cuda_batch.cu
)

target_include_directories(cuda_worldgen PRIVATE
    ${JNI_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(cuda_worldgen PRIVATE CUDA::cudart)
target_compile_options(cuda_worldgen PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>
)
set_target_properties(cuda_worldgen PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../src/main/resources/natives/windows/x86_64"
)

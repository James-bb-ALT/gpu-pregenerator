#pragma once

#include <cstdint>

constexpr uint32_t CUDA_WORLDGEN_MAGIC = 0x43554441u; // "CUDA"
constexpr uint32_t CUDA_WORLDGEN_ABI_VERSION = 1u;

constexpr uint32_t OP_MODE_SMOKE_SAMPLE = 1u;
constexpr uint32_t OP_MODE_IR_DENSITY = 2u;

#pragma pack(push, 1)
struct SamplePoint {
    int32_t x;
    int32_t y;
    int32_t z;
};

struct BatchInputHeader {
    uint32_t magic;
    uint32_t abiVersion;
    uint32_t opMode;
    uint32_t workItems;
};

struct BatchOutputHeader {
    uint32_t magic;
    uint32_t abiVersion;
    int32_t status;
    uint32_t workItems;
    uint64_t gpuNanoseconds;
};
#pragma pack(pop)

static_assert(sizeof(SamplePoint) == 12, "SamplePoint must be 12 bytes");
static_assert(sizeof(BatchInputHeader) == 16, "BatchInputHeader must be 16 bytes");
static_assert(sizeof(BatchOutputHeader) == 24, "BatchOutputHeader must be 24 bytes");

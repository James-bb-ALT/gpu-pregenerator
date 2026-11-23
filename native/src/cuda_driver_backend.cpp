#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <jni.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "../include/abi.h"

namespace {

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;
using CUdeviceptr = uint64_t;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr CUresult CUDA_ERROR_NOT_READY = 600;
constexpr unsigned int CU_STREAM_NON_BLOCKING = 0x1;
constexpr unsigned int CU_MEMHOSTALLOC_PORTABLE = 0x1;
constexpr unsigned int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr unsigned int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

struct CudaDriverApi {
    HMODULE dll = nullptr;
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceTotalMem_v2)(size_t*, CUdevice) = nullptr;
    CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuCtxDestroy_v2)(CUcontext) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventDestroy_v2)(CUevent) = nullptr;
    CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (*cuEventQuery)(CUevent) = nullptr;
    CUresult (*cuEventSynchronize)(CUevent) = nullptr;
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    CUresult (*cuLaunchKernel)(
        CUfunction, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**
    ) = nullptr;

    bool load() {
        if (dll) return true;
        dll = LoadLibraryA("nvcuda.dll");
        if (!dll) return false;
        auto sym = [&](auto& fn, const char* name) -> bool {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(GetProcAddress(dll, name));
            return fn != nullptr;
        };
        return sym(cuInit, "cuInit")
            && sym(cuDeviceGetCount, "cuDeviceGetCount")
            && sym(cuDeviceGet, "cuDeviceGet")
            && sym(cuDeviceGetName, "cuDeviceGetName")
            && sym(cuDeviceGetAttribute, "cuDeviceGetAttribute")
            && sym(cuDeviceTotalMem_v2, "cuDeviceTotalMem_v2")
            && sym(cuCtxCreate_v2, "cuCtxCreate_v2")
            && sym(cuCtxDestroy_v2, "cuCtxDestroy_v2")
            && sym(cuCtxSetCurrent, "cuCtxSetCurrent")
            && sym(cuModuleLoadDataEx, "cuModuleLoadDataEx")
            && sym(cuModuleUnload, "cuModuleUnload")
            && sym(cuModuleGetFunction, "cuModuleGetFunction")
            && sym(cuMemAlloc_v2, "cuMemAlloc_v2")
            && sym(cuMemFree_v2, "cuMemFree_v2")
            && sym(cuMemHostAlloc, "cuMemHostAlloc")
            && sym(cuMemFreeHost, "cuMemFreeHost")
            && sym(cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync_v2")
            && sym(cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync_v2")
            && sym(cuStreamCreate, "cuStreamCreate")
            && sym(cuStreamDestroy_v2, "cuStreamDestroy_v2")
            && sym(cuStreamSynchronize, "cuStreamSynchronize")
            && sym(cuEventCreate, "cuEventCreate")
            && sym(cuEventDestroy_v2, "cuEventDestroy_v2")
            && sym(cuEventRecord, "cuEventRecord")
            && sym(cuEventQuery, "cuEventQuery")
            && sym(cuEventSynchronize, "cuEventSynchronize")
            && sym(cuEventElapsedTime, "cuEventElapsedTime")
            && sym(cuLaunchKernel, "cuLaunchKernel");
    }
};

// PTX 7.5 (sm_86) smoke-test kernel:
// output[i] = (double)p.x * 0.125 + (double)p.y * 0.25 - (double)p.z * 0.0625
static const char* SMOKE_PTX = R"PTX(
.version 7.5
.target sm_86
.address_size 64

.visible .entry evaluateSamplesKernel(
    .param .u64 param_input,
    .param .u64 param_output,
    .param .u32 param_count
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<10>;
    .reg .f64 %fd<8>;

    ld.param.u64 %rd1, [param_input];
    ld.param.u64 %rd2, [param_output];
    ld.param.u32 %r1, [param_count];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;

    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    cvt.u64.u32 %rd3, %r5;
    mul.lo.u64 %rd4, %rd3, 12;
    add.u64 %rd5, %rd1, %rd4;

    ld.global.s32 %r6, [%rd5+0];
    ld.global.s32 %r7, [%rd5+4];
    ld.global.s32 %r2, [%rd5+8];

    cvt.rn.f64.s32 %fd1, %r6;
    cvt.rn.f64.s32 %fd2, %r7;
    cvt.rn.f64.s32 %fd3, %r2;

    mul.rn.f64 %fd4, %fd1, 0d3FC0000000000000; // 0.125
    mul.rn.f64 %fd5, %fd2, 0d3FD0000000000000; // 0.25
    add.rn.f64 %fd6, %fd4, %fd5;
    mul.rn.f64 %fd7, %fd3, 0d3FB0000000000000; // 0.0625
    sub.rn.f64 %fd6, %fd6, %fd7;

    mul.lo.u64 %rd6, %rd3, 8;
    add.u64 %rd7, %rd2, %rd6;
    st.global.f64 [%rd7], %fd6;

DONE:
    ret;
}

.visible .entry evalIrDensityKernel(
    .param .u32 param_chunkCount,
    .param .u32 param_instCount,
    .param .s32 param_minY,
    .param .s32 param_cellH,
    .param .u32 param_cellCountY,
    .param .u64 param_opcodes,
    .param .u64 param_operands,
    .param .u64 param_constants,
    .param .u64 param_gradYBounds,
    .param .u64 param_gradValues,
    .param .u64 param_clampBounds,
    .param .u64 param_outDensities
)
{
    .local .f64 l_stack[32];
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<4>;
    .reg .f64 %fd<10>;

    ld.param.u32 %r1, [param_chunkCount];
    ld.param.u32 %r2, [param_instCount];
    ld.param.s32 %r3, [param_minY];
    ld.param.s32 %r4, [param_cellH];
    ld.param.u32 %r5, [param_cellCountY];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ntid.x;
    mov.u32 %r8, %tid.x;
    mad.lo.u32 %r9, %r6, %r7, %r8; // gid

    mul.lo.u32 %r10, %r5, 25;       // pointsPerChunk
    mul.lo.u32 %r11, %r1, %r10;     // totalPoints
    setp.ge.u32 %p1, %r9, %r11;
    @%p1 bra IR_EXIT;

    div.u32 %r12, %r9, %r10;        // chunkIdx
    mul.lo.u32 %r13, %r12, %r10;
    sub.u32 %r14, %r9, %r13;        // localIdx
    rem.u32 %r15, %r14, %r5;        // cellY
    mad.lo.s32 %r16, %r15, %r4, %r3; // blockY = minY + cellY * cellH

    ld.param.u64 %rd1, [param_opcodes];
    ld.param.u64 %rd2, [param_operands];
    ld.param.u64 %rd3, [param_constants];
    ld.param.u64 %rd4, [param_gradYBounds];
    ld.param.u64 %rd5, [param_gradValues];
    ld.param.u64 %rd6, [param_clampBounds];
    ld.param.u64 %rd7, [param_outDensities];

    mov.u32 %r17, 0; // sp = 0
    mov.u32 %r18, 0; // i = 0

IR_LOOP:
    setp.ge.u32 %p1, %r18, %r2;
    @%p1 bra IR_STORE;

    cvt.u64.u32 %rd8, %r18;
    shl.b64 %rd9, %rd8, 2;
    add.u64 %rd10, %rd1, %rd9;
    ld.global.s32 %r19, [%rd10]; // op
    add.u64 %rd11, %rd2, %rd9;
    ld.global.s32 %r12, [%rd11]; // arg

    // OP_PUSH_CONST = 1
    setp.eq.s32 %p2, %r19, 1;
    @%p2 bra OP_1;
    // OP_PUSH_Y_GRADIENT = 2
    setp.eq.s32 %p2, %r19, 2;
    @%p2 bra OP_2;
    // OP_ADD = 3
    setp.eq.s32 %p2, %r19, 3;
    @%p2 bra OP_3;
    // OP_MUL = 4
    setp.eq.s32 %p2, %r19, 4;
    @%p2 bra OP_4;
    // OP_MIN = 5
    setp.eq.s32 %p2, %r19, 5;
    @%p2 bra OP_5;
    // OP_MAX = 6
    setp.eq.s32 %p2, %r19, 6;
    @%p2 bra OP_6;
    // OP_ABS = 7
    setp.eq.s32 %p2, %r19, 7;
    @%p2 bra OP_7;
    // OP_SQUARE = 8
    setp.eq.s32 %p2, %r19, 8;
    @%p2 bra OP_8;
    // OP_CUBE = 9
    setp.eq.s32 %p2, %r19, 9;
    @%p2 bra OP_9;
    // OP_HALF_NEGATIVE = 10
    setp.eq.s32 %p2, %r19, 10;
    @%p2 bra OP_10;
    // OP_QUARTER_NEGATIVE = 11
    setp.eq.s32 %p2, %r19, 11;
    @%p2 bra OP_11;
    // OP_SQUEEZE = 12
    setp.eq.s32 %p2, %r19, 12;
    @%p2 bra OP_12;
    // OP_CLAMP = 13
    setp.eq.s32 %p2, %r19, 13;
    @%p2 bra OP_13;
    // OP_BLEND_ALPHA = 14
    setp.eq.s32 %p2, %r19, 14;
    @%p2 bra OP_14;
    // default / OP_BLEND_OFFSET = 15
    mov.f64 %fd1, 0d0000000000000000;
    bra PUSH_FD1;

OP_1:
    cvt.s64.s32 %rd12, %r12;
    shl.b64 %rd12, %rd12, 3;
    add.u64 %rd13, %rd3, %rd12;
    ld.global.f64 %fd1, [%rd13];
    bra PUSH_FD1;

OP_2:
    shl.b32 %r13, %r12, 1;
    cvt.s64.s32 %rd12, %r13;
    shl.b64 %rd13, %rd12, 2;
    add.u64 %rd14, %rd4, %rd13;
    ld.global.s32 %r14, [%rd14+0]; // fromY
    ld.global.s32 %r15, [%rd14+4]; // toY
    shl.b64 %rd15, %rd12, 3;
    add.u64 %rd16, %rd5, %rd15;
    ld.global.f64 %fd2, [%rd16+0]; // fromVal
    ld.global.f64 %fd3, [%rd16+8]; // toVal
    setp.le.s32 %p3, %r16, %r14;
    @%p3 mov.f64 %fd1, %fd2;
    @%p3 bra PUSH_FD1;
    setp.ge.s32 %p4, %r16, %r15;
    @%p4 mov.f64 %fd1, %fd3;
    @%p4 bra PUSH_FD1;
    sub.s32 %r14, %r16, %r14;
    sub.s32 %r15, %r15, %r14;
    // recompute toY - fromY safely:
    ld.global.s32 %r14, [%rd14+0];
    ld.global.s32 %r15, [%rd14+4];
    sub.s32 %r13, %r16, %r14;
    sub.s32 %r14, %r15, %r14;
    cvt.rn.f64.s32 %fd4, %r13;
    cvt.rn.f64.s32 %fd5, %r14;
    div.rn.f64 %fd6, %fd4, %fd5;
    sub.rn.f64 %fd7, %fd3, %fd2;
    mul.rn.f64 %fd8, %fd6, %fd7;
    add.rn.f64 %fd1, %fd2, %fd8;
    bra PUSH_FD1;

OP_3:
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17;
    shl.b64 %rd12, %rd12, 3;
    mov.u64 %rd20, l_stack;
    add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd2, [%rd20];
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd3, [%rd21];
    add.rn.f64 %fd1, %fd3, %fd2;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_4:
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17;
    shl.b64 %rd12, %rd12, 3;
    mov.u64 %rd20, l_stack;
    add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd2, [%rd20];
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd3, [%rd21];
    mul.rn.f64 %fd1, %fd3, %fd2;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_5:
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17;
    shl.b64 %rd12, %rd12, 3;
    mov.u64 %rd20, l_stack;
    add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd2, [%rd20];
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd3, [%rd21];
    min.f64 %fd1, %fd3, %fd2;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_6:
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17;
    shl.b64 %rd12, %rd12, 3;
    mov.u64 %rd20, l_stack;
    add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd2, [%rd20];
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd3, [%rd21];
    max.f64 %fd1, %fd3, %fd2;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_7:
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd2, [%rd21];
    abs.f64 %fd1, %fd2;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_8:
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd2, [%rd21];
    mul.rn.f64 %fd1, %fd2, %fd2;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_9:
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd2, [%rd21];
    mul.rn.f64 %fd3, %fd2, %fd2;
    mul.rn.f64 %fd1, %fd3, %fd2;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_10:
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd2, [%rd21];
    mov.f64 %fd3, 0d0000000000000000;
    setp.gt.f64 %p3, %fd2, %fd3;
    mul.rn.f64 %fd4, %fd2, 0d3FE0000000000000; // 0.5
    selp.f64 %fd1, %fd2, %fd4, %p3;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_11:
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd2, [%rd21];
    mov.f64 %fd3, 0d0000000000000000;
    setp.gt.f64 %p3, %fd2, %fd3;
    mul.rn.f64 %fd4, %fd2, 0d3FD0000000000000; // 0.25
    selp.f64 %fd1, %fd2, %fd4, %p3;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_12:
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd2, [%rd21];
    max.f64 %fd2, %fd2, 0dBFF0000000000000; // -1.0
    min.f64 %fd2, %fd2, 0d3FF0000000000000; // 1.0
    mul.rn.f64 %fd3, %fd2, 0d3FE0000000000000; // v / 2.0
    mul.rn.f64 %fd4, %fd2, %fd2;
    mul.rn.f64 %fd4, %fd4, %fd2;
    div.rn.f64 %fd5, %fd4, 0d4038000000000000; // v^3 / 24.0
    sub.rn.f64 %fd1, %fd3, %fd5;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_13:
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd2, [%rd21];
    shl.b32 %r14, %r12, 1;
    cvt.s64.s32 %rd14, %r14;
    shl.b64 %rd14, %rd14, 3;
    add.u64 %rd15, %rd6, %rd14;
    ld.global.f64 %fd3, [%rd15+0];
    ld.global.f64 %fd4, [%rd15+8];
    max.f64 %fd2, %fd2, %fd3;
    min.f64 %fd1, %fd2, %fd4;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;

OP_14:
    mov.f64 %fd1, 0d3FF0000000000000; // 1.0
    bra PUSH_FD1;

PUSH_FD1:
    cvt.u64.u32 %rd12, %r17;
    shl.b64 %rd12, %rd12, 3;
    mov.u64 %rd20, l_stack;
    add.u64 %rd20, %rd20, %rd12;
    st.local.f64 [%rd20], %fd1;
    add.u32 %r17, %r17, 1;

IR_NEXT:
    add.u32 %r18, %r18, 1;
    bra IR_LOOP;

IR_STORE:
    ld.local.f64 %fd1, [l_stack+0];
    cvt.rn.f32.f64 %f1, %fd1;
    cvt.u64.u32 %rd12, %r9;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd7, %rd12;
    st.global.f32 [%rd13], %f1;

IR_EXIT:
    ret;
}
)PTX";

struct BatchSlot {
    CUstream stream = nullptr;
    CUevent startEvent = nullptr;
    CUevent doneEvent = nullptr;
    void* pinnedInput = nullptr;
    void* pinnedOutput = nullptr;
    CUdeviceptr deviceInput = 0;
    CUdeviceptr deviceOutput = 0;
    size_t inputCapacityBytes = 0;
    size_t outputCapacityBytes = 0;

    bool inUse = false;
    bool cancelled = false;
    uint64_t ticket = 0;
    uint32_t workItems = 0;
};

struct CudaWorldgenContext {
    CudaDriverApi api;
    CUdevice device = 0;
    CUcontext cuCtx = nullptr;
    CUmodule module = nullptr;
    CUfunction smokeKernel = nullptr;
    CUfunction irKernel = nullptr;

    std::string gpuName;
    int computeMajor = 0;
    int computeMinor = 0;
    size_t totalVramBytes = 0;
    size_t maxGpuBytes = 512ull * 1024ull * 1024ull;

    std::mutex mtx;
    std::vector<BatchSlot> slots;
    uint64_t nextTicket = 1;
};

bool ensureSlotCapacity(CudaWorldgenContext* ctx, BatchSlot& slot, size_t inBytes, size_t outBytes) {
    if (inBytes > slot.inputCapacityBytes) {
        if (slot.pinnedInput) ctx->api.cuMemFreeHost(slot.pinnedInput);
        if (slot.deviceInput) ctx->api.cuMemFree_v2(slot.deviceInput);
        slot.pinnedInput = nullptr;
        slot.deviceInput = 0;
        if (ctx->api.cuMemHostAlloc(&slot.pinnedInput, inBytes, CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) return false;
        if (ctx->api.cuMemAlloc_v2(&slot.deviceInput, inBytes) != CUDA_SUCCESS) return false;
        slot.inputCapacityBytes = inBytes;
    }
    if (outBytes > slot.outputCapacityBytes) {
        if (slot.pinnedOutput) ctx->api.cuMemFreeHost(slot.pinnedOutput);
        if (slot.deviceOutput) ctx->api.cuMemFree_v2(slot.deviceOutput);
        slot.pinnedOutput = nullptr;
        slot.deviceOutput = 0;
        if (ctx->api.cuMemHostAlloc(&slot.pinnedOutput, outBytes, CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) return false;
        if (ctx->api.cuMemAlloc_v2(&slot.deviceOutput, outBytes) != CUDA_SUCCESS) return false;
        slot.outputCapacityBytes = outBytes;
    }
    return true;
}

BatchSlot* findSlotByTicket(CudaWorldgenContext* ctx, uint64_t ticket) {
    for (auto& s : ctx->slots) {
        if (s.inUse && s.ticket == ticket) return &s;
    }
    return nullptr;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_createContext(
    JNIEnv*, jclass, jint deviceId, jlong maxGpuBytes
) {
    auto* ctx = new CudaWorldgenContext();
    if (!ctx->api.load()) {
        delete ctx;
        return 0;
    }
    if (ctx->api.cuInit(0) != CUDA_SUCCESS) {
        delete ctx;
        return 0;
    }
    int count = 0;
    if (ctx->api.cuDeviceGetCount(&count) != CUDA_SUCCESS || deviceId < 0 || deviceId >= count) {
        delete ctx;
        return 0;
    }
    if (ctx->api.cuDeviceGet(&ctx->device, deviceId) != CUDA_SUCCESS) {
        delete ctx;
        return 0;
    }
    char nameBuf[256] = {};
    ctx->api.cuDeviceGetName(nameBuf, sizeof(nameBuf), ctx->device);
    ctx->gpuName = nameBuf;
    ctx->api.cuDeviceGetAttribute(&ctx->computeMajor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ctx->device);
    ctx->api.cuDeviceGetAttribute(&ctx->computeMinor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ctx->device);
    ctx->api.cuDeviceTotalMem_v2(&ctx->totalVramBytes, ctx->device);
    if (maxGpuBytes > 0) {
        ctx->maxGpuBytes = static_cast<size_t>(maxGpuBytes);
    }

    if (ctx->api.cuCtxCreate_v2(&ctx->cuCtx, 0, ctx->device) != CUDA_SUCCESS) {
        delete ctx;
        return 0;
    }
    char jitErr[4096] = {};
    int jitOpts[] = { 5 /* CU_JIT_ERROR_LOG_BUFFER */, 6 /* CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES */ };
    void* jitVals[] = { jitErr, reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(jitErr))) };
    CUresult modRes = ctx->api.cuModuleLoadDataEx(&ctx->module, SMOKE_PTX, 2, jitOpts, jitVals);
    if (modRes != CUDA_SUCCESS) {
        fprintf(stderr, "[cuda_worldgen] cuModuleLoadDataEx failed (%d): %s\n", modRes, jitErr);
        fflush(stderr);
        ctx->api.cuCtxDestroy_v2(ctx->cuCtx);
        delete ctx;
        return 0;
    }
    if (ctx->api.cuModuleGetFunction(&ctx->smokeKernel, ctx->module, "evaluateSamplesKernel") != CUDA_SUCCESS
        || ctx->api.cuModuleGetFunction(&ctx->irKernel, ctx->module, "evalIrDensityKernel") != CUDA_SUCCESS) {
        ctx->api.cuModuleUnload(ctx->module);
        ctx->api.cuCtxDestroy_v2(ctx->cuCtx);
        delete ctx;
        return 0;
    }

    constexpr int SLOT_COUNT = 3;
    ctx->slots.resize(SLOT_COUNT);
    for (auto& slot : ctx->slots) {
        ctx->api.cuStreamCreate(&slot.stream, CU_STREAM_NON_BLOCKING);
        ctx->api.cuEventCreate(&slot.startEvent, 0);
        ctx->api.cuEventCreate(&slot.doneEvent, 0);
        ensureSlotCapacity(ctx, slot, 65536 * sizeof(SamplePoint), 65536 * sizeof(double));
    }

    return reinterpret_cast<jlong>(ctx);
}

JNIEXPORT jstring JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_getGpuName(
    JNIEnv* env, jclass, jlong handle
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    if (!ctx) return env->NewStringUTF("Unknown");
    return env->NewStringUTF(ctx->gpuName.c_str());
}

JNIEXPORT jint JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_getComputeMajor(
    JNIEnv*, jclass, jlong handle
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    return ctx ? ctx->computeMajor : 0;
}

JNIEXPORT jint JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_getComputeMinor(
    JNIEnv*, jclass, jlong handle
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    return ctx ? ctx->computeMinor : 0;
}

JNIEXPORT jlong JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_getTotalVramBytes(
    JNIEnv*, jclass, jlong handle
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    return ctx ? static_cast<jlong>(ctx->totalVramBytes) : 0;
}

JNIEXPORT jlong JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_submit(
    JNIEnv* env, jclass, jlong handle, jobject inputDirect, jint workItems
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    if (!ctx || !inputDirect || workItems <= 0) return -1;

    auto* rawIn = static_cast<const uint8_t*>(env->GetDirectBufferAddress(inputDirect));
    jlong cap = env->GetDirectBufferCapacity(inputDirect);
    size_t expectedBytes = sizeof(BatchInputHeader) + static_cast<size_t>(workItems) * sizeof(SamplePoint);
    if (!rawIn || cap < static_cast<jlong>(expectedBytes)) return -2;

    BatchInputHeader hdr{};
    std::memcpy(&hdr, rawIn, sizeof(BatchInputHeader));
    if (hdr.magic != CUDA_WORLDGEN_MAGIC || hdr.abiVersion != CUDA_WORLDGEN_ABI_VERSION || hdr.workItems != static_cast<uint32_t>(workItems)) {
        return -3;
    }

    std::lock_guard<std::mutex> lock(ctx->mtx);
    ctx->api.cuCtxSetCurrent(ctx->cuCtx);

    BatchSlot* freeSlot = nullptr;
    for (auto& s : ctx->slots) {
        if (!s.inUse) {
            freeSlot = &s;
            break;
        }
    }
    if (!freeSlot) return 0; // Backpressure: all slots busy

    size_t inPayloadBytes = static_cast<size_t>(workItems) * sizeof(SamplePoint);
    size_t outPayloadBytes = static_cast<size_t>(workItems) * sizeof(double);
    if (!ensureSlotCapacity(ctx, *freeSlot, inPayloadBytes, outPayloadBytes)) {
        return -4;
    }

    std::memcpy(freeSlot->pinnedInput, rawIn + sizeof(BatchInputHeader), inPayloadBytes);

    freeSlot->inUse = true;
    freeSlot->cancelled = false;
    freeSlot->workItems = static_cast<uint32_t>(workItems);
    freeSlot->ticket = ctx->nextTicket++;

    ctx->api.cuEventRecord(freeSlot->startEvent, freeSlot->stream);
    ctx->api.cuMemcpyHtoDAsync_v2(freeSlot->deviceInput, freeSlot->pinnedInput, inPayloadBytes, freeSlot->stream);

    uint32_t countU32 = freeSlot->workItems;
    void* kernelArgs[] = { &freeSlot->deviceInput, &freeSlot->deviceOutput, &countU32 };
    unsigned int threads = 256;
    unsigned int blocks = (countU32 + threads - 1) / threads;
    CUresult launchRes = ctx->api.cuLaunchKernel(
        ctx->smokeKernel, blocks, 1, 1, threads, 1, 1, 0, freeSlot->stream, kernelArgs, nullptr
    );
    if (launchRes != CUDA_SUCCESS) {
        freeSlot->inUse = false;
        return -5;
    }

    ctx->api.cuMemcpyDtoHAsync_v2(freeSlot->pinnedOutput, freeSlot->deviceOutput, outPayloadBytes, freeSlot->stream);
    ctx->api.cuEventRecord(freeSlot->doneEvent, freeSlot->stream);

    return static_cast<jlong>(freeSlot->ticket);
}

JNIEXPORT jboolean JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_isDone(
    JNIEnv*, jclass, jlong handle, jlong ticket
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    if (!ctx || ticket <= 0) return JNI_FALSE;

    std::lock_guard<std::mutex> lock(ctx->mtx);
    BatchSlot* slot = findSlotByTicket(ctx, static_cast<uint64_t>(ticket));
    if (!slot) return JNI_FALSE;

    ctx->api.cuCtxSetCurrent(ctx->cuCtx);
    CUresult q = ctx->api.cuEventQuery(slot->doneEvent);
    return (q == CUDA_SUCCESS) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_collect(
    JNIEnv* env, jclass, jlong handle, jlong ticket, jobject outputDirect
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    if (!ctx || ticket <= 0 || !outputDirect) return -1;

    auto* rawOut = static_cast<uint8_t*>(env->GetDirectBufferAddress(outputDirect));
    jlong cap = env->GetDirectBufferCapacity(outputDirect);

    std::lock_guard<std::mutex> lock(ctx->mtx);
    BatchSlot* slot = findSlotByTicket(ctx, static_cast<uint64_t>(ticket));
    if (!slot) return -2;

    size_t payloadBytes = static_cast<size_t>(slot->workItems) * sizeof(double);
    size_t requiredOut = sizeof(BatchOutputHeader) + payloadBytes;
    if (!rawOut || cap < static_cast<jlong>(requiredOut)) return -3;

    ctx->api.cuCtxSetCurrent(ctx->cuCtx);
    CUresult syncRes = ctx->api.cuEventSynchronize(slot->doneEvent);
    float elapsedMs = 0.0f;
    ctx->api.cuEventElapsedTime(&elapsedMs, slot->startEvent, slot->doneEvent);

    BatchOutputHeader outHdr{};
    outHdr.magic = CUDA_WORLDGEN_MAGIC;
    outHdr.abiVersion = CUDA_WORLDGEN_ABI_VERSION;
    outHdr.status = (syncRes == CUDA_SUCCESS && !slot->cancelled) ? 0 : -4;
    outHdr.workItems = slot->workItems;
    outHdr.gpuNanoseconds = static_cast<uint64_t>(std::max(0.0f, elapsedMs) * 1'000'000.0f);

    std::memcpy(rawOut, &outHdr, sizeof(BatchOutputHeader));
    if (outHdr.status == 0) {
        std::memcpy(rawOut + sizeof(BatchOutputHeader), slot->pinnedOutput, payloadBytes);
    }

    slot->inUse = false;
    slot->ticket = 0;
    return outHdr.status;
}

JNIEXPORT void JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_cancel(
    JNIEnv*, jclass, jlong handle, jlong ticket
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    if (!ctx || ticket <= 0) return;

    std::lock_guard<std::mutex> lock(ctx->mtx);
    BatchSlot* slot = findSlotByTicket(ctx, static_cast<uint64_t>(ticket));
    if (!slot) return;
    slot->cancelled = true;
    // Do NOT free slot while GPU may still be writing; synchronize doneEvent first.
    ctx->api.cuCtxSetCurrent(ctx->cuCtx);
    ctx->api.cuEventSynchronize(slot->doneEvent);
    slot->inUse = false;
    slot->ticket = 0;
}

JNIEXPORT void JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_destroyContext(
    JNIEnv*, jclass, jlong handle
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    if (!ctx) return;

    {
        std::lock_guard<std::mutex> lock(ctx->mtx);
        ctx->api.cuCtxSetCurrent(ctx->cuCtx);
        for (auto& slot : ctx->slots) {
            if (slot.stream) ctx->api.cuStreamSynchronize(slot.stream);
            if (slot.doneEvent) ctx->api.cuEventDestroy_v2(slot.doneEvent);
            if (slot.startEvent) ctx->api.cuEventDestroy_v2(slot.startEvent);
            if (slot.stream) ctx->api.cuStreamDestroy_v2(slot.stream);
            if (slot.pinnedInput) ctx->api.cuMemFreeHost(slot.pinnedInput);
            if (slot.pinnedOutput) ctx->api.cuMemFreeHost(slot.pinnedOutput);
            if (slot.deviceInput) ctx->api.cuMemFree_v2(slot.deviceInput);
            if (slot.deviceOutput) ctx->api.cuMemFree_v2(slot.deviceOutput);
        }
        ctx->slots.clear();
        if (ctx->module) ctx->api.cuModuleUnload(ctx->module);
        if (ctx->cuCtx) ctx->api.cuCtxDestroy_v2(ctx->cuCtx);
    }
    delete ctx;
}

JNIEXPORT jfloatArray JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_evaluateIrDensityBatch(
    JNIEnv* env, jclass, jlong handle,
    jintArray jOpcodes, jintArray jOperands, jdoubleArray jConstants,
    jintArray jGradYBounds, jdoubleArray jGradValues, jdoubleArray jClampBounds,
    jint chunkCount, jint minY, jint cellH, jint cellCountY
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    if (!ctx || chunkCount <= 0) return nullptr;

    jsize instCount = env->GetArrayLength(jOpcodes);
    jsize constCount = env->GetArrayLength(jConstants);
    jsize gradYCount = env->GetArrayLength(jGradYBounds);
    jsize gradValCount = env->GetArrayLength(jGradValues);
    jsize clampCount = env->GetArrayLength(jClampBounds);
    uint32_t totalPoints = static_cast<uint32_t>(chunkCount) * 25u * static_cast<uint32_t>(cellCountY);

    std::lock_guard<std::mutex> lock(ctx->mtx);
    ctx->api.cuCtxSetCurrent(ctx->cuCtx);
    CUstream stream = ctx->slots[0].stream;

    auto allocAndUploadInt = [&](jintArray arr, jsize len) -> CUdeviceptr {
        size_t bytes = sizeof(int32_t) * (len > 0 ? len : 1);
        CUdeviceptr devPtr = 0;
        ctx->api.cuMemAlloc_v2(&devPtr, bytes);
        if (len > 0) {
            jint* ptr = env->GetIntArrayElements(arr, nullptr);
            ctx->api.cuMemcpyHtoDAsync_v2(devPtr, ptr, bytes, stream);
            env->ReleaseIntArrayElements(arr, ptr, JNI_ABORT);
        }
        return devPtr;
    };
    auto allocAndUploadDouble = [&](jdoubleArray arr, jsize len) -> CUdeviceptr {
        size_t bytes = sizeof(double) * (len > 0 ? len : 1);
        CUdeviceptr devPtr = 0;
        ctx->api.cuMemAlloc_v2(&devPtr, bytes);
        if (len > 0) {
            jdouble* ptr = env->GetDoubleArrayElements(arr, nullptr);
            ctx->api.cuMemcpyHtoDAsync_v2(devPtr, ptr, bytes, stream);
            env->ReleaseDoubleArrayElements(arr, ptr, JNI_ABORT);
        }
        return devPtr;
    };

    CUdeviceptr d_opcodes = allocAndUploadInt(jOpcodes, instCount);
    CUdeviceptr d_operands = allocAndUploadInt(jOperands, instCount);
    CUdeviceptr d_constants = allocAndUploadDouble(jConstants, constCount);
    CUdeviceptr d_gradY = allocAndUploadInt(jGradYBounds, gradYCount);
    CUdeviceptr d_gradV = allocAndUploadDouble(jGradValues, gradValCount);
    CUdeviceptr d_clamps = allocAndUploadDouble(jClampBounds, clampCount);

    CUdeviceptr d_out = 0;
    size_t outBytes = sizeof(float) * totalPoints;
    ctx->api.cuMemAlloc_v2(&d_out, outBytes);

    uint32_t chunkCountU32 = static_cast<uint32_t>(chunkCount);
    uint32_t instCountU32 = static_cast<uint32_t>(instCount);
    int32_t minYI32 = static_cast<int32_t>(minY);
    int32_t cellHI32 = static_cast<int32_t>(cellH);
    uint32_t cellCountYU32 = static_cast<uint32_t>(cellCountY);

    void* args[] = {
        &chunkCountU32, &instCountU32, &minYI32, &cellHI32, &cellCountYU32,
        &d_opcodes, &d_operands, &d_constants, &d_gradY, &d_gradV, &d_clamps, &d_out
    };
    unsigned int threads = 128;
    unsigned int blocks = (totalPoints + threads - 1) / threads;
    CUresult res = ctx->api.cuLaunchKernel(
        ctx->irKernel, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr
    );

    void* h_pinned = nullptr;
    ctx->api.cuMemHostAlloc(&h_pinned, outBytes, CU_MEMHOSTALLOC_PORTABLE);
    ctx->api.cuMemcpyDtoHAsync_v2(h_pinned, d_out, outBytes, stream);
    ctx->api.cuStreamSynchronize(stream);

    jfloatArray jOut = nullptr;
    if (res == CUDA_SUCCESS) {
        jOut = env->NewFloatArray(static_cast<jsize>(totalPoints));
        env->SetFloatArrayRegion(jOut, 0, static_cast<jsize>(totalPoints), static_cast<const jfloat*>(h_pinned));
    }

    ctx->api.cuMemFreeHost(h_pinned);
    ctx->api.cuMemFree_v2(d_opcodes);
    ctx->api.cuMemFree_v2(d_operands);
    ctx->api.cuMemFree_v2(d_constants);
    ctx->api.cuMemFree_v2(d_gradY);
    ctx->api.cuMemFree_v2(d_gradV);
    ctx->api.cuMemFree_v2(d_clamps);
    ctx->api.cuMemFree_v2(d_out);
    return jOut;
}

} // extern "C"

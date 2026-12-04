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
static const char* SMOKE_PTX_1 = R"PTX(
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
)PTX";
static const char* SMOKE_PTX_2 = R"PTX(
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
    .param .u64 param_rangeBounds,
    .param .u64 param_noiseEntries,
    .param .u64 param_noiseScalars,
    .param .u64 param_permTables,
    .param .u64 param_octaveParams,
    .param .u64 param_splineNodes,
    .param .u64 param_splineFloats,
    .param .u64 param_splineChildren,
    .param .u64 param_chunkXZ,
    .param .u64 param_outDensities
)
{
    .local .f64 l_stack[64];
    .local .f64 l_vars[64];
    .local .s32 s_ref[32];
    .local .s32 s_state[32];
    .local .s32 s_idx[32];
    .local .f32 s_t[32];
    .local .f32 s_v0[32];
    .reg .pred %p<8>;
    .reg .b32 %r<56>;
    .reg .b64 %rd<42>;
    .reg .f32 %f<20>;
    .reg .f64 %fd<40>;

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
    div.u32 %r20, %r14, %r5;        // xzIdx
    rem.u32 %r21, %r20, 5;          // cellX
    div.u32 %r22, %r20, 5;          // cellZ

    ld.param.u64 %rd22, [param_chunkXZ];
    shl.b32 %r23, %r12, 1;
    cvt.u64.u32 %rd23, %r23;
    shl.b64 %rd23, %rd23, 2;
    add.u64 %rd24, %rd22, %rd23;
    ld.global.s32 %r24, [%rd24+0];  // cx
    ld.global.s32 %r25, [%rd24+4];  // cz
    shl.b32 %r24, %r24, 4;
    shl.b32 %r25, %r25, 4;
    mad.lo.s32 %r26, %r21, 4, %r24; // blockX
    mad.lo.s32 %r16, %r15, %r4, %r3;// blockY
    mad.lo.s32 %r27, %r22, 4, %r25; // blockZ

    ld.param.u64 %rd1, [param_opcodes];
    ld.param.u64 %rd2, [param_operands];
    ld.param.u64 %rd3, [param_constants];
    ld.param.u64 %rd4, [param_gradYBounds];
    ld.param.u64 %rd5, [param_gradValues];
    ld.param.u64 %rd6, [param_clampBounds];
    ld.param.u64 %rd7, [param_outDensities];
    ld.param.u64 %rd25, [param_rangeBounds];
    ld.param.u64 %rd26, [param_noiseEntries];
    ld.param.u64 %rd27, [param_noiseScalars];
    ld.param.u64 %rd28, [param_permTables];
    ld.param.u64 %rd29, [param_octaveParams];
    ld.param.u64 %rd36, [param_splineNodes];
    ld.param.u64 %rd37, [param_splineFloats];
    ld.param.u64 %rd38, [param_splineChildren];

    mov.u32 %r17, 0; // sp = 0
    mov.u32 %r18, 0; // i = 0
    mov.u32 %r28, 0;
ZERO_VARS_LOOP:
    setp.ge.u32 %p1, %r28, 64;
    @%p1 bra IR_LOOP;
    cvt.u64.u32 %rd12, %r28; shl.b64 %rd12, %rd12, 3;
    mov.u64 %rd13, l_vars; add.u64 %rd13, %rd13, %rd12;
    mov.f64 %fd1, 0d0000000000000000;
    st.local.f64 [%rd13], %fd1;
    add.u32 %r28, %r28, 1;
    bra ZERO_VARS_LOOP;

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
    // OP_NOISE_3D = 17
    setp.eq.s32 %p2, %r19, 17;
    @%p2 bra OP_17;
    // OP_RANGE_CHECK = 18
    setp.eq.s32 %p2, %r19, 18;
    @%p2 bra OP_18;
    // OP_JUMP = 19
    setp.eq.s32 %p2, %r19, 19;
    @%p2 bra OP_19;
    // OP_SHIFT_A = 20
    setp.eq.s32 %p2, %r19, 20;
    @%p2 bra OP_20;
    // OP_SHIFT_B = 21
    setp.eq.s32 %p2, %r19, 21;
    @%p2 bra OP_21;
    // OP_SHIFT = 22
    setp.eq.s32 %p2, %r19, 22;
    @%p2 bra OP_22;
    // OP_SHIFTED_NOISE = 23
    setp.eq.s32 %p2, %r19, 23;
    @%p2 bra OP_23;
    // OP_WEIRD_SCALED_T1 = 24
    setp.eq.s32 %p2, %r19, 24;
    @%p2 bra OP_24;
    // OP_WEIRD_SCALED_T2 = 25
    setp.eq.s32 %p2, %r19, 25;
    @%p2 bra OP_25;
    // OP_STORE_VAR = 26
    setp.eq.s32 %p2, %r19, 26;
    @%p2 bra OP_26;
    // OP_SPLINE_EVAL = 27
    setp.eq.s32 %p2, %r19, 27;
    @%p2 bra OP_27;
    // OP_RECIPROCAL = 28
    setp.eq.s32 %p2, %r19, 28;
    @%p2 bra OP_28;
    // OP_BLENDED_NOISE = 29
    setp.eq.s32 %p2, %r19, 29;
    @%p2 bra OP_29;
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

OP_18:
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17;
    shl.b64 %rd12, %rd12, 3;
    mov.u64 %rd20, l_stack;
    add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd2, [%rd20];
    and.b32 %r28, %r12, 65535;
    shr.u32 %r29, %r12, 16;
    shl.b32 %r28, %r28, 1;
    cvt.u64.u32 %rd13, %r28;
    shl.b64 %rd13, %rd13, 3;
    add.u64 %rd14, %rd25, %rd13;
    ld.global.f64 %fd3, [%rd14+0]; // minInc
    ld.global.f64 %fd4, [%rd14+8]; // maxExc
    setp.ge.f64 %p3, %fd2, %fd3;
    setp.lt.f64 %p4, %fd2, %fd4;
    and.pred %p5, %p3, %p4;
    @%p5 bra IR_NEXT;
    mov.u32 %r18, %r29;
    bra IR_LOOP;

OP_19:
    mov.u32 %r18, %r12;
    bra IR_LOOP;

)PTX";
static const char* SMOKE_PTX_3 = R"PTX(
OP_17:
    cvt.rn.f64.s32 %fd13, %r26;
    cvt.rn.f64.s32 %fd14, %r16;
    cvt.rn.f64.s32 %fd15, %r27;
    mov.f64 %fd6, 0d0000000000000000;
    mov.f64 %fd7, 0d0000000000000000;
    mov.f64 %fd8, 0d0000000000000000;
    mov.f64 %fd9, 0d3FF0000000000000; // postScale = 1.0
    mov.u32 %r48, 0; // absFlag = 0
    bra NOISE_COMMON;

OP_20: // OP_SHIFT_A: (x, 0, z) * 4.0
    cvt.rn.f64.s32 %fd13, %r26;
    mov.f64 %fd14, 0d0000000000000000;
    cvt.rn.f64.s32 %fd15, %r27;
    mov.f64 %fd6, 0d0000000000000000;
    mov.f64 %fd7, 0d0000000000000000;
    mov.f64 %fd8, 0d0000000000000000;
    mov.f64 %fd9, 0d4010000000000000; // postScale = 4.0
    mov.u32 %r48, 0;
    bra NOISE_COMMON;

OP_21: // OP_SHIFT_B: (z, x, 0) * 4.0
    cvt.rn.f64.s32 %fd13, %r27;
    cvt.rn.f64.s32 %fd14, %r26;
    mov.f64 %fd15, 0d0000000000000000;
    mov.f64 %fd6, 0d0000000000000000;
    mov.f64 %fd7, 0d0000000000000000;
    mov.f64 %fd8, 0d0000000000000000;
    mov.f64 %fd9, 0d4010000000000000; // postScale = 4.0
    mov.u32 %r48, 0;
    bra NOISE_COMMON;

OP_22: // OP_SHIFT: (x, y, z) * 4.0
    cvt.rn.f64.s32 %fd13, %r26;
    cvt.rn.f64.s32 %fd14, %r16;
    cvt.rn.f64.s32 %fd15, %r27;
    mov.f64 %fd6, 0d0000000000000000;
    mov.f64 %fd7, 0d0000000000000000;
    mov.f64 %fd8, 0d0000000000000000;
    mov.f64 %fd9, 0d4010000000000000; // postScale = 4.0
    mov.u32 %r48, 0;
    bra NOISE_COMMON;

OP_23: // OP_SHIFTED_NOISE: pops sz, sy, sx
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17; shl.b64 %rd12, %rd12, 3; mov.u64 %rd20, l_stack; add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd8, [%rd20]; // sz
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17; shl.b64 %rd12, %rd12, 3; mov.u64 %rd20, l_stack; add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd7, [%rd20]; // sy
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17; shl.b64 %rd12, %rd12, 3; mov.u64 %rd20, l_stack; add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd6, [%rd20]; // sx
    cvt.rn.f64.s32 %fd13, %r26;
    cvt.rn.f64.s32 %fd14, %r16;
    cvt.rn.f64.s32 %fd15, %r27;
    mov.f64 %fd9, 0d3FF0000000000000; // postScale = 1.0
    mov.u32 %r48, 0;
    bra NOISE_COMMON;

OP_24: // OP_WEIRD_SCALED_T1: pops v
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17; shl.b64 %rd12, %rd12, 3; mov.u64 %rd20, l_stack; add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd2, [%rd20];
    setp.lt.f64 %p3, %fd2, 0dBFE0000000000000; // -0.5
    @%p3 mov.f64 %fd9, 0d3FE8000000000000; // 0.75
    @%p3 bra WEIRD_PREP;
    setp.lt.f64 %p3, %fd2, 0d0000000000000000; // 0.0
    @%p3 mov.f64 %fd9, 0d3FF0000000000000; // 1.0
    @%p3 bra WEIRD_PREP;
    setp.lt.f64 %p3, %fd2, 0d3FE0000000000000; // 0.5
    @%p3 mov.f64 %fd9, 0d3FF8000000000000; // 1.5
    @%p3 bra WEIRD_PREP;
    mov.f64 %fd9, 0d4000000000000000; // 2.0
    bra WEIRD_PREP;

OP_25: // OP_WEIRD_SCALED_T2: pops v
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17; shl.b64 %rd12, %rd12, 3; mov.u64 %rd20, l_stack; add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd2, [%rd20];
    setp.lt.f64 %p3, %fd2, 0dBFE8000000000000; // -0.75
    @%p3 mov.f64 %fd9, 0d3FE0000000000000; // 0.5
    @%p3 bra WEIRD_PREP;
    setp.lt.f64 %p3, %fd2, 0dBFE0000000000000; // -0.5
    @%p3 mov.f64 %fd9, 0d3FE8000000000000; // 0.75
    @%p3 bra WEIRD_PREP;
    setp.lt.f64 %p3, %fd2, 0d3FE0000000000000; // 0.5
    @%p3 mov.f64 %fd9, 0d3FF0000000000000; // 1.0
    @%p3 bra WEIRD_PREP;
    setp.lt.f64 %p3, %fd2, 0d3FE8000000000000; // 0.75
    @%p3 mov.f64 %fd9, 0d4000000000000000; // 2.0
    @%p3 bra WEIRD_PREP;
    mov.f64 %fd9, 0d4008000000000000; // 3.0

WEIRD_PREP:
    div.rn.f64 %fd2, 0d3FF0000000000000, %fd9; // 1.0 / r
    cvt.rn.f64.s32 %fd13, %r26; mul.rn.f64 %fd13, %fd13, %fd2;
    cvt.rn.f64.s32 %fd14, %r16; mul.rn.f64 %fd14, %fd14, %fd2;
    cvt.rn.f64.s32 %fd15, %r27; mul.rn.f64 %fd15, %fd15, %fd2;
    mov.f64 %fd6, 0d0000000000000000;
    mov.f64 %fd7, 0d0000000000000000;
    mov.f64 %fd8, 0d0000000000000000;
    mov.u32 %r48, 1; // absFlag = 1

NOISE_COMMON:
    // NormalNoise(slotIdx = %r12) at (%fd13, %fd14, %fd15) + (%fd6, %fd7, %fd8) * postScale(%fd9)
    shl.b32 %r28, %r12, 2;
    cvt.u64.u32 %rd12, %r28;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd26, %rd12;
    ld.global.s32 %r29, [%rd13+0]; // octaveStart
    ld.global.s32 %r30, [%rd13+4]; // octaveCount
    ld.global.s32 %r31, [%rd13+8]; // scalarIdx
    cvt.u64.u32 %rd14, %r31;
    shl.b64 %rd14, %rd14, 3;
    add.u64 %rd15, %rd27, %rd14;
    ld.global.f64 %fd10, [%rd15+0];  // valueFactor
    ld.global.f64 %fd11, [%rd15+8];  // xzScale
    ld.global.f64 %fd12, [%rd15+16]; // yScale

    mul.rn.f64 %fd13, %fd13, %fd11; add.rn.f64 %fd13, %fd13, %fd6; // sx
    mul.rn.f64 %fd14, %fd14, %fd12; add.rn.f64 %fd14, %fd14, %fd7; // sy
    mul.rn.f64 %fd15, %fd15, %fd11; add.rn.f64 %fd15, %fd15, %fd8; // sz

    mov.f64 %fd16, 0d0000000000000000; // sum = 0.0
    mov.u32 %r32, 0; // o = 0

NOISE_OCT_LOOP:
    setp.ge.u32 %p3, %r32, %r30;
    @%p3 bra NOISE_DONE;
    add.u32 %r33, %r29, %r32; // oct = octaveStart + o
    mul.lo.u32 %r34, %r33, 5;
    cvt.u64.u32 %rd16, %r34;
    shl.b64 %rd16, %rd16, 3;
    add.u64 %rd17, %rd29, %rd16;
    ld.global.f64 %fd17, [%rd17+0];  // xo
    ld.global.f64 %fd18, [%rd17+8];  // yo
    ld.global.f64 %fd19, [%rd17+16]; // zo
    ld.global.f64 %fd20, [%rd17+24]; // freq
    ld.global.f64 %fd21, [%rd17+32]; // amp

    // wrap(s * freq) + offset
    mul.rn.f64 %fd22, %fd13, %fd20;
    div.rn.f64 %fd23, %fd22, 0d4180000000000000;
    add.rn.f64 %fd23, %fd23, 0d3FE0000000000000;
    cvt.rmi.f64.f64 %fd23, %fd23;
    mul.rn.f64 %fd23, %fd23, 0d4180000000000000;
    sub.rn.f64 %fd22, %fd22, %fd23;
    add.rn.f64 %fd22, %fd22, %fd17; // wx

    mul.rn.f64 %fd24, %fd14, %fd20;
    div.rn.f64 %fd25, %fd24, 0d4180000000000000;
    add.rn.f64 %fd25, %fd25, 0d3FE0000000000000;
    cvt.rmi.f64.f64 %fd25, %fd25;
    mul.rn.f64 %fd25, %fd25, 0d4180000000000000;
    sub.rn.f64 %fd24, %fd24, %fd25;
    add.rn.f64 %fd24, %fd24, %fd18; // wy

    mul.rn.f64 %fd26, %fd15, %fd20;
    div.rn.f64 %fd27, %fd26, 0d4180000000000000;
    add.rn.f64 %fd27, %fd27, 0d3FE0000000000000;
    cvt.rmi.f64.f64 %fd27, %fd27;
    mul.rn.f64 %fd27, %fd27, 0d4180000000000000;
    sub.rn.f64 %fd26, %fd26, %fd27;
    add.rn.f64 %fd26, %fd26, %fd19; // wz

    // floor & frac
    cvt.rmi.f64.f64 %fd28, %fd22;
    sub.rn.f64 %fd22, %fd22, %fd28; // fx
    cvt.rni.s32.f64 %r35, %fd28;     // ix

    cvt.rmi.f64.f64 %fd28, %fd24;
    sub.rn.f64 %fd24, %fd24, %fd28; // fy
    cvt.rni.s32.f64 %r36, %fd28;     // iy

    cvt.rmi.f64.f64 %fd28, %fd26;
    sub.rn.f64 %fd26, %fd26, %fd28; // fz
    cvt.rni.s32.f64 %r37, %fd28;     // iz

    // u, v, w = fade(fx, fy, fz)
    mul.rn.f64 %fd28, %fd22, 0d4018000000000000; // 6.0
    sub.rn.f64 %fd28, %fd28, 0d402E000000000000; // 15.0
    mul.rn.f64 %fd28, %fd28, %fd22;
    add.rn.f64 %fd28, %fd28, 0d4024000000000000; // 10.0
    mul.rn.f64 %fd29, %fd22, %fd22;
    mul.rn.f64 %fd29, %fd29, %fd22;
    mul.rn.f64 %fd28, %fd29, %fd28; // u

    mul.rn.f64 %fd29, %fd24, 0d4018000000000000;
    sub.rn.f64 %fd29, %fd29, 0d402E000000000000;
    mul.rn.f64 %fd29, %fd29, %fd24;
    add.rn.f64 %fd29, %fd29, 0d4024000000000000;
    mul.rn.f64 %fd30, %fd24, %fd24;
    mul.rn.f64 %fd30, %fd30, %fd24;
    mul.rn.f64 %fd29, %fd30, %fd29; // v

    mul.rn.f64 %fd30, %fd26, 0d4018000000000000;
    sub.rn.f64 %fd30, %fd30, 0d402E000000000000;
    mul.rn.f64 %fd30, %fd30, %fd26;
    add.rn.f64 %fd30, %fd30, 0d4024000000000000;
    mul.rn.f64 %fd31, %fd26, %fd26;
    mul.rn.f64 %fd31, %fd31, %fd26;
    mul.rn.f64 %fd30, %fd31, %fd30; // w

    // permBase = rd28 + oct * 256
    cvt.u64.u32 %rd30, %r33;
    shl.b64 %rd30, %rd30, 8;
    add.u64 %rd30, %rd28, %rd30;

    // p(ix), p(ix+1)
    and.b32 %r38, %r35, 255;
    cvt.u64.u32 %rd31, %r38;
    add.u64 %rd31, %rd30, %rd31;
    ld.global.u8 %r38, [%rd31]; // p(ix)
    add.s32 %r39, %r35, 1;
    and.b32 %r39, %r39, 255;
    cvt.u64.u32 %rd31, %r39;
    add.u64 %rd31, %rd30, %rd31;
    ld.global.u8 %r39, [%rd31]; // p(ix+1)

    add.s32 %r40, %r38, %r36; // a = p(ix) + iy
    add.s32 %r41, %r39, %r36; // b = p(ix+1) + iy

    and.b32 %r38, %r40, 255;
    cvt.u64.u32 %rd31, %r38;
    add.u64 %rd31, %rd30, %rd31;
    ld.global.u8 %r38, [%rd31];
    add.s32 %r42, %r38, %r37; // aa = p(a) + iz

    add.s32 %r38, %r40, 1;
    and.b32 %r38, %r38, 255;
    cvt.u64.u32 %rd31, %r38;
    add.u64 %rd31, %rd30, %rd31;
    ld.global.u8 %r38, [%rd31];
    add.s32 %r43, %r38, %r37; // ab = p(a+1) + iz

    and.b32 %r38, %r41, 255;
    cvt.u64.u32 %rd31, %r38;
    add.u64 %rd31, %rd30, %rd31;
    ld.global.u8 %r38, [%rd31];
    add.s32 %r44, %r38, %r37; // ba = p(b) + iz

    add.s32 %r38, %r41, 1;
    and.b32 %r38, %r38, 255;
    cvt.u64.u32 %rd31, %r38;
    add.u64 %rd31, %rd30, %rd31;
    ld.global.u8 %r38, [%rd31];
    add.s32 %r45, %r38, %r37; // bb = p(b+1) + iz

    // Helper macro-like inline evaluation of 8 corners into %fd32..%fd39
    // Corner indices: aa, ba, ab, bb, aa+1, ba+1, ab+1, bb+1
    // Evaluate corner 0: (aa, fx, fy, fz) -> %fd32
    and.b32 %r38, %r42, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    mov.f64 %fd3, %fd22; mov.f64 %fd4, %fd24; mov.f64 %fd5, %fd26;
    mov.u32 %r47, 0;
    bra GRAD_DISPATCH;
CORNER_0_RET:
    mov.f64 %fd32, %fd2;

    // Corner 1: (ba, fx-1, fy, fz) -> %fd33
    and.b32 %r38, %r44, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    sub.rn.f64 %fd3, %fd22, 0d3FF0000000000000; mov.f64 %fd4, %fd24; mov.f64 %fd5, %fd26;
    mov.u32 %r47, 1;
    bra GRAD_DISPATCH;
CORNER_1_RET:
    mov.f64 %fd33, %fd2;

    // Corner 2: (ab, fx, fy-1, fz) -> %fd34
    and.b32 %r38, %r43, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    mov.f64 %fd3, %fd22; sub.rn.f64 %fd4, %fd24, 0d3FF0000000000000; mov.f64 %fd5, %fd26;
    mov.u32 %r47, 2;
    bra GRAD_DISPATCH;
CORNER_2_RET:
    mov.f64 %fd34, %fd2;

    // Corner 3: (bb, fx-1, fy-1, fz) -> %fd35
    and.b32 %r38, %r45, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    sub.rn.f64 %fd3, %fd22, 0d3FF0000000000000; sub.rn.f64 %fd4, %fd24, 0d3FF0000000000000; mov.f64 %fd5, %fd26;
    mov.u32 %r47, 3;
    bra GRAD_DISPATCH;
CORNER_3_RET:
    mov.f64 %fd35, %fd2;

    // Corner 4: (aa+1, fx, fy, fz-1) -> %fd36
    add.s32 %r38, %r42, 1; and.b32 %r38, %r38, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    mov.f64 %fd3, %fd22; mov.f64 %fd4, %fd24; sub.rn.f64 %fd5, %fd26, 0d3FF0000000000000;
    mov.u32 %r47, 4;
    bra GRAD_DISPATCH;
CORNER_4_RET:
    mov.f64 %fd36, %fd2;

    // Corner 5: (ba+1, fx-1, fy, fz-1) -> %fd37
    add.s32 %r38, %r44, 1; and.b32 %r38, %r38, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    sub.rn.f64 %fd3, %fd22, 0d3FF0000000000000; mov.f64 %fd4, %fd24; sub.rn.f64 %fd5, %fd26, 0d3FF0000000000000;
    mov.u32 %r47, 5;
    bra GRAD_DISPATCH;
CORNER_5_RET:
    mov.f64 %fd37, %fd2;

    // Corner 6: (ab+1, fx, fy-1, fz-1) -> %fd38
    add.s32 %r38, %r43, 1; and.b32 %r38, %r38, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    mov.f64 %fd3, %fd22; sub.rn.f64 %fd4, %fd24, 0d3FF0000000000000; sub.rn.f64 %fd5, %fd26, 0d3FF0000000000000;
    mov.u32 %r47, 6;
    bra GRAD_DISPATCH;
CORNER_6_RET:
    mov.f64 %fd38, %fd2;

    // Corner 7: (bb+1, fx-1, fy-1, fz-1) -> %fd39
    add.s32 %r38, %r45, 1; and.b32 %r38, %r38, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    sub.rn.f64 %fd3, %fd22, 0d3FF0000000000000; sub.rn.f64 %fd4, %fd24, 0d3FF0000000000000; sub.rn.f64 %fd5, %fd26, 0d3FF0000000000000;
    mov.u32 %r47, 7;
    bra GRAD_DISPATCH;
CORNER_7_RET:
    mov.f64 %fd39, %fd2;

    // Trilinear lerp
    sub.rn.f64 %fd2, %fd33, %fd32; mul.rn.f64 %fd2, %fd2, %fd28; add.rn.f64 %fd32, %fd32, %fd2; // x00
    sub.rn.f64 %fd2, %fd35, %fd34; mul.rn.f64 %fd2, %fd2, %fd28; add.rn.f64 %fd34, %fd34, %fd2; // x10
    sub.rn.f64 %fd2, %fd37, %fd36; mul.rn.f64 %fd2, %fd2, %fd28; add.rn.f64 %fd36, %fd36, %fd2; // x01
    sub.rn.f64 %fd2, %fd39, %fd38; mul.rn.f64 %fd2, %fd2, %fd28; add.rn.f64 %fd38, %fd38, %fd2; // x11

    sub.rn.f64 %fd2, %fd34, %fd32; mul.rn.f64 %fd2, %fd2, %fd29; add.rn.f64 %fd32, %fd32, %fd2; // y0
    sub.rn.f64 %fd2, %fd38, %fd36; mul.rn.f64 %fd2, %fd2, %fd29; add.rn.f64 %fd36, %fd36, %fd2; // y1

    sub.rn.f64 %fd2, %fd36, %fd32; mul.rn.f64 %fd2, %fd2, %fd30; add.rn.f64 %fd32, %fd32, %fd2; // val
    mul.rn.f64 %fd2, %fd32, %fd21;
    add.rn.f64 %fd16, %fd16, %fd2;

    add.u32 %r32, %r32, 1;
    bra NOISE_OCT_LOOP;

GRAD_DISPATCH:
    and.b32 %r46, %r46, 15;
    setp.eq.u32 %p3, %r46, 0;  @%p3 add.rn.f64 %fd2, %fd3, %fd4; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 12; @%p3 add.rn.f64 %fd2, %fd3, %fd4; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 1;  @%p3 sub.rn.f64 %fd2, %fd4, %fd3; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 14; @%p3 sub.rn.f64 %fd2, %fd4, %fd3; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 2;  @%p3 sub.rn.f64 %fd2, %fd3, %fd4; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 3;  @%p3 neg.f64 %fd2, %fd3; @%p3 sub.rn.f64 %fd2, %fd2, %fd4; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 4;  @%p3 add.rn.f64 %fd2, %fd3, %fd5; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 5;  @%p3 sub.rn.f64 %fd2, %fd5, %fd3; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 6;  @%p3 sub.rn.f64 %fd2, %fd3, %fd5; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 7;  @%p3 neg.f64 %fd2, %fd3; @%p3 sub.rn.f64 %fd2, %fd2, %fd5; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 8;  @%p3 add.rn.f64 %fd2, %fd4, %fd5; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 9;  @%p3 sub.rn.f64 %fd2, %fd5, %fd4; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 13; @%p3 sub.rn.f64 %fd2, %fd5, %fd4; @%p3 bra GRAD_RET;
    setp.eq.u32 %p3, %r46, 10; @%p3 sub.rn.f64 %fd2, %fd4, %fd5; @%p3 bra GRAD_RET;
    neg.f64 %fd2, %fd4;
    sub.rn.f64 %fd2, %fd2, %fd5;
GRAD_RET:
    setp.eq.u32 %p3, %r47, 0; @%p3 bra CORNER_0_RET;
    setp.eq.u32 %p3, %r47, 1; @%p3 bra CORNER_1_RET;
    setp.eq.u32 %p3, %r47, 2; @%p3 bra CORNER_2_RET;
    setp.eq.u32 %p3, %r47, 3; @%p3 bra CORNER_3_RET;
    setp.eq.u32 %p3, %r47, 4; @%p3 bra CORNER_4_RET;
    setp.eq.u32 %p3, %r47, 5; @%p3 bra CORNER_5_RET;
    setp.eq.u32 %p3, %r47, 6; @%p3 bra CORNER_6_RET;
    setp.eq.u32 %p3, %r47, 7; @%p3 bra CORNER_7_RET;
    setp.eq.u32 %p3, %r47, 8; @%p3 bra BN_C0;
    setp.eq.u32 %p3, %r47, 9; @%p3 bra BN_C1;
    setp.eq.u32 %p3, %r47, 10; @%p3 bra BN_C2;
    setp.eq.u32 %p3, %r47, 11; @%p3 bra BN_C3;
    setp.eq.u32 %p3, %r47, 12; @%p3 bra BN_C4;
    setp.eq.u32 %p3, %r47, 13; @%p3 bra BN_C5;
    setp.eq.u32 %p3, %r47, 14; @%p3 bra BN_C6;
    bra BN_C7;

NOISE_DONE:
    mul.rn.f64 %fd1, %fd16, %fd10;
    setp.eq.u32 %p3, %r48, 1;
    @%p3 abs.f64 %fd1, %fd1;
    mul.rn.f64 %fd1, %fd1, %fd9;
    bra PUSH_FD1;

)PTX";
static const char* SMOKE_PTX_4 = R"PTX(
OP_26: // OP_STORE_VAR(varIdx = %r12)
    sub.u32 %r17, %r17, 1;
    cvt.u64.u32 %rd12, %r17; shl.b64 %rd12, %rd12, 3; mov.u64 %rd20, l_stack; add.u64 %rd20, %rd20, %rd12;
    ld.local.f64 %fd2, [%rd20];
    cvt.u64.u32 %rd13, %r12; shl.b64 %rd13, %rd13, 3; mov.u64 %rd21, l_vars; add.u64 %rd21, %rd21, %rd13;
    st.local.f64 [%rd21], %fd2;
    bra IR_NEXT;

OP_27: // OP_SPLINE_EVAL(rootRef = %r12)
    mov.s32 %r50, 0; // sp_s = 0
    mov.u64 %rd39, s_ref; st.local.s32 [%rd39], %r12;
    mov.u64 %rd39, s_state; mov.s32 %r51, 0; st.local.s32 [%rd39], %r51;
    mov.f32 %f10, 0f00000000; // retVal

SPLINE_LOOP:
    setp.lt.s32 %p3, %r50, 0;
    @%p3 bra SPLINE_DONE;
    cvt.s64.s32 %rd39, %r50; shl.b64 %rd39, %rd39, 2;
    mov.u64 %rd40, s_ref; add.u64 %rd40, %rd40, %rd39; ld.local.s32 %r51, [%rd40]; // ref
    mov.u64 %rd40, s_state; add.u64 %rd40, %rd40, %rd39; ld.local.s32 %r52, [%rd40]; // state

    setp.lt.s32 %p3, %r51, 0;
    @%p3 bra SPLINE_CONST;

    // Multipoint node at base = ref * 4
    shl.b32 %r53, %r51, 2;
    cvt.s64.s32 %rd40, %r53; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd36, %rd40;
    ld.global.s32 %r53, [%rd40+0];  // varIdx
    ld.global.s32 %r54, [%rd40+4];  // count
    ld.global.s32 %r55, [%rd40+8];  // floatOffset
    ld.global.s32 %r49, [%rd40+12]; // childOffset

    cvt.s64.s32 %rd41, %r53; shl.b64 %rd41, %rd41, 3; mov.u64 %rd20, l_vars; add.u64 %rd20, %rd20, %rd41;
    ld.local.f64 %fd2, [%rd20];
    cvt.rn.f32.f64 %f2, %fd2; // c

    setp.eq.s32 %p3, %r52, 0;
    @%p3 bra SPLINE_ENTER;
    setp.eq.s32 %p3, %r52, 1;
    @%p3 bra SPLINE_GOT_V0;
    // state == 2: got v1 in %f10
    mov.u64 %rd40, s_idx; add.u64 %rd40, %rd40, %rd39; ld.local.s32 %r48, [%rd40]; // i
    mov.u64 %rd40, s_t; add.u64 %rd40, %rd40, %rd39; ld.local.f32 %f3, [%rd40];   // t
    mov.u64 %rd40, s_v0; add.u64 %rd40, %rd40, %rd39; ld.local.f32 %f4, [%rd40];  // v0
    // loc0, loc1, dt
    add.s32 %r53, %r55, %r48;
    cvt.s64.s32 %rd40, %r53; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd37, %rd40;
    ld.global.f32 %f5, [%rd40+0]; // loc0
    ld.global.f32 %f6, [%rd40+4]; // loc1
    sub.rn.f32 %f7, %f6, %f5;     // dt
    // d0, d1
    add.s32 %r53, %r53, %r54;
    cvt.s64.s32 %rd40, %r53; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd37, %rd40;
    ld.global.f32 %f8, [%rd40+0]; // d0
    ld.global.f32 %f9, [%rd40+4]; // d1
    // a = d0 * dt - (v1 - v0); b = -d1 * dt + (v1 - v0)
    sub.rn.f32 %f11, %f10, %f4; // v1 - v0
    mul.rn.f32 %f12, %f8, %f7; sub.rn.f32 %f12, %f12, %f11; // a
    neg.f32 %f13, %f9; mul.rn.f32 %f13, %f13, %f7; add.rn.f32 %f13, %f13, %f11; // b
    sub.rn.f32 %f14, 0f3F800000, %f3; // 1 - t
    mul.rn.f32 %f15, %f14, %f4; mul.rn.f32 %f16, %f3, %f10; add.rn.f32 %f15, %f15, %f16;
    mul.rn.f32 %f16, %f14, %f12; mul.rn.f32 %f17, %f3, %f13; add.rn.f32 %f16, %f16, %f17;
    mul.rn.f32 %f17, %f3, %f14; mul.rn.f32 %f16, %f17, %f16;
    add.rn.f32 %f10, %f15, %f16;
    sub.s32 %r50, %r50, 1;
    bra SPLINE_LOOP;

SPLINE_CONST:
    neg.s32 %r51, %r51;
    sub.s32 %r51, %r51, 1;
    cvt.s64.s32 %rd40, %r51; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd37, %rd40;
    ld.global.f32 %f10, [%rd40];
    sub.s32 %r50, %r50, 1;
    bra SPLINE_LOOP;

SPLINE_ENTER:
    mov.s32 %r48, -1; // i = -1
    mov.s32 %r53, 0;  // k = 0
SPLINE_FIND_K:
    setp.ge.s32 %p3, %r53, %r54;
    @%p3 bra SPLINE_FOUND_K;
    add.s32 %r52, %r55, %r53;
    cvt.s64.s32 %rd40, %r52; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd37, %rd40;
    ld.global.f32 %f3, [%rd40];
    setp.lt.f32 %p3, %f2, %f3;
    @%p3 bra SPLINE_FOUND_K;
    mov.s32 %r48, %r53;
    add.s32 %r53, %r53, 1;
    bra SPLINE_FIND_K;

SPLINE_FOUND_K:
    mov.u64 %rd40, s_idx; add.u64 %rd40, %rd40, %rd39; st.local.s32 [%rd40], %r48;
    setp.lt.s32 %p3, %r48, 0;
    @%p3 bra SPLINE_EXTEND_LOW;
    sub.s32 %r53, %r54, 1;
    setp.eq.s32 %p3, %r48, %r53;
    @%p3 bra SPLINE_EXTEND_HIGH;

    // 0 <= i < count - 1: compute t, push child[i], state = 1
    add.s32 %r52, %r55, %r48;
    cvt.s64.s32 %rd40, %r52; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd37, %rd40;
    ld.global.f32 %f3, [%rd40+0]; // loc0
    ld.global.f32 %f4, [%rd40+4]; // loc1
    sub.rn.f32 %f5, %f2, %f3;
    sub.rn.f32 %f6, %f4, %f3;
    div.rn.f32 %f7, %f5, %f6; // t
    mov.u64 %rd40, s_t; add.u64 %rd40, %rd40, %rd39; st.local.f32 [%rd40], %f7;
    mov.s32 %r52, 1;
    mov.u64 %rd40, s_state; add.u64 %rd40, %rd40, %rd39; st.local.s32 [%rd40], %r52;
    add.s32 %r52, %r49, %r48;
    cvt.s64.s32 %rd40, %r52; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd38, %rd40;
    ld.global.s32 %r53, [%rd40]; // child[i]
    add.s32 %r50, %r50, 1;
    cvt.s64.s32 %rd41, %r50; shl.b64 %rd41, %rd41, 2;
    mov.u64 %rd40, s_ref; add.u64 %rd40, %rd40, %rd41; st.local.s32 [%rd40], %r53;
    mov.s32 %r52, 0;
    mov.u64 %rd40, s_state; add.u64 %rd40, %rd40, %rd41; st.local.s32 [%rd40], %r52;
    bra SPLINE_LOOP;

SPLINE_EXTEND_LOW:
    mov.s32 %r48, 0;
    mov.u64 %rd40, s_idx; add.u64 %rd40, %rd40, %rd39; st.local.s32 [%rd40], %r48;
SPLINE_EXTEND_HIGH:
    mov.s32 %r52, 1;
    mov.u64 %rd40, s_state; add.u64 %rd40, %rd40, %rd39; st.local.s32 [%rd40], %r52;
    mov.f32 %f7, 0fBF800000; // -1.0f sentinel for linearExtend
    mov.u64 %rd40, s_t; add.u64 %rd40, %rd40, %rd39; st.local.f32 [%rd40], %f7;
    add.s32 %r52, %r49, %r48;
    cvt.s64.s32 %rd40, %r52; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd38, %rd40;
    ld.global.s32 %r53, [%rd40];
    add.s32 %r50, %r50, 1;
    cvt.s64.s32 %rd41, %r50; shl.b64 %rd41, %rd41, 2;
    mov.u64 %rd40, s_ref; add.u64 %rd40, %rd40, %rd41; st.local.s32 [%rd40], %r53;
    mov.s32 %r52, 0;
    mov.u64 %rd40, s_state; add.u64 %rd40, %rd40, %rd41; st.local.s32 [%rd40], %r52;
    bra SPLINE_LOOP;

SPLINE_GOT_V0:
    mov.u64 %rd40, s_t; add.u64 %rd40, %rd40, %rd39; ld.local.f32 %f7, [%rd40];
    setp.lt.f32 %p3, %f7, 0f00000000; // t < 0 => linearExtend
    @%p3 bra SPLINE_LINEAR_EXTEND;
    // Save v0, push child[i+1], state = 2
    mov.u64 %rd40, s_v0; add.u64 %rd40, %rd40, %rd39; st.local.f32 [%rd40], %f10;
    mov.s32 %r52, 2;
    mov.u64 %rd40, s_state; add.u64 %rd40, %rd40, %rd39; st.local.s32 [%rd40], %r52;
    mov.u64 %rd40, s_idx; add.u64 %rd40, %rd40, %rd39; ld.local.s32 %r48, [%rd40];
    add.s32 %r52, %r49, %r48;
    add.s32 %r52, %r52, 1;
    cvt.s64.s32 %rd40, %r52; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd38, %rd40;
    ld.global.s32 %r53, [%rd40];
    add.s32 %r50, %r50, 1;
    cvt.s64.s32 %rd41, %r50; shl.b64 %rd41, %rd41, 2;
    mov.u64 %rd40, s_ref; add.u64 %rd40, %rd40, %rd41; st.local.s32 [%rd40], %r53;
    mov.s32 %r52, 0;
    mov.u64 %rd40, s_state; add.u64 %rd40, %rd40, %rd41; st.local.s32 [%rd40], %r52;
    bra SPLINE_LOOP;

SPLINE_LINEAR_EXTEND:
    mov.u64 %rd40, s_idx; add.u64 %rd40, %rd40, %rd39; ld.local.s32 %r48, [%rd40];
    add.s32 %r52, %r55, %r48;
    cvt.s64.s32 %rd40, %r52; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd37, %rd40;
    ld.global.f32 %f3, [%rd40]; // loc[idx]
    add.s32 %r52, %r52, %r54;
    cvt.s64.s32 %rd40, %r52; shl.b64 %rd40, %rd40, 2; add.u64 %rd40, %rd37, %rd40;
    ld.global.f32 %f4, [%rd40]; // deriv[idx]
    sub.rn.f32 %f5, %f2, %f3;
    mul.rn.f32 %f5, %f4, %f5;
    add.rn.f32 %f10, %f10, %f5;
    sub.s32 %r50, %r50, 1;
    bra SPLINE_LOOP;

SPLINE_DONE:
    cvt.f64.f32 %fd1, %f10;
    bra PUSH_FD1;

OP_28: // OP_RECIPROCAL: 1.0 / v
    sub.u32 %r13, %r17, 1;
    cvt.u64.u32 %rd13, %r13;
    shl.b64 %rd13, %rd13, 3;
    mov.u64 %rd21, l_stack;
    add.u64 %rd21, %rd21, %rd13;
    ld.local.f64 %fd2, [%rd21];
    div.rn.f64 %fd1, 0d3FF0000000000000, %fd2;
    st.local.f64 [%rd21], %fd1;
    bra IR_NEXT;
)PTX";
static const char* SMOKE_PTX_5 = R"PTX(
OP_29: // OP_BLENDED_NOISE(slotIdx = %r12)
    shl.b32 %r28, %r12, 2;
    cvt.u64.u32 %rd12, %r28; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd26, %rd12;
    ld.global.s32 %r29, [%rd13+0]; // octaveStart
    ld.global.s32 %r31, [%rd13+8]; // scalarIdx
    cvt.u64.u32 %rd14, %r31; shl.b64 %rd14, %rd14, 3; add.u64 %rd15, %rd27, %rd14;
    ld.global.f64 %fd10, [%rd15+0];  // xzMult
    ld.global.f64 %fd11, [%rd15+8];  // yMult
    ld.global.f64 %fd12, [%rd15+16]; // xzFactor
    ld.global.f64 %fd13, [%rd15+24]; // yFactor
    ld.global.f64 %fd14, [%rd15+32]; // smearScaleMult

    cvt.rn.f64.s32 %fd2, %r26; mul.rn.f64 %fd15, %fd2, %fd10;
    cvt.rn.f64.s32 %fd2, %r16; mul.rn.f64 %fd16, %fd2, %fd11;
    cvt.rn.f64.s32 %fd2, %r27; mul.rn.f64 %fd17, %fd2, %fd10;

    div.rn.f64 %fd18, %fd15, %fd12;
    div.rn.f64 %fd19, %fd16, %fd13;
    div.rn.f64 %fd20, %fd17, %fd12;
    mul.rn.f64 %fd6, %fd11, %fd14;
    div.rn.f64 %fd7, %fd6, %fd13;

    mov.f64 %fd8, 0d0000000000000000;
    mov.f64 %fd9, 0d3FF0000000000000;
    mov.u32 %r32, 0;
BN_MAIN_LOOP:
    setp.ge.u32 %p3, %r32, 8;
    @%p3 bra BN_MAIN_DONE;
    add.u32 %r33, %r29, %r32;
    mul.lo.u32 %r34, %r33, 5; cvt.u64.u32 %rd16, %r34; shl.b64 %rd16, %rd16, 3; add.u64 %rd17, %rd29, %rd16;
    ld.global.f64 %fd21, [%rd17+24];
    setp.eq.f64 %p3, %fd21, 0d0000000000000000;
    @%p3 bra BN_MAIN_NEXT;
    ld.global.f64 %fd22, [%rd17+0]; ld.global.f64 %fd23, [%rd17+8]; ld.global.f64 %fd24, [%rd17+16];
    mul.rn.f64 %fd25, %fd18, %fd9; div.rn.f64 %fd2, %fd25, 0d4180000000000000; add.rn.f64 %fd2, %fd2, 0d3FE0000000000000; cvt.rmi.f64.f64 %fd2, %fd2; mul.rn.f64 %fd2, %fd2, 0d4180000000000000; sub.rn.f64 %fd25, %fd25, %fd2; add.rn.f64 %fd22, %fd25, %fd22;
    mul.rn.f64 %fd26, %fd19, %fd9; div.rn.f64 %fd2, %fd26, 0d4180000000000000; add.rn.f64 %fd2, %fd2, 0d3FE0000000000000; cvt.rmi.f64.f64 %fd2, %fd2; mul.rn.f64 %fd2, %fd2, 0d4180000000000000; sub.rn.f64 %fd26, %fd26, %fd2; add.rn.f64 %fd23, %fd26, %fd23;
    mul.rn.f64 %fd27, %fd20, %fd9; div.rn.f64 %fd2, %fd27, 0d4180000000000000; add.rn.f64 %fd2, %fd2, 0d3FE0000000000000; cvt.rmi.f64.f64 %fd2, %fd2; mul.rn.f64 %fd2, %fd2, 0d4180000000000000; sub.rn.f64 %fd27, %fd27, %fd2; add.rn.f64 %fd24, %fd27, %fd24;
    mul.rn.f64 %fd28, %fd7, %fd9;
    mul.rn.f64 %fd29, %fd19, %fd9;
    mov.u32 %r49, 0;
    bra BN_SAMPLE_SMEARED;
BN_MAIN_RET:
    div.rn.f64 %fd2, %fd32, %fd9;
    add.rn.f64 %fd8, %fd8, %fd2;
BN_MAIN_NEXT:
    mul.rn.f64 %fd9, %fd9, 0d3FE0000000000000;
    add.u32 %r32, %r32, 1;
    bra BN_MAIN_LOOP;

BN_MAIN_DONE:
    div.rn.f64 %fd8, %fd8, 0d4024000000000000;
    add.rn.f64 %fd8, %fd8, 0d3FF0000000000000;
    mul.rn.f64 %fd8, %fd8, 0d3FE0000000000000;

    mov.f64 %fd18, 0d0000000000000000;
    mov.f64 %fd19, 0d0000000000000000;
    mov.f64 %fd9, 0d3FF0000000000000;
    mov.u32 %r32, 0;
BN_LIMIT_LOOP:
    setp.ge.u32 %p3, %r32, 16;
    @%p3 bra BN_LIMIT_DONE;
    setp.ge.f64 %p3, %fd8, 0d3FF0000000000000;
    @%p3 bra BN_TRY_MAX;
    add.u32 %r33, %r29, 8; add.u32 %r33, %r33, %r32;
    mul.lo.u32 %r34, %r33, 5; cvt.u64.u32 %rd16, %r34; shl.b64 %rd16, %rd16, 3; add.u64 %rd17, %rd29, %rd16;
    ld.global.f64 %fd21, [%rd17+24];
    setp.eq.f64 %p3, %fd21, 0d0000000000000000;
    @%p3 bra BN_TRY_MAX;
    ld.global.f64 %fd22, [%rd17+0]; ld.global.f64 %fd23, [%rd17+8]; ld.global.f64 %fd24, [%rd17+16];
    mul.rn.f64 %fd25, %fd15, %fd9; div.rn.f64 %fd2, %fd25, 0d4180000000000000; add.rn.f64 %fd2, %fd2, 0d3FE0000000000000; cvt.rmi.f64.f64 %fd2, %fd2; mul.rn.f64 %fd2, %fd2, 0d4180000000000000; sub.rn.f64 %fd25, %fd25, %fd2; add.rn.f64 %fd22, %fd25, %fd22;
    mul.rn.f64 %fd26, %fd16, %fd9; div.rn.f64 %fd2, %fd26, 0d4180000000000000; add.rn.f64 %fd2, %fd2, 0d3FE0000000000000; cvt.rmi.f64.f64 %fd2, %fd2; mul.rn.f64 %fd2, %fd2, 0d4180000000000000; sub.rn.f64 %fd26, %fd26, %fd2; add.rn.f64 %fd23, %fd26, %fd23;
    mul.rn.f64 %fd27, %fd17, %fd9; div.rn.f64 %fd2, %fd27, 0d4180000000000000; add.rn.f64 %fd2, %fd2, 0d3FE0000000000000; cvt.rmi.f64.f64 %fd2, %fd2; mul.rn.f64 %fd2, %fd2, 0d4180000000000000; sub.rn.f64 %fd27, %fd27, %fd2; add.rn.f64 %fd24, %fd27, %fd24;
    mul.rn.f64 %fd28, %fd6, %fd9;
    mul.rn.f64 %fd29, %fd16, %fd9;
    mov.u32 %r49, 1;
    bra BN_SAMPLE_SMEARED;
BN_MIN_RET:
    div.rn.f64 %fd2, %fd32, %fd9;
    add.rn.f64 %fd18, %fd18, %fd2;

BN_TRY_MAX:
    setp.le.f64 %p3, %fd8, 0d0000000000000000;
    @%p3 bra BN_LIMIT_NEXT;
    add.u32 %r33, %r29, 24; add.u32 %r33, %r33, %r32;
    mul.lo.u32 %r34, %r33, 5; cvt.u64.u32 %rd16, %r34; shl.b64 %rd16, %rd16, 3; add.u64 %rd17, %rd29, %rd16;
    ld.global.f64 %fd21, [%rd17+24];
    setp.eq.f64 %p3, %fd21, 0d0000000000000000;
    @%p3 bra BN_LIMIT_NEXT;
    ld.global.f64 %fd22, [%rd17+0]; ld.global.f64 %fd23, [%rd17+8]; ld.global.f64 %fd24, [%rd17+16];
    mul.rn.f64 %fd25, %fd15, %fd9; div.rn.f64 %fd2, %fd25, 0d4180000000000000; add.rn.f64 %fd2, %fd2, 0d3FE0000000000000; cvt.rmi.f64.f64 %fd2, %fd2; mul.rn.f64 %fd2, %fd2, 0d4180000000000000; sub.rn.f64 %fd25, %fd25, %fd2; add.rn.f64 %fd22, %fd25, %fd22;
    mul.rn.f64 %fd26, %fd16, %fd9; div.rn.f64 %fd2, %fd26, 0d4180000000000000; add.rn.f64 %fd2, %fd2, 0d3FE0000000000000; cvt.rmi.f64.f64 %fd2, %fd2; mul.rn.f64 %fd2, %fd2, 0d4180000000000000; sub.rn.f64 %fd26, %fd26, %fd2; add.rn.f64 %fd23, %fd26, %fd23;
    mul.rn.f64 %fd27, %fd17, %fd9; div.rn.f64 %fd2, %fd27, 0d4180000000000000; add.rn.f64 %fd2, %fd2, 0d3FE0000000000000; cvt.rmi.f64.f64 %fd2, %fd2; mul.rn.f64 %fd2, %fd2, 0d4180000000000000; sub.rn.f64 %fd27, %fd27, %fd2; add.rn.f64 %fd24, %fd27, %fd24;
    mul.rn.f64 %fd28, %fd6, %fd9;
    mul.rn.f64 %fd29, %fd16, %fd9;
    mov.u32 %r49, 2;
    bra BN_SAMPLE_SMEARED;
BN_MAX_RET:
    div.rn.f64 %fd2, %fd32, %fd9;
    add.rn.f64 %fd19, %fd19, %fd2;

BN_LIMIT_NEXT:
    mul.rn.f64 %fd9, %fd9, 0d3FE0000000000000;
    add.u32 %r32, %r32, 1;
    bra BN_LIMIT_LOOP;

BN_LIMIT_DONE:
    div.rn.f64 %fd18, %fd18, 0d4080000000000000;
    div.rn.f64 %fd19, %fd19, 0d4080000000000000;
    setp.le.f64 %p3, %fd8, 0d0000000000000000;
    @%p3 mov.f64 %fd1, %fd18;
    @%p3 bra BN_SCALE_OUT;
    setp.ge.f64 %p3, %fd8, 0d3FF0000000000000;
    @%p3 mov.f64 %fd1, %fd19;
    @%p3 bra BN_SCALE_OUT;
    sub.rn.f64 %fd2, %fd19, %fd18;
    mul.rn.f64 %fd2, %fd2, %fd8;
    add.rn.f64 %fd1, %fd18, %fd2;
BN_SCALE_OUT:
    div.rn.f64 %fd1, %fd1, 0d4060000000000000;
    bra PUSH_FD1;

BN_SAMPLE_SMEARED:
    cvt.rmi.f64.f64 %fd2, %fd22; sub.rn.f64 %fd22, %fd22, %fd2; cvt.rni.s32.f64 %r35, %fd2;
    cvt.rmi.f64.f64 %fd2, %fd23; sub.rn.f64 %fd23, %fd23, %fd2; cvt.rni.s32.f64 %r36, %fd2;
    cvt.rmi.f64.f64 %fd2, %fd24; sub.rn.f64 %fd24, %fd24, %fd2; cvt.rni.s32.f64 %r37, %fd2;
    mov.f64 %fd25, 0d0000000000000000;
    setp.eq.f64 %p3, %fd28, 0d0000000000000000;
    @%p3 bra BN_NO_YSHIFT;
    setp.ge.f64 %p3, %fd29, 0d0000000000000000;
    setp.lt.f64 %p4, %fd29, %fd23;
    and.pred %p5, %p3, %p4;
    selp.f64 %fd2, %fd29, %fd23, %p5;
    div.rn.f64 %fd2, %fd2, %fd28;
    add.rn.f64 %fd2, %fd2, 0d3E7AD7F29ABCAF48;
    cvt.rmi.f64.f64 %fd2, %fd2;
    mul.rn.f64 %fd25, %fd2, %fd28;
BN_NO_YSHIFT:
    mul.rn.f64 %fd28, %fd22, 0d4018000000000000; sub.rn.f64 %fd28, %fd28, 0d402E000000000000; mul.rn.f64 %fd28, %fd28, %fd22; add.rn.f64 %fd28, %fd28, 0d4024000000000000; mul.rn.f64 %fd2, %fd22, %fd22; mul.rn.f64 %fd2, %fd2, %fd22; mul.rn.f64 %fd28, %fd2, %fd28;
    mul.rn.f64 %fd29, %fd23, 0d4018000000000000; sub.rn.f64 %fd29, %fd29, 0d402E000000000000; mul.rn.f64 %fd29, %fd29, %fd23; add.rn.f64 %fd29, %fd29, 0d4024000000000000; mul.rn.f64 %fd2, %fd23, %fd23; mul.rn.f64 %fd2, %fd2, %fd23; mul.rn.f64 %fd29, %fd2, %fd29;
    mul.rn.f64 %fd30, %fd24, 0d4018000000000000; sub.rn.f64 %fd30, %fd30, 0d402E000000000000; mul.rn.f64 %fd30, %fd30, %fd24; add.rn.f64 %fd30, %fd30, 0d4024000000000000; mul.rn.f64 %fd2, %fd24, %fd24; mul.rn.f64 %fd2, %fd2, %fd24; mul.rn.f64 %fd30, %fd2, %fd30;
    sub.rn.f64 %fd23, %fd23, %fd25;
    cvt.u64.u32 %rd30, %r33; shl.b64 %rd30, %rd30, 8; add.u64 %rd30, %rd28, %rd30;
    and.b32 %r38, %r35, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r38, [%rd31];
    add.s32 %r39, %r35, 1; and.b32 %r39, %r39, 255; cvt.u64.u32 %rd31, %r39; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r39, [%rd31];
    add.s32 %r40, %r38, %r36; add.s32 %r41, %r39, %r36;
    and.b32 %r38, %r40, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r38, [%rd31]; add.s32 %r42, %r38, %r37;
    add.s32 %r38, %r40, 1; and.b32 %r38, %r38, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r38, [%rd31]; add.s32 %r43, %r38, %r37;
    and.b32 %r38, %r41, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r38, [%rd31]; add.s32 %r44, %r38, %r37;
    add.s32 %r38, %r41, 1; and.b32 %r38, %r38, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r38, [%rd31]; add.s32 %r45, %r38, %r37;
    mov.f64 %fd26, %fd24;
    mov.f64 %fd24, %fd23;
    and.b32 %r38, %r42, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    mov.f64 %fd3, %fd22; mov.f64 %fd4, %fd24; mov.f64 %fd5, %fd26; mov.u32 %r47, 8; bra GRAD_DISPATCH;
BN_C0: mov.f64 %fd32, %fd2;
    and.b32 %r38, %r44, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    sub.rn.f64 %fd3, %fd22, 0d3FF0000000000000; mov.f64 %fd4, %fd24; mov.f64 %fd5, %fd26; mov.u32 %r47, 9; bra GRAD_DISPATCH;
BN_C1: mov.f64 %fd33, %fd2;
    and.b32 %r38, %r43, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    mov.f64 %fd3, %fd22; sub.rn.f64 %fd4, %fd24, 0d3FF0000000000000; mov.f64 %fd5, %fd26; mov.u32 %r47, 10; bra GRAD_DISPATCH;
BN_C2: mov.f64 %fd34, %fd2;
    and.b32 %r38, %r45, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    sub.rn.f64 %fd3, %fd22, 0d3FF0000000000000; sub.rn.f64 %fd4, %fd24, 0d3FF0000000000000; mov.f64 %fd5, %fd26; mov.u32 %r47, 11; bra GRAD_DISPATCH;
BN_C3: mov.f64 %fd35, %fd2;
    add.s32 %r38, %r42, 1; and.b32 %r38, %r38, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    mov.f64 %fd3, %fd22; mov.f64 %fd4, %fd24; sub.rn.f64 %fd5, %fd26, 0d3FF0000000000000; mov.u32 %r47, 12; bra GRAD_DISPATCH;
BN_C4: mov.f64 %fd36, %fd2;
    add.s32 %r38, %r44, 1; and.b32 %r38, %r38, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    sub.rn.f64 %fd3, %fd22, 0d3FF0000000000000; mov.f64 %fd4, %fd24; sub.rn.f64 %fd5, %fd26, 0d3FF0000000000000; mov.u32 %r47, 13; bra GRAD_DISPATCH;
BN_C5: mov.f64 %fd37, %fd2;
    add.s32 %r38, %r43, 1; and.b32 %r38, %r38, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    mov.f64 %fd3, %fd22; sub.rn.f64 %fd4, %fd24, 0d3FF0000000000000; sub.rn.f64 %fd5, %fd26, 0d3FF0000000000000; mov.u32 %r47, 14; bra GRAD_DISPATCH;
BN_C6: mov.f64 %fd38, %fd2;
    add.s32 %r38, %r45, 1; and.b32 %r38, %r38, 255; cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31; ld.global.u8 %r46, [%rd31];
    sub.rn.f64 %fd3, %fd22, 0d3FF0000000000000; sub.rn.f64 %fd4, %fd24, 0d3FF0000000000000; sub.rn.f64 %fd5, %fd26, 0d3FF0000000000000; mov.u32 %r47, 15; bra GRAD_DISPATCH;
BN_C7: mov.f64 %fd39, %fd2;
    sub.rn.f64 %fd2, %fd33, %fd32; mul.rn.f64 %fd2, %fd2, %fd28; add.rn.f64 %fd32, %fd32, %fd2;
    sub.rn.f64 %fd2, %fd35, %fd34; mul.rn.f64 %fd2, %fd2, %fd28; add.rn.f64 %fd34, %fd34, %fd2;
    sub.rn.f64 %fd2, %fd37, %fd36; mul.rn.f64 %fd2, %fd2, %fd28; add.rn.f64 %fd36, %fd36, %fd2;
    sub.rn.f64 %fd2, %fd39, %fd38; mul.rn.f64 %fd2, %fd2, %fd28; add.rn.f64 %fd38, %fd38, %fd2;
    sub.rn.f64 %fd2, %fd34, %fd32; mul.rn.f64 %fd2, %fd2, %fd29; add.rn.f64 %fd32, %fd32, %fd2;
    sub.rn.f64 %fd2, %fd38, %fd36; mul.rn.f64 %fd2, %fd2, %fd29; add.rn.f64 %fd36, %fd36, %fd2;
    sub.rn.f64 %fd2, %fd36, %fd32; mul.rn.f64 %fd2, %fd2, %fd30; add.rn.f64 %fd32, %fd32, %fd2;
    setp.eq.u32 %p3, %r49, 0; @%p3 bra BN_MAIN_RET;
    setp.eq.u32 %p3, %r49, 1; @%p3 bra BN_MIN_RET;
    bra BN_MAX_RET;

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

    // Cached static IR program device buffers + reusable batch I/O buffers
    bool hasIrCache = false;
    jsize cachedInstCount = 0, cachedConstCount = 0, cachedGradYCount = 0, cachedGradValCount = 0;
    jsize cachedClampCount = 0, cachedRangeCount = 0, cachedNoiseEntryCount = 0, cachedNoiseScalarCount = 0;
    jsize cachedPermCount = 0, cachedOctParamCount = 0, cachedSplineNodeCount = 0, cachedSplineFloatCount = 0, cachedSplineChildCount = 0;
    CUdeviceptr d_opcodes = 0, d_operands = 0, d_constants = 0, d_gradY = 0, d_gradV = 0, d_clamps = 0;
    CUdeviceptr d_ranges = 0, d_noiseEntries = 0, d_noiseScalars = 0, d_permTables = 0, d_octParams = 0;
    CUdeviceptr d_splineNodes = 0, d_splineFloats = 0, d_splineChildren = 0;
    CUdeviceptr d_irChunkXZ = 0, d_irOut = 0;
    void* h_irPinnedOut = nullptr;
    size_t irChunkXzCapBytes = 0, irOutCapBytes = 0;
};

static void freeIrCache(CudaWorldgenContext* ctx) {
    auto freeDev = [&](CUdeviceptr& p) {
        if (p) { ctx->api.cuMemFree_v2(p); p = 0; }
    };
    freeDev(ctx->d_opcodes);
    freeDev(ctx->d_operands);
    freeDev(ctx->d_constants);
    freeDev(ctx->d_gradY);
    freeDev(ctx->d_gradV);
    freeDev(ctx->d_clamps);
    freeDev(ctx->d_ranges);
    freeDev(ctx->d_noiseEntries);
    freeDev(ctx->d_noiseScalars);
    freeDev(ctx->d_permTables);
    freeDev(ctx->d_octParams);
    freeDev(ctx->d_splineNodes);
    freeDev(ctx->d_splineFloats);
    freeDev(ctx->d_splineChildren);
    freeDev(ctx->d_irChunkXZ);
    freeDev(ctx->d_irOut);
    if (ctx->h_irPinnedOut) {
        ctx->api.cuMemFreeHost(ctx->h_irPinnedOut);
        ctx->h_irPinnedOut = nullptr;
    }
    ctx->irChunkXzCapBytes = 0;
    ctx->irOutCapBytes = 0;
    ctx->hasIrCache = false;
}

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
    std::string fullPtx = std::string(SMOKE_PTX_1) + SMOKE_PTX_2 + SMOKE_PTX_3 + SMOKE_PTX_4 + SMOKE_PTX_5;
    CUresult modRes = ctx->api.cuModuleLoadDataEx(&ctx->module, fullPtx.c_str(), 2, jitOpts, jitVals);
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
        freeIrCache(ctx);
        if (ctx->module) ctx->api.cuModuleUnload(ctx->module);
        if (ctx->cuCtx) ctx->api.cuCtxDestroy_v2(ctx->cuCtx);
    }
    delete ctx;
}

JNIEXPORT jfloatArray JNICALL Java_dev_gpupregen_cuda_NativeCudaBridge_evaluateIrDensityBatch(
    JNIEnv* env, jclass, jlong handle,
    jintArray jOpcodes, jintArray jOperands, jdoubleArray jConstants,
    jintArray jGradYBounds, jdoubleArray jGradValues, jdoubleArray jClampBounds,
    jdoubleArray jRangeBounds, jintArray jNoiseEntries, jdoubleArray jNoiseScalars,
    jbyteArray jPermTables, jdoubleArray jOctaveParams,
    jintArray jSplineNodes, jfloatArray jSplineFloats, jintArray jSplineChildren,
    jintArray jChunkXZ,
    jint chunkCount, jint minY, jint cellH, jint cellCountY
) {
    auto* ctx = reinterpret_cast<CudaWorldgenContext*>(handle);
    if (!ctx || chunkCount <= 0) return nullptr;

    jsize instCount = env->GetArrayLength(jOpcodes);
    jsize constCount = env->GetArrayLength(jConstants);
    jsize gradYCount = env->GetArrayLength(jGradYBounds);
    jsize gradValCount = env->GetArrayLength(jGradValues);
    jsize clampCount = env->GetArrayLength(jClampBounds);
    jsize rangeCount = env->GetArrayLength(jRangeBounds);
    jsize noiseEntryCount = env->GetArrayLength(jNoiseEntries);
    jsize noiseScalarCount = env->GetArrayLength(jNoiseScalars);
    jsize permCount = env->GetArrayLength(jPermTables);
    jsize octParamCount = env->GetArrayLength(jOctaveParams);
    jsize splineNodeCount = env->GetArrayLength(jSplineNodes);
    jsize splineFloatCount = env->GetArrayLength(jSplineFloats);
    jsize splineChildCount = env->GetArrayLength(jSplineChildren);
    jsize chunkXzCount = env->GetArrayLength(jChunkXZ);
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
            ctx->api.cuStreamSynchronize(stream);
            env->ReleaseIntArrayElements(arr, ptr, JNI_ABORT);
        }
        return devPtr;
    };
    auto allocAndUploadFloat = [&](jfloatArray arr, jsize len) -> CUdeviceptr {
        size_t bytes = sizeof(float) * (len > 0 ? len : 1);
        CUdeviceptr devPtr = 0;
        ctx->api.cuMemAlloc_v2(&devPtr, bytes);
        if (len > 0) {
            jfloat* ptr = env->GetFloatArrayElements(arr, nullptr);
            ctx->api.cuMemcpyHtoDAsync_v2(devPtr, ptr, bytes, stream);
            ctx->api.cuStreamSynchronize(stream);
            env->ReleaseFloatArrayElements(arr, ptr, JNI_ABORT);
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
            ctx->api.cuStreamSynchronize(stream);
            env->ReleaseDoubleArrayElements(arr, ptr, JNI_ABORT);
        }
        return devPtr;
    };
    auto allocAndUploadByte = [&](jbyteArray arr, jsize len) -> CUdeviceptr {
        size_t bytes = static_cast<size_t>(len > 0 ? len : 1);
        CUdeviceptr devPtr = 0;
        ctx->api.cuMemAlloc_v2(&devPtr, bytes);
        if (len > 0) {
            jbyte* ptr = env->GetByteArrayElements(arr, nullptr);
            ctx->api.cuMemcpyHtoDAsync_v2(devPtr, ptr, bytes, stream);
            ctx->api.cuStreamSynchronize(stream);
            env->ReleaseByteArrayElements(arr, ptr, JNI_ABORT);
        }
        return devPtr;
    };

    bool cacheHit = ctx->hasIrCache
        && ctx->cachedInstCount == instCount
        && ctx->cachedConstCount == constCount
        && ctx->cachedGradYCount == gradYCount
        && ctx->cachedGradValCount == gradValCount
        && ctx->cachedClampCount == clampCount
        && ctx->cachedRangeCount == rangeCount
        && ctx->cachedNoiseEntryCount == noiseEntryCount
        && ctx->cachedNoiseScalarCount == noiseScalarCount
        && ctx->cachedPermCount == permCount
        && ctx->cachedOctParamCount == octParamCount
        && ctx->cachedSplineNodeCount == splineNodeCount
        && ctx->cachedSplineFloatCount == splineFloatCount
        && ctx->cachedSplineChildCount == splineChildCount;

    if (!cacheHit) {
        freeIrCache(ctx);
        ctx->d_opcodes = allocAndUploadInt(jOpcodes, instCount);
        ctx->d_operands = allocAndUploadInt(jOperands, instCount);
        ctx->d_constants = allocAndUploadDouble(jConstants, constCount);
        ctx->d_gradY = allocAndUploadInt(jGradYBounds, gradYCount);
        ctx->d_gradV = allocAndUploadDouble(jGradValues, gradValCount);
        ctx->d_clamps = allocAndUploadDouble(jClampBounds, clampCount);
        ctx->d_ranges = allocAndUploadDouble(jRangeBounds, rangeCount);
        ctx->d_noiseEntries = allocAndUploadInt(jNoiseEntries, noiseEntryCount);
        ctx->d_noiseScalars = allocAndUploadDouble(jNoiseScalars, noiseScalarCount);
        ctx->d_permTables = allocAndUploadByte(jPermTables, permCount);
        ctx->d_octParams = allocAndUploadDouble(jOctaveParams, octParamCount);
        ctx->d_splineNodes = allocAndUploadInt(jSplineNodes, splineNodeCount);
        ctx->d_splineFloats = allocAndUploadFloat(jSplineFloats, splineFloatCount);
        ctx->d_splineChildren = allocAndUploadInt(jSplineChildren, splineChildCount);
        ctx->cachedInstCount = instCount;
        ctx->cachedConstCount = constCount;
        ctx->cachedGradYCount = gradYCount;
        ctx->cachedGradValCount = gradValCount;
        ctx->cachedClampCount = clampCount;
        ctx->cachedRangeCount = rangeCount;
        ctx->cachedNoiseEntryCount = noiseEntryCount;
        ctx->cachedNoiseScalarCount = noiseScalarCount;
        ctx->cachedPermCount = permCount;
        ctx->cachedOctParamCount = octParamCount;
        ctx->cachedSplineNodeCount = splineNodeCount;
        ctx->cachedSplineFloatCount = splineFloatCount;
        ctx->cachedSplineChildCount = splineChildCount;
        ctx->hasIrCache = true;
    }

    size_t chunkXzBytes = sizeof(int32_t) * (chunkXzCount > 0 ? chunkXzCount : 1);
    if (chunkXzBytes > ctx->irChunkXzCapBytes) {
        if (ctx->d_irChunkXZ) ctx->api.cuMemFree_v2(ctx->d_irChunkXZ);
        ctx->api.cuMemAlloc_v2(&ctx->d_irChunkXZ, chunkXzBytes);
        ctx->irChunkXzCapBytes = chunkXzBytes;
    }
    if (chunkXzCount > 0) {
        jint* ptr = env->GetIntArrayElements(jChunkXZ, nullptr);
        ctx->api.cuMemcpyHtoDAsync_v2(ctx->d_irChunkXZ, ptr, chunkXzBytes, stream);
        ctx->api.cuStreamSynchronize(stream);
        env->ReleaseIntArrayElements(jChunkXZ, ptr, JNI_ABORT);
    }

    size_t outBytes = sizeof(float) * totalPoints;
    if (outBytes > ctx->irOutCapBytes) {
        if (ctx->d_irOut) ctx->api.cuMemFree_v2(ctx->d_irOut);
        if (ctx->h_irPinnedOut) ctx->api.cuMemFreeHost(ctx->h_irPinnedOut);
        ctx->api.cuMemAlloc_v2(&ctx->d_irOut, outBytes);
        ctx->api.cuMemHostAlloc(&ctx->h_irPinnedOut, outBytes, CU_MEMHOSTALLOC_PORTABLE);
        ctx->irOutCapBytes = outBytes;
    }

    uint32_t chunkCountU32 = static_cast<uint32_t>(chunkCount);
    uint32_t instCountU32 = static_cast<uint32_t>(instCount);
    int32_t minYI32 = static_cast<int32_t>(minY);
    int32_t cellHI32 = static_cast<int32_t>(cellH);
    uint32_t cellCountYU32 = static_cast<uint32_t>(cellCountY);

    void* args[] = {
        &chunkCountU32, &instCountU32, &minYI32, &cellHI32, &cellCountYU32,
        &ctx->d_opcodes, &ctx->d_operands, &ctx->d_constants, &ctx->d_gradY, &ctx->d_gradV, &ctx->d_clamps,
        &ctx->d_ranges, &ctx->d_noiseEntries, &ctx->d_noiseScalars, &ctx->d_permTables, &ctx->d_octParams,
        &ctx->d_splineNodes, &ctx->d_splineFloats, &ctx->d_splineChildren, &ctx->d_irChunkXZ,
        &ctx->d_irOut
    };
    unsigned int threads = 128;
    unsigned int blocks = (totalPoints + threads - 1) / threads;
    CUresult res = ctx->api.cuLaunchKernel(
        ctx->irKernel, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr
    );

    ctx->api.cuMemcpyDtoHAsync_v2(ctx->h_irPinnedOut, ctx->d_irOut, outBytes, stream);
    ctx->api.cuStreamSynchronize(stream);

    jfloatArray jOut = nullptr;
    if (res == CUDA_SUCCESS) {
        jOut = env->NewFloatArray(static_cast<jsize>(totalPoints));
        env->SetFloatArrayRegion(jOut, 0, static_cast<jsize>(totalPoints), static_cast<const jfloat*>(ctx->h_irPinnedOut));
    }

    return jOut;
}

} // extern "C"

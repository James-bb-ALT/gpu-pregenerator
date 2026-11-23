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
    if (ctx->api.cuModuleLoadDataEx(&ctx->module, SMOKE_PTX, 0, nullptr, nullptr) != CUDA_SUCCESS) {
        ctx->api.cuCtxDestroy_v2(ctx->cuCtx);
        delete ctx;
        return 0;
    }
    if (ctx->api.cuModuleGetFunction(&ctx->smokeKernel, ctx->module, "evaluateSamplesKernel") != CUDA_SUCCESS) {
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

} // extern "C"

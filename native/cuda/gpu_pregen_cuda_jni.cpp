#include <jni.h>
#include <cuda_runtime.h>
#include <string>

extern "C" int launchTerrainDensityKernel(
    cudaStream_t stream,
    int chunkCount,
    int instructionCount,
    int minY,
    int cellH,
    int cellCountY,
    const int* d_opcodes,
    const int* d_operands,
    const double* d_constants,
    const int* d_gradYBounds,
    const double* d_gradValues,
    const double* d_clampBounds,
    const int* d_chunkXZ,
    float* d_outDensities
);

struct CudaContext {
    int deviceId = 0;
    cudaStream_t stream = nullptr;
    std::string deviceName;
};

extern "C" {

JNIEXPORT jlong JNICALL Java_dev_gpupregen_gpu_cuda_CudaNative_initContext(JNIEnv*, jclass) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return 0;
    }
    int bestDev = 0;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, bestDev);
    cudaSetDevice(bestDev);

    auto* ctx = new CudaContext();
    ctx->deviceId = bestDev;
    ctx->deviceName = prop.name;
    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        delete ctx;
        return 0;
    }
    return reinterpret_cast<jlong>(ctx);
}

JNIEXPORT jstring JNICALL Java_dev_gpupregen_gpu_cuda_CudaNative_getDeviceName(JNIEnv* env, jclass, jlong handle) {
    auto* ctx = reinterpret_cast<CudaContext*>(handle);
    if (!ctx) return env->NewStringUTF("Unknown CUDA Device");
    return env->NewStringUTF(ctx->deviceName.c_str());
}

JNIEXPORT void JNICALL Java_dev_gpupregen_gpu_cuda_CudaNative_destroyContext(JNIEnv*, jclass, jlong handle) {
    auto* ctx = reinterpret_cast<CudaContext*>(handle);
    if (!ctx) return;
    if (ctx->stream) {
        cudaStreamSynchronize(ctx->stream);
        cudaStreamDestroy(ctx->stream);
    }
    delete ctx;
}

JNIEXPORT jfloatArray JNICALL Java_dev_gpupregen_gpu_cuda_CudaNative_evaluateDensityBatch(
    JNIEnv* env, jclass, jlong handle,
    jintArray jOpcodes, jintArray jOperands, jdoubleArray jConstants,
    jintArray jGradYBounds, jdoubleArray jGradValues, jdoubleArray jClampBounds,
    jintArray jChunkXZ, jint chunkCount, jint minY, jint cellH, jint cellCountY
) {
    auto* ctx = reinterpret_cast<CudaContext*>(handle);
    if (!ctx || chunkCount <= 0) return nullptr;

    jsize instCount = env->GetArrayLength(jOpcodes);
    jsize constCount = env->GetArrayLength(jConstants);
    jsize gradYCount = env->GetArrayLength(jGradYBounds);
    jsize gradValCount = env->GetArrayLength(jGradValues);
    jsize clampCount = env->GetArrayLength(jClampBounds);
    jsize coordCount = env->GetArrayLength(jChunkXZ);
    int totalPoints = chunkCount * 25 * cellCountY;

    int *d_opcodes = nullptr, *d_operands = nullptr, *d_gradY = nullptr, *d_coords = nullptr;
    double *d_consts = nullptr, *d_gradV = nullptr, *d_clamps = nullptr;
    float* d_out = nullptr;

    cudaMalloc(&d_opcodes, sizeof(int) * (instCount > 0 ? instCount : 1));
    cudaMalloc(&d_operands, sizeof(int) * (instCount > 0 ? instCount : 1));
    cudaMalloc(&d_consts, sizeof(double) * (constCount > 0 ? constCount : 1));
    cudaMalloc(&d_gradY, sizeof(int) * (gradYCount > 0 ? gradYCount : 1));
    cudaMalloc(&d_gradV, sizeof(double) * (gradValCount > 0 ? gradValCount : 1));
    cudaMalloc(&d_clamps, sizeof(double) * (clampCount > 0 ? clampCount : 1));
    cudaMalloc(&d_coords, sizeof(int) * (coordCount > 0 ? coordCount : 1));
    cudaMalloc(&d_out, sizeof(float) * totalPoints);

    auto copyInt = [&](jintArray arr, int* dst, jsize len) {
        if (len <= 0) return;
        jint* ptr = env->GetIntArrayElements(arr, nullptr);
        cudaMemcpyAsync(dst, ptr, sizeof(int) * len, cudaMemcpyHostToDevice, ctx->stream);
        env->ReleaseIntArrayElements(arr, ptr, JNI_ABORT);
    };
    auto copyDouble = [&](jdoubleArray arr, double* dst, jsize len) {
        if (len <= 0) return;
        jdouble* ptr = env->GetDoubleArrayElements(arr, nullptr);
        cudaMemcpyAsync(dst, ptr, sizeof(double) * len, cudaMemcpyHostToDevice, ctx->stream);
        env->ReleaseDoubleArrayElements(arr, ptr, JNI_ABORT);
    };

    copyInt(jOpcodes, d_opcodes, instCount);
    copyInt(jOperands, d_operands, instCount);
    copyDouble(jConstants, d_consts, constCount);
    copyInt(jGradYBounds, d_gradY, gradYCount);
    copyDouble(jGradValues, d_gradV, gradValCount);
    copyDouble(jClampBounds, d_clamps, clampCount);
    copyInt(jChunkXZ, d_coords, coordCount);

    int err = launchTerrainDensityKernel(
        ctx->stream, chunkCount, instCount, minY, cellH, cellCountY,
        d_opcodes, d_operands, d_consts, d_gradY, d_gradV, d_clamps, d_coords, d_out
    );

    float* h_pinned = nullptr;
    cudaHostAlloc(&h_pinned, sizeof(float) * totalPoints, cudaHostAllocDefault);
    cudaMemcpyAsync(h_pinned, d_out, sizeof(float) * totalPoints, cudaMemcpyDeviceToHost, ctx->stream);
    cudaStreamSynchronize(ctx->stream);

    jfloatArray jOut = nullptr;
    if (err == cudaSuccess) {
        jOut = env->NewFloatArray(totalPoints);
        env->SetFloatArrayRegion(jOut, 0, totalPoints, h_pinned);
    }

    cudaFreeHost(h_pinned);
    cudaFree(d_opcodes);
    cudaFree(d_operands);
    cudaFree(d_consts);
    cudaFree(d_gradY);
    cudaFree(d_gradV);
    cudaFree(d_clamps);
    cudaFree(d_coords);
    cudaFree(d_out);
    return jOut;
}

} // extern "C"

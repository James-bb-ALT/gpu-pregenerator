package dev.gpupregen.gpu;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.compat.ModpackCompatGuard;
import dev.gpupregen.gpu.cuda.CudaComputeEngine;
import dev.gpupregen.gpu.opencl.OpenClComputeEngine;
import dev.gpupregen.gpu.vulkan.VulkanComputeEngine;

/**
 * Instantiates the highest-priority working {@link ChunkComputeEngine}, running a
 * deterministic self-test before committing to GPU execution and falling back cleanly:
 * Tier 1a: Native CUDA JNI -> Tier 1b: NVIDIA CUDA OpenCL 3.0 (also supports AMD) ->
 * Tier 2: Vulkan Compute -> Tier 4: CPU Multi-Threaded.
 */
public final class ComputeEngineFactory {

    private ComputeEngineFactory() {
    }

    public static ChunkComputeEngine createBestAvailable(boolean forceCpuFallback) {
        if (forceCpuFallback) {
            return new CpuComputeEngine();
        }
        if (ModpackCompatGuard.isSuperChunkGpuActive()) {
            GpuPregenMod.LOGGER.info("SuperChunk gpu.enabled=true detected; yielding GPU to SuperChunk and using cooperative CPU fallback.");
            return new CpuComputeEngine();
        }

        boolean preferOpenCl = Boolean.getBoolean("gpupregen.preferOpenCl");

        // Tier 1a: Native NVIDIA CUDA JNI (if gpu_pregen_cuda.dll is present and OpenCL is not explicitly preferred)
        if (!preferOpenCl) {
            try {
                CudaComputeEngine cuda = new CudaComputeEngine();
                if (cuda.selfTest()) {
                    GpuPregenMod.LOGGER.info("Using Tier 1a GPU Compute Engine: {}", cuda.getDeviceDescription());
                    return cuda;
                }
                cuda.close();
                GpuPregenMod.LOGGER.warn("NVIDIA CUDA JNI self-test failed; trying OpenCL.");
            } catch (Throwable t) {
                GpuPregenMod.LOGGER.debug("NVIDIA CUDA JNI unavailable ({}); trying OpenCL.", t.getMessage());
            }
        }

        // Tier 1b / Cross-Vendor: OpenCL 3.0 (runs natively on NVIDIA CUDA & AMD Radeon with zero extra DLLs)
        try {
            OpenClComputeEngine opencl = new OpenClComputeEngine();
            if (opencl.selfTest()) {
                GpuPregenMod.LOGGER.info("Using GPU Compute Engine: {}", opencl.getDeviceDescription());
                return opencl;
            }
            opencl.close();
            GpuPregenMod.LOGGER.warn("OpenCL self-test failed; trying Vulkan Compute.");
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.warn("OpenCL unavailable ({}); trying Vulkan Compute.", t.getMessage());
        }

        // Tier 2: Cross-Vendor Vulkan Compute
        try {
            VulkanComputeEngine vulkan = new VulkanComputeEngine();
            if (vulkan.selfTest()) {
                GpuPregenMod.LOGGER.info("Using Tier 2 GPU Compute Engine: {}", vulkan.getDeviceDescription());
                return vulkan;
            }
            vulkan.close();
            GpuPregenMod.LOGGER.warn("Vulkan Compute self-test failed; falling back to CPU.");
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.warn("Vulkan Compute unavailable ({}); falling back to CPU.", t.getMessage());
        }

        return new CpuComputeEngine();
    }
}

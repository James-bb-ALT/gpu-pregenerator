package dev.gpupregen.backend;

/**
 * Compute backend tiers ordered by priority:
 * 1. NVIDIA CUDA (primary)
 * 2. Vulkan Compute (cross-vendor: AMD + NVIDIA + Intel)
 * 3. OpenGL 4.3+ Compute Shader (secondary GPU fallback)
 * 4. Multi-threaded CPU fallback
 */
public enum ComputeBackendType {
    NVIDIA_CUDA("NVIDIA CUDA (Primary)", true),
    VULKAN_COMPUTE("Vulkan Compute (Cross-Vendor)", true),
    OPENGL_COMPUTE("OpenGL 4.3 Compute (Fallback)", true),
    CPU_FALLBACK("CPU Multi-Threaded (Fallback)", false);

    private final String displayName;
    private final boolean gpuAccelerated;

    ComputeBackendType(String displayName, boolean gpuAccelerated) {
        this.displayName = displayName;
        this.gpuAccelerated = gpuAccelerated;
    }

    public String getDisplayName() {
        return displayName;
    }

    public boolean isGpuAccelerated() {
        return gpuAccelerated;
    }
}

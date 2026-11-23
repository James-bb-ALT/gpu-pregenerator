package dev.gpupregen.backend;

import dev.gpupregen.GpuPregenMod;
import org.lwjgl.opengl.GL;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GLCapabilities;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

/**
 * Probes available GPU compute backends safely without crashing on headless or legacy systems.
 * Priority: NVIDIA CUDA -> Vulkan Compute (AMD/NVIDIA) -> OpenGL 4.3 Compute -> CPU Fallback.
 */
public final class GpuBackendDetector {

    public record DetectionResult(ComputeBackendType backend, String deviceName, String vendorName) {
        public String formatSummary() {
            if (deviceName == null || deviceName.isBlank()) {
                return backend.getDisplayName();
            }
            return backend.getDisplayName() + " [" + deviceName + "]";
        }
    }

    private static volatile DetectionResult cachedResult;

    private GpuBackendDetector() {
    }

    public static DetectionResult detect(boolean forceCpuFallback) {
        if (forceCpuFallback) {
            return new DetectionResult(ComputeBackendType.CPU_FALLBACK,
                    Runtime.getRuntime().availableProcessors() + " CPU threads", "Forced CPU");
        }
        DetectionResult cached = cachedResult;
        if (cached != null) {
            return cached;
        }
        DetectionResult detected = probeInternal();
        cachedResult = detected;
        GpuPregenMod.LOGGER.info("Detected compute backend: {}", detected.formatSummary());
        return detected;
    }

    public static void invalidateCache() {
        cachedResult = null;
    }

    private static DetectionResult probeInternal() {
        String glVendor = safeGlString(GL11.GL_VENDOR);
        String glRenderer = safeGlString(GL11.GL_RENDERER);
        String vendorLower = glVendor.toLowerCase(Locale.ROOT);
        String rendererLower = glRenderer.toLowerCase(Locale.ROOT);

        boolean isNvidia = vendorLower.contains("nvidia") || rendererLower.contains("nvidia")
                || rendererLower.contains("geforce") || rendererLower.contains("rtx") || rendererLower.contains("gtx");
        boolean isAmd = vendorLower.contains("amd") || vendorLower.contains("ati")
                || rendererLower.contains("radeon") || rendererLower.contains("rx ");

        if (isNvidia && hasNvidiaCudaDriver()) {
            return new DetectionResult(ComputeBackendType.NVIDIA_CUDA, glRenderer, glVendor);
        }

        if ((isAmd || isNvidia || !glRenderer.isEmpty()) && isVulkanAvailable()) {
            return new DetectionResult(ComputeBackendType.VULKAN_COMPUTE, glRenderer, glVendor);
        }

        if (isOpenGlComputeSupported()) {
            return new DetectionResult(ComputeBackendType.OPENGL_COMPUTE, glRenderer, glVendor);
        }

        return new DetectionResult(ComputeBackendType.CPU_FALLBACK,
                Runtime.getRuntime().availableProcessors() + " CPU threads", glVendor);
    }

    private static boolean hasNvidiaCudaDriver() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (os.contains("win")) {
            String sysRoot = System.getenv("SystemRoot");
            if (sysRoot == null || sysRoot.isBlank()) {
                sysRoot = "C:\\Windows";
            }
            return Files.exists(Path.of(sysRoot, "System32", "nvcuda.dll"));
        }
        return Files.exists(Path.of("/usr/lib/x86_64-linux-gnu/libcuda.so.1"))
                || Files.exists(Path.of("/usr/lib64/libcuda.so.1"))
                || Files.exists(Path.of("/usr/lib/libcuda.so.1"));
    }

    private static boolean isVulkanAvailable() {
        try {
            Class.forName("org.lwjgl.vulkan.VK10");
            String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
            if (os.contains("win")) {
                String sysRoot = System.getenv("SystemRoot");
                if (sysRoot == null || sysRoot.isBlank()) {
                    sysRoot = "C:\\Windows";
                }
                return Files.exists(Path.of(sysRoot, "System32", "vulkan-1.dll"));
            }
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    private static boolean isOpenGlComputeSupported() {
        try {
            GLCapabilities caps = GL.getCapabilities();
            return caps != null && (caps.OpenGL43 || caps.GL_ARB_compute_shader);
        } catch (Throwable t) {
            return false;
        }
    }

    private static String safeGlString(int name) {
        try {
            String value = GL11.glGetString(name);
            return value != null ? value.trim() : "";
        } catch (Throwable t) {
            return "";
        }
    }
}

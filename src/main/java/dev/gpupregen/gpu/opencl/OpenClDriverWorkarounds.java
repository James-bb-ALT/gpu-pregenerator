package dev.gpupregen.gpu.opencl;

import java.util.Locale;

/**
 * Vendor/driver detection and deterministic OpenCL build/dispatch workarounds.
 */
public final class OpenClDriverWorkarounds {

    public enum Vendor {
        NVIDIA,
        AMD,
        INTEL,
        OTHER
    }

    public record Profile(
            Vendor vendor,
            boolean useFp64,
            long localWorkSize,
            String buildOptions,
            String deviceCacheKey
    ) {
    }

    private OpenClDriverWorkarounds() {
    }

    public static Profile detect(String platformName, String deviceName, String driverVersion, boolean fp64Capable, boolean preferFp32) {
        String combined = (platformName + " " + deviceName).toLowerCase(Locale.ROOT);
        Vendor vendor;
        if (combined.contains("nvidia") || combined.contains("cuda")) {
            vendor = Vendor.NVIDIA;
        } else if (combined.contains("amd") || combined.contains("radeon") || combined.contains("advanced micro devices")) {
            vendor = Vendor.AMD;
        } else if (combined.contains("intel")) {
            vendor = Vendor.INTEL;
        } else {
            vendor = Vendor.OTHER;
        }

        boolean useFp64 = fp64Capable && !preferFp32;
        long localWorkSize = (vendor == Vendor.NVIDIA) ? 128L : 64L;

        // Never enable -cl-fast-relaxed-math so IEEE-754 terrain parity stays deterministic.
        String buildOpts = useFp64 ? "-DUSE_FP64 -cl-mad-enable" : "-cl-mad-enable";
        if (vendor == Vendor.INTEL && !fp64Capable) {
            buildOpts = "";
        }

        String cacheKey = vendor.name() + "|" + deviceName.trim() + "|" + driverVersion.trim();
        return new Profile(vendor, useFp64, localWorkSize, buildOpts, cacheKey);
    }
}

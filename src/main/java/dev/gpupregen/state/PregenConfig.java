package dev.gpupregen.state;

/**
 * Holds the pending world-creation pregeneration configuration chosen in CreateWorldScreen.
 * The pending flag is armed when a new world is created and consumed exactly once on first launch.
 */
public final class PregenConfig {

    public static final int MIN_RADIUS = 0;
    public static final int MAX_RADIUS = 500;
    public static final int DEFAULT_RADIUS = 65;

    private static int chunkRadius = DEFAULT_RADIUS;
    private static boolean forceCpuFallback = false;
    private static boolean openClFp32 = Boolean.getBoolean("gpupregen.opencl.fp32");
    private static boolean cornerHoist =
            Boolean.parseBoolean(System.getProperty("gpupregen.cornerHoist", "false"));
    private static boolean armedForFirstLaunch = false;

    private PregenConfig() {
    }

    public static int getChunkRadius() {
        return chunkRadius;
    }

    public static void setChunkRadius(int radius) {
        chunkRadius = Math.max(MIN_RADIUS, Math.min(MAX_RADIUS, radius));
    }

    public static boolean isForceCpuFallback() {
        return forceCpuFallback;
    }

    public static void setForceCpuFallback(boolean forceCpu) {
        forceCpuFallback = forceCpu;
    }

    public static boolean isOpenClFp32() {
        return openClFp32;
    }

    /**
     * Corner-hoist kill switch (SuperChunk analysis Sec. 1, ported in
     * {@code ColumnHoistedProgram}): when false, density programs are evaluated exactly
     * as before, with no column slots. Default off; enable with
     * {@code -Dgpupregen.cornerHoist=true}.
     */
    public static boolean isCornerHoistEnabled() {
        return cornerHoist;
    }

    public static void setCornerHoistEnabled(boolean enabled) {
        cornerHoist = enabled;
    }

    public static void setOpenClFp32(boolean fp32) {
        openClFp32 = fp32;
    }

    public static boolean isArmedForFirstLaunch() {
        return armedForFirstLaunch && chunkRadius > 0;
    }

    public static void armForFirstLaunch() {
        armedForFirstLaunch = chunkRadius > 0;
    }

    public static void disarm() {
        armedForFirstLaunch = false;
    }

    public static long computeTotalChunks(int radius) {
        if (radius <= 0) {
            return 0L;
        }
        long side = (2L * radius) + 1L;
        return side * side;
    }

    public static String formatEstimatedDiskSize(long totalChunks) {
        if (totalChunks <= 0) {
            return "0 MB";
        }
        // Full 1.20.1 chunks average ~180 KB compressed on disk in .mca region files.
        double mb = (totalChunks * 180.0) / 1024.0;
        if (mb >= 1024.0) {
            return String.format("%.1f GB", mb / 1024.0);
        }
        return String.format("%.0f MB", mb);
    }
}

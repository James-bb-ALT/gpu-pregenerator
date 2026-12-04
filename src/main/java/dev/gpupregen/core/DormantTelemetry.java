package dev.gpupregen.core;

import dev.gpupregen.GpuPregenMod;

import java.util.concurrent.atomic.LongAdder;

/**
 * Lightweight zero-allocation instrumentation that counts mixin/hook invocations while
 * pregeneration is dormant ({@code !PregenSessionCoordinator.isRunning()}) and supports
 * {@code -Dgpupregen.strictDormant=true} for clean A/B FPS regression testing.
 */
public final class DormantTelemetry {

    private static final boolean STRICT_DORMANT = Boolean.getBoolean("gpupregen.strictDormant");
    private static final boolean PERIODIC_LOG = Boolean.getBoolean("gpupregen.dormantTelemetry");

    private static final LongAdder DFC_FALLBACK_CALLS = new LongAdder();
    private static final LongAdder SURFACE_RULE_CALLS = new LongAdder();
    private static final LongAdder BIOME_WRAP_CALLS = new LongAdder();
    private static final LongAdder CLIMATE_SAMPLE_CALLS = new LongAdder();
    private static final LongAdder CLIENT_TICK_CALLS = new LongAdder();
    private static final LongAdder RENDER_FRAME_CALLS = new LongAdder();

    private static volatile long lastPeriodicLogMs = 0L;

    private DormantTelemetry() {
    }

    public static boolean isStrictDormantBypass() {
        return STRICT_DORMANT && !PregenSessionCoordinator.isRunning();
    }

    public static void recordDfcFallback() {
        if (!PregenSessionCoordinator.isRunning()) {
            DFC_FALLBACK_CALLS.increment();
        }
    }

    public static void recordSurfaceRule() {
        if (!PregenSessionCoordinator.isRunning()) {
            SURFACE_RULE_CALLS.increment();
        }
    }

    public static void recordBiomeWrap() {
        if (!PregenSessionCoordinator.isRunning()) {
            BIOME_WRAP_CALLS.increment();
        }
    }

    public static void recordClimateSample() {
        if (!PregenSessionCoordinator.isRunning()) {
            CLIMATE_SAMPLE_CALLS.increment();
        }
    }

    public static void recordClientTick() {
        if (!PregenSessionCoordinator.isRunning()) {
            CLIENT_TICK_CALLS.increment();
            maybeLogPeriodic();
        }
    }

    public static void recordRenderFrame() {
        if (!PregenSessionCoordinator.isRunning()) {
            RENDER_FRAME_CALLS.increment();
        }
    }

    private static void maybeLogPeriodic() {
        if (!PERIODIC_LOG) {
            return;
        }
        long now = System.currentTimeMillis();
        long prev = lastPeriodicLogMs;
        if (now - prev >= 15_000L && prev == lastPeriodicLogMs) {
            lastPeriodicLogMs = now;
            GpuPregenMod.LOGGER.info("{}", formatSummary());
        }
    }

    public static void reset() {
        DFC_FALLBACK_CALLS.reset();
        SURFACE_RULE_CALLS.reset();
        BIOME_WRAP_CALLS.reset();
        CLIMATE_SAMPLE_CALLS.reset();
        CLIENT_TICK_CALLS.reset();
        RENDER_FRAME_CALLS.reset();
        lastPeriodicLogMs = System.currentTimeMillis();
    }

    public static String formatSummary() {
        return String.format(
                "DormantTelemetry (isRunning=%s, strictDormant=%s): dfcFallback=%d, surfaceRule=%d, biomeWrap=%d, climateSample=%d, clientTicks=%d, renderFrames=%d",
                PregenSessionCoordinator.isRunning(),
                STRICT_DORMANT,
                DFC_FALLBACK_CALLS.sum(),
                SURFACE_RULE_CALLS.sum(),
                BIOME_WRAP_CALLS.sum(),
                CLIMATE_SAMPLE_CALLS.sum(),
                CLIENT_TICK_CALLS.sum(),
                RENDER_FRAME_CALLS.sum());
    }
}

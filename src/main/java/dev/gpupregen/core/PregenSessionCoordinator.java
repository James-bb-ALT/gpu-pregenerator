package dev.gpupregen.core;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.compat.ModpackCompatGuard;
import dev.gpupregen.gpu.ChunkComputeEngine;
import dev.gpupregen.gpu.ComputeEngineFactory;
import dev.gpupregen.state.PregenConfig;
import dev.gpupregen.state.WorldPregenSavedData;
import net.minecraft.core.BlockPos;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraftforge.api.distmarker.Dist;
import net.minecraftforge.event.TickEvent;
import net.minecraftforge.event.server.ServerStartedEvent;
import net.minecraftforge.event.server.ServerStoppingEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;
import net.minecraftforge.fml.loading.FMLEnvironment;

/**
 * Coordinates first-launch pregeneration lifecycle on the integrated server.
 */
public final class PregenSessionCoordinator {

    private static final long POST_PHASE_GRACE_MS = 2500L;
    private static final long POST_PHASE_IDLE_HOLD_MS = 2000L;
    private static final long POST_PHASE_TIMEOUT_MS = 90_000L;

    private static volatile boolean running = false;
    private static volatile boolean cancelRequested = false;
    private static volatile boolean skipWaitRequested = false;
    private static volatile long totalChunks = 0L;
    private static volatile long completedChunks = 0L;
    private static volatile double chunksPerSecond = 0.0;
    private static volatile String activeBackendName = "Detecting...";
    private static volatile long startTimeMs = 0L;
    private static volatile long waitPhaseStartMs = 0L;
    private static volatile long waitPhaseIdleSinceMs = 0L;
    private static volatile int waitDhQueued = 0;
    private static volatile int[] waitDioramaStatus = new int[]{0, 100, 0, 1};
    private static long lastProgressLogMs = 0L;

    private static ServerLevel activeOverworld;
    private static HilbertChunkWorker activeWorker;
    private static ChunkComputeEngine activeComputeEngine;
    private static int activeRadius = 0;

    private PregenSessionCoordinator() {
    }

    @SubscribeEvent
    public static void onServerStarted(ServerStartedEvent event) {
        MinecraftServer server = event.getServer();
        ServerLevel overworld = server.overworld();
        if (overworld == null) {
            return;
        }

        WorldPregenSavedData savedData = WorldPregenSavedData.getOrCreate(overworld);
        String autoRadiusProp = System.getProperty("gpupregen.autotest.radius");
        if (!savedData.isCompleted() && autoRadiusProp != null && !autoRadiusProp.isBlank()) {
            try {
                int autoRadius = Integer.parseInt(autoRadiusProp.trim());
                if (autoRadius > 0) {
                    PregenConfig.setChunkRadius(autoRadius);
                    PregenConfig.armForFirstLaunch();
                }
            } catch (NumberFormatException ignored) {
            }
        }
        if (savedData.isCompleted() || !PregenConfig.isArmedForFirstLaunch()) {
            PregenConfig.disarm();
            return;
        }

        int radius = PregenConfig.getChunkRadius();
        PregenConfig.disarm();
        if (radius <= 0) {
            savedData.markCompleted(0, 0L);
            return;
        }

        BlockPos spawnPos = overworld.getSharedSpawnPos();
        int centerChunkX = (spawnPos.getX() >> 4) + Integer.getInteger("gpupregen.autotest.offsetX", 0);
        int centerChunkZ = (spawnPos.getZ() >> 4) + Integer.getInteger("gpupregen.autotest.offsetZ", 0);

        ModpackCompatGuard.setActivePhase(ModpackCompatGuard.PregenPhase.CHUNKS);
        ModpackCompatGuard.onPregenStart();
        activeComputeEngine = ComputeEngineFactory.createBestAvailable(PregenConfig.isForceCpuFallback());
        activeOverworld = overworld;
        activeRadius = radius;
        activeWorker = new HilbertChunkWorker(overworld, centerChunkX, centerChunkZ, radius, activeComputeEngine);
        totalChunks = activeWorker.getTotalChunks();
        completedChunks = 0L;
        chunksPerSecond = 0.0;
        activeBackendName = activeComputeEngine.getDeviceDescription();
        startTimeMs = System.currentTimeMillis();
        cancelRequested = false;
        skipWaitRequested = false;
        waitPhaseStartMs = 0L;
        waitPhaseIdleSinceMs = 0L;
        StageTimingTracker.reset();
        SurfaceRuleNormalizer.resetStats();
        BiomeColumnAccelerator.resetStats();
        running = true;

        GpuPregenMod.LOGGER.info(
                "Starting first-launch pregeneration: center=({}, {}), radius={} ({} chunks), backend={}",
                centerChunkX, centerChunkZ, radius, totalChunks, activeBackendName);

        if (FMLEnvironment.dist == Dist.CLIENT) {
            try {
                Class.forName("dev.gpupregen.client.ClientProgressOpener").getMethod("open").invoke(null);
            } catch (Throwable t) {
                GpuPregenMod.LOGGER.warn("Failed to open client pregen progress screen: {}", t.toString());
            }
        }
    }

    @SubscribeEvent
    public static void onServerTick(TickEvent.ServerTickEvent event) {
        if (event.phase == TickEvent.Phase.END) {
            pumpStep();
        }
    }

    private static void pumpStep() {
        if (!running) {
            return;
        }

        if (cancelRequested) {
            finalizeAndExit(true);
            return;
        }

        if (activeOverworld != null) {
            for (net.minecraft.server.level.ServerPlayer p : activeOverworld.players()) {
                p.invulnerableTime = Math.max(p.invulnerableTime, 40);
                p.setDeltaMovement(0.0D, 0.0D, 0.0D);
                p.fallDistance = 0.0F;
            }
        }

        ModpackCompatGuard.PregenPhase phase = ModpackCompatGuard.getActivePhase();
        if (phase == ModpackCompatGuard.PregenPhase.CHUNKS) {
            if (activeWorker == null) {
                finalizeAndExit(true);
                return;
            }
            boolean done = false;
            long tickDeadlineNs = System.nanoTime() + 120_000_000L; // 120ms cooperative pump per tick while world render is paused
            do {
                done = activeWorker.step();
                if (done || cancelRequested || !activeWorker.hasPendingDispatchOrInFlight()) {
                    break;
                }
                java.util.concurrent.locks.LockSupport.parkNanos(100_000L);
            } while (System.nanoTime() < tickDeadlineNs);

            completedChunks = activeWorker.getCompletedChunks();

            long nowMs = System.currentTimeMillis();
            long elapsedMs = Math.max(1L, nowMs - startTimeMs);
            chunksPerSecond = (completedChunks * 1000.0) / elapsedMs;
            if (nowMs - lastProgressLogMs >= 5000L) {
                lastProgressLogMs = nowMs;
                GpuPregenMod.LOGGER.info(
                        "Pregen progress: {}/{} chunks ({} chunks/s), cacheSize={}, hits={}, misses={}",
                        completedChunks, totalChunks, String.format("%.2f", chunksPerSecond),
                        GpuDensityCache.size(), GpuDensityCache.getHits(), GpuDensityCache.getMisses());
            }

            if (done) {
                completeChunkPhase();
            }
            return;
        }

        long nowMs = System.currentTimeMillis();
        long phaseElapsedMs = nowMs - waitPhaseStartMs;
        if (phase == ModpackCompatGuard.PregenPhase.DISTANT_HORIZONS) {
            waitDhQueued = ModpackCompatGuard.getDhQueuedCount();
            if (skipWaitRequested || phaseElapsedMs >= POST_PHASE_TIMEOUT_MS) {
                skipWaitRequested = false;
                GpuPregenMod.LOGGER.info("Distant Horizons wait phase ended (queued={}, elapsed={}ms, skipped={}).",
                        waitDhQueued, phaseElapsedMs, phaseElapsedMs < POST_PHASE_TIMEOUT_MS);
                advanceFromDhPhase();
                return;
            }
            if (phaseElapsedMs >= POST_PHASE_GRACE_MS) {
                if (waitDhQueued <= 0) {
                    if (waitPhaseIdleSinceMs == 0L) {
                        waitPhaseIdleSinceMs = nowMs;
                    } else if (nowMs - waitPhaseIdleSinceMs >= POST_PHASE_IDLE_HOLD_MS) {
                        GpuPregenMod.LOGGER.info("Distant Horizons queue drained cleanly in {}ms.", phaseElapsedMs);
                        advanceFromDhPhase();
                    }
                } else {
                    waitPhaseIdleSinceMs = 0L;
                }
            }
            return;
        }

        if (phase == ModpackCompatGuard.PregenPhase.DIORAMA) {
            int[] status = ModpackCompatGuard.getDioramaStatus();
            waitDioramaStatus = status;
            boolean dioramaDone = status[3] == 1;
            if (skipWaitRequested || phaseElapsedMs >= POST_PHASE_TIMEOUT_MS) {
                skipWaitRequested = false;
                GpuPregenMod.LOGGER.info("Diorama wait phase ended (chunksLeft={}, baking={}, elapsed={}ms).",
                        status[0], status[2], phaseElapsedMs);
                finalizeAndExit(false);
                return;
            }
            if (phaseElapsedMs >= POST_PHASE_GRACE_MS) {
                if (dioramaDone) {
                    if (waitPhaseIdleSinceMs == 0L) {
                        waitPhaseIdleSinceMs = nowMs;
                    } else if (nowMs - waitPhaseIdleSinceMs >= POST_PHASE_IDLE_HOLD_MS) {
                        GpuPregenMod.LOGGER.info("Diorama tile baking/import finished cleanly in {}ms.", phaseElapsedMs);
                        finalizeAndExit(false);
                    }
                } else {
                    waitPhaseIdleSinceMs = 0L;
                }
            }
        }
    }

    @SubscribeEvent
    public static void onServerStopping(ServerStoppingEvent event) {
        if (running) {
            finalizeAndExit(true);
        }
        GpuPregenMod.LOGGER.info("{}", DormantTelemetry.formatSummary());
    }

    private static void completeChunkPhase() {
        long finalHits = GpuDensityCache.getHits();
        long finalMisses = GpuDensityCache.getMisses();
        long fullChunkApplied = GpuDensityCache.getFullChunkApplied();
        long colProbesApplied = GpuDensityCache.getColProbeApplied();
        long fastAirCells = GpuDensityCache.getFastAirCells();
        long fastSolidCells = GpuDensityCache.getFastSolidCells();
        long veinGridsApplied = GpuDensityCache.getVeinGridsApplied();
        long fillSliceCancelled = GpuDensityCache.getFillSliceCancelled();
        long doFillAirSkips = GpuDensityCache.getDoFillFastAirSkips();
        long doFillSolidCells = GpuDensityCache.getDoFillFastSolidCells();
        if (activeWorker != null) {
            activeWorker.cleanup();
            completedChunks = activeWorker.getCompletedChunks();
            activeWorker = null;
        }
        if (activeComputeEngine != null) {
            activeComputeEngine.close();
            activeComputeEngine = null;
        }
        if (activeOverworld != null) {
            WorldPregenSavedData savedData = WorldPregenSavedData.getOrCreate(activeOverworld);
            savedData.markCompleted(activeRadius, completedChunks);
        }
        long elapsedMs = Math.max(1L, System.currentTimeMillis() - startTimeMs);
        double avgRate = (completedChunks * 1000.0) / elapsedMs;
        GpuPregenMod.LOGGER.info(
                "First-launch pregeneration completed ({}/{} chunks in {}s, avg {} chunks/s, gpuCacheHits={}, gpuCacheMisses={}, gpuFullChunks={}, gpuColProbes={}, fastAirCells={}, fastSolidCells={}, veinGridsApplied={}, fillSliceCancelled={}, doFillAirSkips={}, doFillSolidCells={})",
                completedChunks,
                totalChunks,
                String.format("%.2f", elapsedMs / 1000.0),
                String.format("%.2f", avgRate),
                finalHits,
                finalMisses,
                fullChunkApplied,
                colProbesApplied,
                fastAirCells,
                fastSolidCells,
                veinGridsApplied,
                fillSliceCancelled,
                doFillAirSkips,
                doFillSolidCells);
        GpuPregenMod.LOGGER.info("Pregen stage breakdown: {}", StageTimingTracker.formatSummary());
        GpuPregenMod.LOGGER.info("Surface rule specialization: {}", SurfaceRuleNormalizer.formatSummary());
        GpuPregenMod.LOGGER.info("Biome column acceleration: {}", BiomeColumnAccelerator.formatSummary());
        if (activeOverworld != null) {
            ChunkParityComparer.runIfConfigured(
                    activeOverworld,
                    activeOverworld.getSharedSpawnPos().getX() >> 4,
                    activeOverworld.getSharedSpawnPos().getZ() >> 4);
        }
        if (Boolean.getBoolean("gpupregen.autotest.halt")) {
            finalizeAndExit(false);
            return;
        }
        if (net.minecraftforge.fml.ModList.get().isLoaded("distanthorizons")) {
            enterDhPhase();
        } else {
            advanceFromDhPhase();
        }
    }

    private static void enterDhPhase() {
        skipWaitRequested = false;
        waitPhaseStartMs = System.currentTimeMillis();
        waitPhaseIdleSinceMs = 0L;
        waitDhQueued = ModpackCompatGuard.getDhQueuedCount();
        ModpackCompatGuard.setActivePhase(ModpackCompatGuard.PregenPhase.DISTANT_HORIZONS);
        ModpackCompatGuard.restoreDhOnly();
        GpuPregenMod.LOGGER.info("Entering sequential post-pregen phase: DISTANT_HORIZONS (queued={}).", waitDhQueued);
    }

    private static void advanceFromDhPhase() {
        if (net.minecraftforge.fml.ModList.get().isLoaded("diorama")) {
            skipWaitRequested = false;
            waitPhaseStartMs = System.currentTimeMillis();
            waitPhaseIdleSinceMs = 0L;
            ModpackCompatGuard.setActivePhase(ModpackCompatGuard.PregenPhase.DIORAMA);
            ModpackCompatGuard.triggerDioramaRescan();
            waitDioramaStatus = ModpackCompatGuard.getDioramaStatus();
            GpuPregenMod.LOGGER.info("Entering sequential post-pregen phase: DIORAMA (chunksLeft={}, baking={}).",
                    waitDioramaStatus[0], waitDioramaStatus[2]);
        } else {
            finalizeAndExit(false);
        }
    }

    private static void finalizeAndExit(boolean cancelled) {
        running = false;
        if (activeWorker != null) {
            activeWorker.cleanup();
            completedChunks = activeWorker.getCompletedChunks();
            activeWorker = null;
        }
        if (activeComputeEngine != null) {
            activeComputeEngine.close();
            activeComputeEngine = null;
        }
        ModpackCompatGuard.onPregenEnd();
        if (cancelled) {
            if (activeOverworld != null) {
                WorldPregenSavedData savedData = WorldPregenSavedData.getOrCreate(activeOverworld);
                savedData.markCompleted(activeRadius, completedChunks);
            }
            long elapsedMs = Math.max(1L, System.currentTimeMillis() - startTimeMs);
            double avgRate = (completedChunks * 1000.0) / elapsedMs;
            GpuPregenMod.LOGGER.info(
                    "First-launch pregeneration cancelled ({}/{} chunks in {}s, avg {} chunks/s)",
                    completedChunks, totalChunks,
                    String.format("%.2f", elapsedMs / 1000.0),
                    String.format("%.2f", avgRate));
        }
        boolean autoHalt = Boolean.getBoolean("gpupregen.autotest.halt");
        var serverToHalt = activeOverworld != null ? activeOverworld.getServer() : null;
        activeOverworld = null;
        if (!cancelled && autoHalt && serverToHalt != null) {
            serverToHalt.halt(false);
        }
    }

    public static void requestCancel() {
        cancelRequested = true;
    }

    public static void skipCurrentWaitPhase() {
        skipWaitRequested = true;
    }

    public static int getWaitDhQueued() {
        return waitDhQueued;
    }

    public static int[] getWaitDioramaStatus() {
        return waitDioramaStatus;
    }

    public static boolean isRunning() {
        return running;
    }

    public static boolean isCancelRequested() {
        return cancelRequested;
    }

    public static long getTotalChunks() {
        return totalChunks;
    }

    public static long getCompletedChunks() {
        return completedChunks;
    }

    public static double getChunksPerSecond() {
        return chunksPerSecond;
    }

    public static String getActiveBackendName() {
        return activeBackendName;
    }

    public static String getFormattedEta() {
        if (!running || chunksPerSecond <= 0.01) {
            return "--:--";
        }
        long remaining = Math.max(0L, totalChunks - completedChunks);
        long seconds = Math.round(remaining / chunksPerSecond);
        long mins = seconds / 60L;
        long secs = seconds % 60L;
        return String.format("%02d:%02d", mins, secs);
    }
}

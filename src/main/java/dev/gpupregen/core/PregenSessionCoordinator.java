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

    private static volatile boolean running = false;
    private static volatile boolean cancelRequested = false;
    private static volatile long totalChunks = 0L;
    private static volatile long completedChunks = 0L;
    private static volatile double chunksPerSecond = 0.0;
    private static volatile String activeBackendName = "Detecting...";
    private static volatile long startTimeMs = 0L;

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
        int centerChunkX = spawnPos.getX() >> 4;
        int centerChunkZ = spawnPos.getZ() >> 4;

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
        if (!running || event.phase != TickEvent.Phase.END || activeWorker == null) {
            return;
        }

        if (cancelRequested) {
            finishSession(true);
            return;
        }

        boolean done = false;
        long tickDeadlineNs = System.nanoTime() + 40_000_000L; // 40ms cooperative pump per server tick
        do {
            done = activeWorker.step();
            if (done || cancelRequested) {
                break;
            }
            Thread.yield();
        } while (System.nanoTime() < tickDeadlineNs);

        completedChunks = activeWorker.getCompletedChunks();

        long elapsedMs = Math.max(1L, System.currentTimeMillis() - startTimeMs);
        chunksPerSecond = (completedChunks * 1000.0) / elapsedMs;

        if (done) {
            finishSession(false);
        }
    }

    @SubscribeEvent
    public static void onServerStopping(ServerStoppingEvent event) {
        if (running) {
            finishSession(true);
        }
    }

    private static void finishSession(boolean cancelled) {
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
        if (activeOverworld != null) {
            WorldPregenSavedData savedData = WorldPregenSavedData.getOrCreate(activeOverworld);
            savedData.markCompleted(activeRadius, completedChunks);
        }
        long elapsedMs = Math.max(1L, System.currentTimeMillis() - startTimeMs);
        double avgRate = (completedChunks * 1000.0) / elapsedMs;
        GpuPregenMod.LOGGER.info(
                "First-launch pregeneration {} ({}/{} chunks in {}s, avg {} chunks/s)",
                cancelled ? "cancelled" : "completed",
                completedChunks,
                totalChunks,
                String.format("%.2f", elapsedMs / 1000.0),
                String.format("%.2f", avgRate));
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

    public static boolean isRunning() {
        return running;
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

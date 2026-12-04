package dev.gpupregen.compat;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.core.PregenSessionCoordinator;
import net.minecraftforge.api.distmarker.Dist;
import net.minecraftforge.fml.ModList;
import net.minecraftforge.fml.loading.FMLEnvironment;

import java.lang.ref.WeakReference;
import java.lang.reflect.Field;
import java.lang.reflect.Method;

/**
 * Coordinates with Optimiz'd FPS modpack peers (Distant Horizons 3.3.3, DH Turbo, SuperChunk, Diorama, EMI)
 * during first-launch pregeneration using safe reflection so there are no hard compile dependencies.
 * Schedules heavy post-pregen work sequentially: Chunks -> Distant Horizons -> Diorama -> EMI/World.
 */
public final class ModpackCompatGuard {

    public enum PregenPhase {
        IDLE,
        CHUNKS,
        DISTANT_HORIZONS,
        DIORAMA
    }

    private static volatile PregenPhase activePhase = PregenPhase.IDLE;
    private static boolean dhPausedByUs = false;
    private static Object dhConfigEntry = null;
    private static Boolean previousDhGenEnabled = null;
    private static volatile boolean emiReloadDeferred = false;

    private static volatile WeakReference<Object> dioramaImportRef = new WeakReference<>(null);
    private static volatile WeakReference<Object> dioramaMapLevelRef = new WeakReference<>(null);

    private ModpackCompatGuard() {
    }

    public static boolean isSuperChunkGpuActive() {
        ModList modList = ModList.get();
        if (modList == null || !modList.isLoaded("superchunk")) {
            return false;
        }
        try {
            Class<?> fmlPaths = Class.forName("net.minecraftforge.fml.loading.FMLPaths");
            Object enumVal = fmlPaths.getField("CONFIGDIR").get(null);
            java.nio.file.Path cfgDir = (java.nio.file.Path) enumVal.getClass().getMethod("get").invoke(enumVal);
            if (cfgDir != null) {
                for (String name : new String[]{"superchunk.toml", "c2me.toml"}) {
                    java.nio.file.Path p = cfgDir.resolve(name);
                    if (java.nio.file.Files.isRegularFile(p)) {
                        String text = java.nio.file.Files.readString(p);
                        if (text.contains("[gpu]") && text.matches("(?s).*\\[gpu\\].*?enabled\\s*=\\s*true.*")) {
                            return true;
                        }
                    }
                }
            }
        } catch (Throwable ignored) {
        }
        return false;
    }

    public static PregenPhase getActivePhase() {
        return activePhase;
    }

    public static void setActivePhase(PregenPhase phase) {
        activePhase = phase;
    }

    public static boolean isPregenBlockingPeers() {
        return activePhase == PregenPhase.CHUNKS
                && PregenSessionCoordinator.isRunning()
                && !PregenSessionCoordinator.isCancelRequested();
    }

    public static boolean isDioramaPaused() {
        return (activePhase == PregenPhase.CHUNKS || activePhase == PregenPhase.DISTANT_HORIZONS)
                && PregenSessionCoordinator.isRunning()
                && !PregenSessionCoordinator.isCancelRequested();
    }

    public static boolean isEmiPaused() {
        return activePhase != PregenPhase.IDLE
                && PregenSessionCoordinator.isRunning()
                && !PregenSessionCoordinator.isCancelRequested();
    }

    public static boolean isWorldRenderSuppressed() {
        return activePhase != PregenPhase.IDLE
                && PregenSessionCoordinator.isRunning()
                && !PregenSessionCoordinator.isCancelRequested();
    }

    public static void registerDioramaImport(Object imp) {
        if (imp != null) {
            dioramaImportRef = new WeakReference<>(imp);
        }
    }

    public static void registerDioramaMapLevel(Object mapLevel) {
        if (mapLevel != null) {
            dioramaMapLevelRef = new WeakReference<>(mapLevel);
        }
    }

    public static void triggerDioramaRescan() {
        Object imp = dioramaImportRef.get();
        if (imp != null) {
            try {
                imp.getClass().getMethod("rescanSoon").invoke(imp);
            } catch (Throwable ignored) {
            }
        }
    }

    public static int getDhQueuedCount() {
        if (!ModList.get().isLoaded("distanthorizons")) {
            return 0;
        }
        try {
            Class<?> mgrCls = Class.forName("com.seibel.distanthorizons.core.api.internal.chunkUpdating.WorldChunkUpdateManager");
            Object inst = mgrCls.getField("INSTANCE").get(null);
            if (inst != null) {
                Object res = mgrCls.getMethod("getTotalQueuedCount").invoke(inst);
                if (res instanceof Integer count) {
                    return count;
                }
            }
        } catch (Throwable ignored) {
        }
        return 0;
    }

    /**
     * Returns {@code [chunksLeft, percentDone, bakingCount, doneFlag (1=idle/finished, 0=busy)]}.
     */
    public static int[] getDioramaStatus() {
        int chunksLeft = 0;
        int percentDone = 100;
        int bakingCount = 0;
        boolean done = true;
        Object imp = dioramaImportRef.get();
        if (imp != null) {
            try {
                Class<?> cls = imp.getClass();
                Object cl = cls.getMethod("chunksLeft").invoke(imp);
                Object pd = cls.getMethod("percentDone").invoke(imp);
                Object idle = cls.getMethod("idle").invoke(imp);
                Object fin = cls.getMethod("finished").invoke(imp);
                if (cl instanceof Integer v) chunksLeft = v;
                if (pd instanceof Integer v) percentDone = v;
                boolean isIdle = Boolean.TRUE.equals(idle);
                boolean isFin = Boolean.TRUE.equals(fin);
                done = isFin || (isIdle && chunksLeft <= 0);
            } catch (Throwable ignored) {
            }
        }
        Object map = dioramaMapLevelRef.get();
        if (map != null) {
            try {
                Object bc = map.getClass().getMethod("bakingCount").invoke(map);
                if (bc instanceof Integer v) {
                    bakingCount = v;
                    if (v > 0) {
                        done = false;
                    }
                }
            } catch (Throwable ignored) {
            }
        }
        return new int[]{chunksLeft, percentDone, bakingCount, done ? 1 : 0};
    }

    public static void markEmiReloadDeferred() {
        if (!emiReloadDeferred) {
            emiReloadDeferred = true;
            GpuPregenMod.LOGGER.info("Deferred EMI recipe/tag reload until GPU pregeneration finishes.");
        }
    }

    private static Method findFirstMethod(Class<?> cls, String primary, String fallback, Class<?>... params)
            throws NoSuchMethodException {
        try {
            return cls.getMethod(primary, params);
        } catch (NoSuchMethodException ignored) {
            return cls.getMethod(fallback, params);
        }
    }

    /**
     * Temporarily pauses Distant Horizons passive distant generation during full-chunk
     * pregeneration to prevent CPU/RAM contention and "Swiss cheese" LOD holes.
     */
    public static void onPregenStart() {
        if (!ModList.get().isLoaded("distanthorizons")) {
            return;
        }
        try {
            Class<?> dhApiClass = Class.forName("com.seibel.distanthorizons.api.DhApi$Delayed");
            Field configsField = dhApiClass.getField("configs");
            Object configs = configsField.get(null);
            if (configs == null) {
                GpuPregenMod.LOGGER.warn("DH API pause skipped: DhApi.Delayed.configs is null");
                return;
            }
            Object worldGenCfg = configs.getClass().getMethod("worldGenerator").invoke(configs);
            if (worldGenCfg == null) {
                GpuPregenMod.LOGGER.warn("DH API pause skipped: worldGenerator() is null");
                return;
            }
            Method enableGenMethod = findFirstMethod(
                    worldGenCfg.getClass(), "enableDistantWorldGeneration", "enableDistantGeneration");
            Object configEntry = enableGenMethod.invoke(worldGenCfg);
            if (configEntry == null) {
                GpuPregenMod.LOGGER.warn("DH API pause skipped: worldGen config entry is null");
                return;
            }
            Method getMethod = findFirstMethod(configEntry.getClass(), "getValue", "get");
            Object current = getMethod.invoke(configEntry);
            if (current instanceof Boolean enabled && enabled) {
                Method setMethod = findFirstMethod(configEntry.getClass(), "setValue", "set", Object.class);
                setMethod.invoke(configEntry, Boolean.FALSE);
                previousDhGenEnabled = Boolean.TRUE;
                dhConfigEntry = configEntry;
                dhPausedByUs = true;
                GpuPregenMod.LOGGER.info("Temporarily paused Distant Horizons distant generation during pregen.");
            }
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.warn("DH API pause failed ({}): {}", t.getClass().getSimpleName(), t.getMessage());
        }
    }

    public static void restoreDhOnly() {
        if (dhPausedByUs && dhConfigEntry != null && previousDhGenEnabled != null) {
            try {
                Class<?> entryCls = dhConfigEntry.getClass();
                try {
                    entryCls.getMethod("clearValue").invoke(dhConfigEntry);
                } catch (NoSuchMethodException ignored) {
                    Method setMethod = findFirstMethod(entryCls, "setValue", "set", Object.class);
                    setMethod.invoke(dhConfigEntry, previousDhGenEnabled);
                }
                GpuPregenMod.LOGGER.info("Restored Distant Horizons distant generation setting.");
            } catch (Throwable t) {
                GpuPregenMod.LOGGER.warn("DH API restore failed ({}): {}", t.getClass().getSimpleName(), t.getMessage());
            } finally {
                dhPausedByUs = false;
                dhConfigEntry = null;
                previousDhGenEnabled = null;
            }
        }
        resetDhTurboProgress();
    }

    /**
     * Clears DH Turbo's cached region-header and batch progress so ExactRefiner
     * immediately discovers chunks newly written by GPU pregeneration.
     */
    public static void resetDhTurboProgress() {
        ModList modList = ModList.get();
        if (modList == null || !modList.isLoaded("dhturbo")) {
            return;
        }
        try {
            Class<?> turboCls = Class.forName("com.pockyl.dhturbo.dh.TurboWorldGenerator");
            Method forget = turboCls.getDeclaredMethod("forgetProgress");
            forget.setAccessible(true);
            forget.invoke(null);
            GpuPregenMod.LOGGER.info("Reset DH Turbo ExactRefiner/SavedChunks progress after chunk pregen.");
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.warn("DH Turbo progress reset skipped ({}): {}", t.getClass().getSimpleName(), t.getMessage());
        }
    }

    /**
     * Restores Distant Horizons settings cleanly after pregeneration finishes or is cancelled,
     * and resumes any deferred EMI recipe reload on the client.
     */
    public static void onPregenEnd() {
        activePhase = PregenPhase.IDLE;
        restoreDhOnly();
        boolean shouldReloadEmi = emiReloadDeferred;
        emiReloadDeferred = false;
        if (shouldReloadEmi && FMLEnvironment.dist == Dist.CLIENT) {
            try {
                Class.forName("dev.gpupregen.client.ClientHooks")
                        .getMethod("resumeDeferredEmiReload")
                        .invoke(null);
            } catch (Throwable t) {
                GpuPregenMod.LOGGER.warn("Failed to resume deferred EMI reload: {}", t.toString());
            }
        }
    }
}

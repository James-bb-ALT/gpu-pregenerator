package dev.gpupregen.compat;

import dev.gpupregen.GpuPregenMod;
import net.minecraftforge.fml.ModList;

import java.lang.reflect.Field;
import java.lang.reflect.Method;

/**
 * Coordinates with Optimiz'd FPS modpack peers (Distant Horizons 3.3.3, DH Turbo, SuperChunk)
 * during first-launch pregeneration using safe reflection so there are no hard compile dependencies.
 */
public final class ModpackCompatGuard {

    private static boolean dhPausedByUs = false;
    private static Object dhDelayedConfigs = null;
    private static Boolean previousDhGenEnabled = null;

    private ModpackCompatGuard() {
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
            Class<?> dhApiClass = Class.forName("com.seibel.distanthorizons.api.DhApi");
            Field delayedField = dhApiClass.getField("Delayed");
            Object delayed = delayedField.get(null);
            if (delayed == null) {
                return;
            }
            Field configsField = delayed.getClass().getField("configs");
            Object configs = configsField.get(delayed);
            if (configs == null) {
                return;
            }
            Method worldGenMethod = configs.getClass().getMethod("worldGenerator");
            Object worldGenCfg = worldGenMethod.invoke(configs);
            if (worldGenCfg == null) {
                return;
            }
            Method enableGenMethod = worldGenCfg.getClass().getMethod("enableDistantGeneration");
            Object configEntry = enableGenMethod.invoke(worldGenCfg);
            if (configEntry == null) {
                return;
            }
            Method getValue = configEntry.getClass().getMethod("get");
            Method setValue = configEntry.getClass().getMethod("set", Object.class);

            Object current = getValue.invoke(configEntry);
            if (current instanceof Boolean enabled && enabled) {
                previousDhGenEnabled = Boolean.TRUE;
                dhDelayedConfigs = configEntry;
                setValue.invoke(configEntry, Boolean.FALSE);
                dhPausedByUs = true;
                GpuPregenMod.LOGGER.info("Temporarily paused Distant Horizons distant generation during pregen.");
            }
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.debug("DH API pause skipped ({}): {}", t.getClass().getSimpleName(), t.getMessage());
        }
    }

    /**
     * Restores Distant Horizons settings cleanly after pregeneration finishes or is cancelled.
     */
    public static void onPregenEnd() {
        if (!dhPausedByUs || dhDelayedConfigs == null || previousDhGenEnabled == null) {
            return;
        }
        try {
            Method setValue = dhDelayedConfigs.getClass().getMethod("set", Object.class);
            setValue.invoke(dhDelayedConfigs, previousDhGenEnabled);
            GpuPregenMod.LOGGER.info("Restored Distant Horizons distant generation setting.");
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.debug("DH API restore skipped: {}", t.getMessage());
        } finally {
            dhPausedByUs = false;
            dhDelayedConfigs = null;
            previousDhGenEnabled = null;
        }
    }
}

package dev.gpupregen;

import com.mojang.logging.LogUtils;
import dev.gpupregen.client.ClientHooks;
import dev.gpupregen.core.PregenSessionCoordinator;
import net.minecraftforge.api.distmarker.Dist;
import net.minecraftforge.common.MinecraftForge;
import net.minecraftforge.fml.DistExecutor;
import net.minecraftforge.fml.common.Mod;
import org.slf4j.Logger;

/**
 * Main entry point for GPU Pregenerator (Forge 1.20.1).
 */
@Mod(GpuPregenMod.MOD_ID)
public final class GpuPregenMod {

    public static final String MOD_ID = "gpu_pregen";
    public static final Logger LOGGER = LogUtils.getLogger();

    public GpuPregenMod() {
        MinecraftForge.EVENT_BUS.register(PregenSessionCoordinator.class);
        DistExecutor.safeRunWhenOn(Dist.CLIENT, () -> ClientHooks::init);
        LOGGER.info("GPU Pregenerator initialized (Forge 1.20.1)");
    }
}

package dev.gpupregen.client;

import dev.gpupregen.core.DormantTelemetry;
import dev.gpupregen.core.PregenSessionCoordinator;
import net.minecraft.client.Minecraft;
import net.minecraftforge.client.event.ScreenEvent;
import net.minecraftforge.common.MinecraftForge;
import net.minecraftforge.event.TickEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/**
 * Client-only Forge event bus registration and persistent progress screen guard
 * so login/receiving transitions cannot dismiss {@link PregenProgressScreen}
 * before first-launch pregeneration completes.
 */
public final class ClientHooks {

    private ClientHooks() {
    }

    public static void init() {
        MinecraftForge.EVENT_BUS.register(CreateWorldPregenHook.class);
        MinecraftForge.EVENT_BUS.register(ClientHooks.class);
    }

    @SubscribeEvent
    public static void onScreenOpening(ScreenEvent.Opening event) {
        if (PregenSessionCoordinator.isRunning()
                && !PregenSessionCoordinator.isCancelRequested()
                && !(event.getNewScreen() instanceof PregenProgressScreen)) {
            event.setNewScreen(new PregenProgressScreen(null));
        }
    }

    @SubscribeEvent
    public static void onClientTick(TickEvent.ClientTickEvent event) {
        if (event.phase != TickEvent.Phase.END) {
            return;
        }
        DormantTelemetry.recordClientTick();
        Minecraft mc = Minecraft.getInstance();
        if (PregenSessionCoordinator.isRunning() && !PregenSessionCoordinator.isCancelRequested()) {
            if (!(mc.screen instanceof PregenProgressScreen)) {
                mc.setScreen(new PregenProgressScreen(null));
            }
        } else if (mc.screen instanceof PregenProgressScreen) {
            mc.setScreen(null);
        }
    }

    public static void resumeDeferredEmiReload() {
        Minecraft mc = Minecraft.getInstance();
        mc.execute(() -> {
            try {
                Class<?> emiCls = Class.forName("dev.emi.emi.runtime.EmiReloadManager");
                emiCls.getMethod("reload").invoke(null);
                dev.gpupregen.GpuPregenMod.LOGGER.info("Resumed deferred EMI recipe/tag reload after pregen.");
            } catch (Throwable t) {
                dev.gpupregen.GpuPregenMod.LOGGER.warn("EMI resume failed: {}", t.toString());
            }
        });
    }
}

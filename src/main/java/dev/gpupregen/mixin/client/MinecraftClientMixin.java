package dev.gpupregen.mixin.client;

import dev.gpupregen.client.PregenProgressScreen;
import dev.gpupregen.compat.ModpackCompatGuard;
import dev.gpupregen.core.PregenSessionCoordinator;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Caps client render FPS to 10 while {@link PregenProgressScreen} is waiting on chunks/DH,
 * and lifts the cap during the {@code DIORAMA} phase so Diorama's OpenGL {@code GpuTileBaker}
 * can run at full GPU speed on the render thread.
 */
@Mixin(Minecraft.class)
public abstract class MinecraftClientMixin {

    @Inject(method = "getFramerateLimit", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onGetFramerateLimit(CallbackInfoReturnable<Integer> cir) {
        if (PregenSessionCoordinator.isRunning()
                && ((Minecraft) (Object) this).screen instanceof PregenProgressScreen) {
            if (ModpackCompatGuard.getActivePhase() == ModpackCompatGuard.PregenPhase.DIORAMA) {
                cir.setReturnValue(240);
            } else {
                cir.setReturnValue(10);
            }
        }
    }
}

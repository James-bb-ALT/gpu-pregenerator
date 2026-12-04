package dev.gpupregen.mixin.compat;

import dev.gpupregen.compat.ModpackCompatGuard;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Pauses DH Turbo's background ExactRefiner and chunk-refinement work while
 * GPU pregeneration is actively generating/writing chunks, preventing concurrent
 * RegionFile reads, duplicate CPU chunk generation, and DH update-queue errors
 * that permanently kill ExactRefiner threads.
 */
@Pseudo
@Mixin(
        targets = "com.pockyl.dhturbo.dh.DhIntegration",
        remap = false
)
public class DhTurboIntegrationMixin {

    @Inject(method = "generationWanted", at = @At("HEAD"), cancellable = true, require = 0)
    private static void gpuPregen$pauseDuringChunkPregen(CallbackInfoReturnable<Boolean> cir) {
        if (ModpackCompatGuard.isPregenBlockingPeers()) {
            cir.setReturnValue(false);
        }
    }
}

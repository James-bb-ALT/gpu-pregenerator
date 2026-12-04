package dev.gpupregen.mixin.compat;

import dev.gpupregen.compat.ModpackCompatGuard;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Guards an already in-flight ExactRefiner batch from submitting chunks to Distant
 * Horizons while GPU pregeneration has paused DH's chunk-update queues, avoiding
 * 10s timeouts or IllegalStateException crashes in ExactRefiner.hand().
 */
@Pseudo
@Mixin(
        targets = "com.pockyl.dhturbo.dh.ExactRefiner",
        remap = false
)
public abstract class DhTurboExactRefinerMixin {

    @Shadow
    abstract void forgetProgress();

    @Inject(method = "hand", at = @At("HEAD"), cancellable = true, require = 0)
    private void gpuPregen$abortInFlightHandDuringPregen(CallbackInfo ci) {
        if (ModpackCompatGuard.isPregenBlockingPeers()) {
            this.forgetProgress();
            ci.cancel();
        }
    }
}

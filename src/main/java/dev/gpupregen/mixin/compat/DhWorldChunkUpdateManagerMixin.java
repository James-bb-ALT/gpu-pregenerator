package dev.gpupregen.mixin.compat;

import dev.gpupregen.compat.ModpackCompatGuard;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Pauses Distant Horizons' chunk-update queue worker while GPU pregeneration is active
 * so DH does not compete for CPU/GPU/VRAM during world pregeneration.
 */
@Pseudo
@Mixin(
        targets = "com.seibel.distanthorizons.core.api.internal.chunkUpdating.WorldChunkUpdateManager",
        remap = false
)
public class DhWorldChunkUpdateManagerMixin {

    @Inject(method = "processEachQueue", at = @At("HEAD"), cancellable = true, require = 0)
    private void gpuPregen$pauseProcessEachQueue(CallbackInfo ci) {
        if (ModpackCompatGuard.isPregenBlockingPeers()) {
            ci.cancel();
        }
    }
}

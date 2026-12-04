package dev.gpupregen.mixin.compat;

import dev.gpupregen.compat.ModpackCompatGuard;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Prevents Distant Horizons from queuing thousands of freshly generated chunks into its
 * update/LOD queues while GPU pregeneration is running.
 */
@Pseudo
@Mixin(
        targets = "com.seibel.distanthorizons.core.api.internal.chunkUpdating.ChunkUpdateQueueManager",
        remap = false
)
public class DhChunkUpdateQueueManagerMixin {

    @Inject(method = "addItemToPreUpdateQueue", at = @At("HEAD"), cancellable = true, require = 0)
    private void gpuPregen$pausePreUpdateQueue(CallbackInfo ci) {
        if (ModpackCompatGuard.isPregenBlockingPeers()) {
            ci.cancel();
        }
    }

    @Inject(method = "addItemToUpdateQueue", at = @At("HEAD"), cancellable = true, require = 0)
    private void gpuPregen$pauseUpdateQueue(CallbackInfo ci) {
        if (ModpackCompatGuard.isPregenBlockingPeers()) {
            ci.cancel();
        }
    }

    @Inject(method = "processQueue", at = @At("HEAD"), cancellable = true, require = 0)
    private void gpuPregen$pauseProcessQueue(CallbackInfo ci) {
        if (ModpackCompatGuard.isPregenBlockingPeers()) {
            ci.cancel();
        }
    }
}

package dev.gpupregen.mixin.compat;

import dev.gpupregen.compat.ModpackCompatGuard;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Defers Minecraft Comes Alive's {@code SpawnQueue.tick} while GPU pregeneration is
 * active so it does not call {@code Level.getChunkAt} on chunks that pregen just unloaded.
 */
@Pseudo
@Mixin(targets = "forge.net.conczin.mca.server.SpawnQueue", remap = false)
public class McaSpawnQueueMixin {

    @Inject(method = "tick", at = @At("HEAD"), cancellable = true, require = 0)
    private void gpuPregen$deferMcaSpawnTick(CallbackInfo ci) {
        if (ModpackCompatGuard.isPregenBlockingPeers()) {
            ci.cancel();
        }
    }
}

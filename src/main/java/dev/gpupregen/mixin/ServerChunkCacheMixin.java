package dev.gpupregen.mixin;

import dev.gpupregen.compat.ModpackCompatGuard;
import net.minecraft.server.level.ServerChunkCache;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Pauses mob spawning, random block ticks, and per-chunk entity/tick work while pregen
 * is running on the pre-loading screen so server ticks do not contend with C2ME/Starlight.
 */
@Mixin(ServerChunkCache.class)
public abstract class ServerChunkCacheMixin {

    @Inject(method = "tickChunks", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$pauseTickChunks(CallbackInfo ci) {
        if (ModpackCompatGuard.isPregenBlockingPeers()) {
            ci.cancel();
        }
    }
}

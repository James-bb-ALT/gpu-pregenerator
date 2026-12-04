package dev.gpupregen.mixin.client;

import dev.gpupregen.compat.ModpackCompatGuard;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Holds Diorama's live tile baking/updates while chunk pregen or Distant Horizons is running.
 */
@Pseudo
@Mixin(targets = "dev.diorama.render.MapLevel", remap = false)
public class DioramaMapLevelMixin {

    @Inject(method = "update", at = @At("HEAD"), cancellable = true, require = 0)
    private void gpuPregen$pauseMapUpdate(CallbackInfo ci) {
        ModpackCompatGuard.registerDioramaMapLevel(this);
        if (ModpackCompatGuard.isDioramaPaused()) {
            ci.cancel();
        }
    }
}

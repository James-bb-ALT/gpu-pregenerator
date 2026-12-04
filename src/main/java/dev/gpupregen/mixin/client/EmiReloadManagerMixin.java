package dev.gpupregen.mixin.client;

import dev.gpupregen.compat.ModpackCompatGuard;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Defers EMI's heavy recipe/tag reload while GPU pregeneration is running, then triggers
 * a clean reload once pregeneration finishes or is cancelled.
 */
@Pseudo
@Mixin(targets = "dev.emi.emi.runtime.EmiReloadManager", remap = false)
public class EmiReloadManagerMixin {

    @Inject(method = {"reload", "reloadTags", "reloadRecipes"}, at = @At("HEAD"), cancellable = true, require = 0)
    private static void gpuPregen$deferEmiReload(CallbackInfo ci) {
        if (ModpackCompatGuard.isEmiPaused()) {
            ModpackCompatGuard.markEmiReloadDeferred();
            ci.cancel();
        }
    }
}

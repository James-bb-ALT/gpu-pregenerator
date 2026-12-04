package dev.gpupregen.mixin.client;

import dev.gpupregen.compat.ModpackCompatGuard;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Holds Diorama's background chunk importer until chunk pregen and Distant Horizons finish,
 * then lets Diorama run alone before entering the world.
 */
@Pseudo
@Mixin(targets = "dev.diorama.render.SavedChunkImport", remap = false)
public class DioramaSavedChunkImportMixin {

    @Inject(
            method = "start(Ldev/diorama/render/MapLevel;Ldev/diorama/data/ChunkSave;Ljava/util/function/Consumer;)Ldev/diorama/render/SavedChunkImport;",
            at = @At("RETURN"),
            require = 0
    )
    private static void gpuPregen$onImportStart(CallbackInfoReturnable<Object> cir) {
        ModpackCompatGuard.registerDioramaImport(cir.getReturnValue());
    }

    @Inject(method = "step", at = @At("HEAD"), cancellable = true, require = 0)
    private void gpuPregen$pauseImportStep(CallbackInfo ci) {
        if (ModpackCompatGuard.isDioramaPaused()) {
            ci.cancel();
        }
    }
}

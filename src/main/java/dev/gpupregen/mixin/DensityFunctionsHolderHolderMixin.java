package dev.gpupregen.mixin;

import net.minecraft.world.level.levelgen.DensityFunctions;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Caches {@link DensityFunctions.HolderHolder#hashCode()} on immutable holder wrapper
 * records so {@code NoiseChunk.wrap(...)} does not recursively re-hash deep modded
 * density trees on every chunk.
 */
@Mixin(DensityFunctions.HolderHolder.class)
public abstract class DensityFunctionsHolderHolderMixin {

    @Unique
    private int gpuPregen$cachedHash;

    @Unique
    private boolean gpuPregen$hasHash;

    @Inject(method = "hashCode", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onHashCodeHead(CallbackInfoReturnable<Integer> cir) {
        if (this.gpuPregen$hasHash) {
            cir.setReturnValue(this.gpuPregen$cachedHash);
        }
    }

    @Inject(method = "hashCode", at = @At("RETURN"))
    private void gpuPregen$onHashCodeReturn(CallbackInfoReturnable<Integer> cir) {
        if (!this.gpuPregen$hasHash) {
            this.gpuPregen$cachedHash = cir.getReturnValueI();
            this.gpuPregen$hasHash = true;
        }
    }
}

package dev.gpupregen.mixin;

import dev.gpupregen.core.GpuDensityCache;
import net.minecraft.world.level.levelgen.NoiseChunk;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.List;

/**
 * Injects GPU-evaluated density cell slices directly into {@link NoiseChunk} when a
 * pure-GPU exact grid is present in {@link GpuDensityCache}, skipping redundant CPU
 * density evaluation while preserving vanilla fallback for complex/Beardifier chunks.
 */
@Mixin(NoiseChunk.class)
public abstract class NoiseChunkMixin {

    @Shadow @Final int cellCountXZ;
    @Shadow @Final int cellCountY;
    @Shadow @Final private int firstCellX;
    @Shadow @Final private int firstCellZ;
    @Shadow @Final List<NoiseChunk.NoiseInterpolator> interpolators;

    @Inject(method = "fillSlice", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onFillSliceHead(boolean isSlice0, int cellX, CallbackInfo ci) {
        if (this.cellCountXZ != 4 || this.interpolators.size() != 1) {
            return;
        }
        int cx = Math.floorDiv(this.firstCellX, 4);
        int cz = Math.floorDiv(this.firstCellZ, 4);
        float[] gpuGrid = GpuDensityCache.peek(cx, cz);
        if (gpuGrid == null) {
            return;
        }
        int localX = cellX - this.firstCellX;
        int strideY = this.cellCountY + 1;
        if (localX < 0 || localX > 4 || gpuGrid.length < 25 * strideY) {
            return;
        }
        NoiseInterpolatorAccessor accessor = (NoiseInterpolatorAccessor) (Object) this.interpolators.get(0);
        double[][] targetSlice = isSlice0 ? accessor.gpuPregen$getSlice0() : accessor.gpuPregen$getSlice1();
        if (targetSlice == null || targetSlice.length < 5 || targetSlice[0].length < strideY) {
            return;
        }
        for (int z = 0; z <= 4; z++) {
            int colOffset = (z * 5 + localX) * strideY;
            double[] dst = targetSlice[z];
            for (int y = 0; y < strideY; y++) {
                dst[y] = gpuGrid[colOffset + y];
            }
        }
        ci.cancel();
    }
}

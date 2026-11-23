package dev.gpupregen.mixin;

import dev.gpupregen.core.GpuDensityCache;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;

/**
 * Consumes precomputed GPU density batches when {@link NoiseBasedChunkGenerator#fillFromNoise}
 * runs on worker threads, ensuring zero leaked cache entries and seamless compatibility with
 * vanilla/modded NoiseChunk pipelines.
 */
@Mixin(NoiseBasedChunkGenerator.class)
public abstract class NoiseBasedChunkGeneratorMixin {

    @Inject(method = "fillFromNoise", at = @At("RETURN"))
    private void gpuPregen$onFillFromNoiseReturn(
            Executor executor,
            Blender blender,
            RandomState randomState,
            StructureManager structureManager,
            ChunkAccess chunk,
            CallbackInfoReturnable<CompletableFuture<ChunkAccess>> cir
    ) {
        if (chunk != null) {
            ChunkPos pos = chunk.getPos();
            GpuDensityCache.consume(pos.x, pos.z);
        }
    }
}

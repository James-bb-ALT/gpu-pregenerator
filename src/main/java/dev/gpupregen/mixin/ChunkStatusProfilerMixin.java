package dev.gpupregen.mixin;

import com.mojang.datafixers.util.Either;
import dev.gpupregen.core.PregenSessionCoordinator;
import dev.gpupregen.core.StageTimingTracker;
import net.minecraft.server.level.ChunkHolder;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ThreadedLevelLightEngine;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.ChunkGenerator;
import net.minecraft.world.level.chunk.ChunkStatus;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplateManager;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.function.Function;

/**
 * Instruments {@link ChunkStatus#generate} while pregeneration is active on the Overworld
 * to break down synchronous submission vs. full completion time per worldgen stage.
 */
@Mixin(ChunkStatus.class)
public abstract class ChunkStatusProfilerMixin {

    @Unique
    private static final ThreadLocal<Long> GPU_PREGEN_START_NS = new ThreadLocal<>();

    @Inject(method = "generate", at = @At("HEAD"))
    private void gpuPregen$onGenerateHead(
            Executor executor,
            ServerLevel level,
            ChunkGenerator generator,
            StructureTemplateManager structureManager,
            ThreadedLevelLightEngine lightEngine,
            Function<ChunkAccess, CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>>> fullChunkStatus,
            List<ChunkAccess> cache,
            CallbackInfoReturnable<CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>>> cir
    ) {
        if (PregenSessionCoordinator.isRunning() && level != null && level.dimension() == Level.OVERWORLD) {
            GPU_PREGEN_START_NS.set(System.nanoTime());
        } else {
            GPU_PREGEN_START_NS.remove();
        }
    }

    @Inject(method = "generate", at = @At("RETURN"))
    private void gpuPregen$onGenerateReturn(
            Executor executor,
            ServerLevel level,
            ChunkGenerator generator,
            StructureTemplateManager structureManager,
            ThreadedLevelLightEngine lightEngine,
            Function<ChunkAccess, CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>>> fullChunkStatus,
            List<ChunkAccess> cache,
            CallbackInfoReturnable<CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>>> cir
    ) {
        Long start = GPU_PREGEN_START_NS.get();
        if (start == null) {
            return;
        }
        GPU_PREGEN_START_NS.remove();
        long startNs = start;
        long syncNs = System.nanoTime() - startNs;
        String stage = ((ChunkStatus) (Object) this).toString();
        StageTimingTracker.recordSync(stage, syncNs);
        CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>> future = cir.getReturnValue();
        if (future != null) {
            future.whenComplete((res, err) -> StageTimingTracker.recordTotal(stage, System.nanoTime() - startNs));
        } else {
            StageTimingTracker.recordTotal(stage, syncNs);
        }
    }
}

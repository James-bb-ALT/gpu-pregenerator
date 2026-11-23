package dev.gpupregen.core;

import com.mojang.datafixers.util.Either;
import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.algo.HilbertChunkPlanner;
import dev.gpupregen.cuda.ParityValidator;
import dev.gpupregen.gpu.ChunkComputeEngine;
import dev.gpupregen.noise.DensityCompiler;
import dev.gpupregen.noise.DensityProgram;
import net.minecraft.server.level.ChunkHolder;
import net.minecraft.server.level.ServerChunkCache;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.TicketType;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.ChunkStatus;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;

import java.util.Comparator;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

/**
 * Drives full-chunk pregeneration in 32x32 region Hilbert order using a bounded
 * sliding window of {@link ChunkStatus#FULL} futures so 500-chunk radii never OOM.
 */
public final class HilbertChunkWorker {

    private static final int MAX_IN_FLIGHT = computeAdaptiveInFlightLimit();
    private static final int SAVE_INTERVAL_CHUNKS = 2048;
    private static final TicketType<ChunkPos> PREGEN_TICKET =
            TicketType.create("gpu_pregen", Comparator.comparingLong(ChunkPos::toLong));

    private static int computeAdaptiveInFlightLimit() {
        long maxHeapMb = Runtime.getRuntime().maxMemory() / (1024L * 1024L);
        int byHeap = (int) Math.max(128L, Math.min(512L, maxHeapMb / 16L));
        int byCores = Math.max(128, Runtime.getRuntime().availableProcessors() * 16);
        return Math.min(byHeap, byCores);
    }

    private final ServerLevel level;
    private final ServerChunkCache chunkSource;
    private final HilbertChunkPlanner planner;
    private final ChunkComputeEngine computeEngine;
    private final DensityProgram finalDensityProgram;
    private final ParityValidator parityValidator = new ParityValidator(64);
    private long dispatchedChunks = 0L;
    private final int minY;
    private final int cellCountY;
    private final Map<ChunkPos, CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>>> inFlight =
            new LinkedHashMap<>();

    private long completedCount = 0L;
    private long lastSaveThreshold = SAVE_INTERVAL_CHUNKS;

    public HilbertChunkWorker(
            ServerLevel level,
            int centerX,
            int centerZ,
            int radius,
            ChunkComputeEngine computeEngine
    ) {
        this.level = level;
        this.chunkSource = level.getChunkSource();
        this.planner = new HilbertChunkPlanner(centerX, centerZ, radius);
        this.computeEngine = computeEngine;
        this.minY = level.getMinBuildHeight();
        this.cellCountY = Math.max(1, (level.getHeight() / 8) + 1);

        DensityProgram compiled = null;
        if (chunkSource.getGenerator() instanceof NoiseBasedChunkGenerator noiseGen) {
            compiled = DensityCompiler.compile(
                    noiseGen.generatorSettings().value().noiseRouter().finalDensity());
            GpuPregenMod.LOGGER.info(
                    "Compiled Overworld finalDensity AST: instructions={}, maxStack={}, pureGpu={}",
                    compiled.getInstructionCount(), compiled.getMaxStackDepth(), compiled.isPureGpuCompatible());
        }
        this.finalDensityProgram = compiled;
    }

    public long getTotalChunks() {
        return planner.getTotalChunks();
    }

    public long getCompletedChunks() {
        return completedCount;
    }

    /**
     * Advances in-flight chunk futures and dispatches new Hilbert-ordered chunks.
     *
     * @return {@code true} when all chunks in the target radius have completed.
     */
    public boolean step() {
        Iterator<Map.Entry<ChunkPos, CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>>>> it =
                inFlight.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<ChunkPos, CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>>> entry = it.next();
            if (entry.getValue().isDone()) {
                ChunkPos pos = entry.getKey();
                chunkSource.removeRegionTicket(PREGEN_TICKET, pos, 0, pos);
                it.remove();
                completedCount++;
            }
        }

        int needed = MAX_IN_FLIGHT - inFlight.size();
        if (needed > 0 && planner.hasNext()) {
            List<HilbertChunkPlanner.ChunkCoord> nextBatch = planner.nextBatch(needed);
            precomputeBatchOnGpu(nextBatch);
            for (HilbertChunkPlanner.ChunkCoord coord : nextBatch) {
                ChunkPos pos = new ChunkPos(coord.x(), coord.z());
                chunkSource.addRegionTicket(PREGEN_TICKET, pos, 0, pos);
                CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>> future =
                        chunkSource.getChunkFuture(coord.x(), coord.z(), ChunkStatus.FULL, true);
                inFlight.put(pos, future);
            }
        }

        // Pump main-thread chunk tasks cooperatively
        int pumped = 0;
        while (pumped < 256 && chunkSource.pollTask()) {
            pumped++;
        }

        if (completedCount >= lastSaveThreshold) {
            chunkSource.save(false);
            lastSaveThreshold += SAVE_INTERVAL_CHUNKS;
        }

        return !planner.hasNext() && inFlight.isEmpty();
    }

    private void precomputeBatchOnGpu(List<HilbertChunkPlanner.ChunkCoord> batch) {
        if (computeEngine == null || finalDensityProgram == null || batch.isEmpty()
                || !computeEngine.getBackendType().isGpuAccelerated()
                || !finalDensityProgram.isPureGpuCompatible()
                || parityValidator.isKernelDisabled()) {
            return;
        }
        int count = batch.size();
        int[] xs = new int[count];
        int[] zs = new int[count];
        for (int i = 0; i < count; i++) {
            xs[i] = batch.get(i).x();
            zs[i] = batch.get(i).z();
        }
        float[] flat = computeEngine.evaluateDensityBatch(finalDensityProgram, xs, zs, minY, 8, cellCountY);
        int pointsPerChunk = 25 * cellCountY;
        if (flat != null && flat.length >= count * pointsPerChunk) {
            for (int i = 0; i < count; i++) {
                float[] slice = new float[pointsPerChunk];
                System.arraycopy(flat, i * pointsPerChunk, slice, 0, pointsPerChunk);
                long idx = dispatchedChunks++;
                if (finalDensityProgram.isPureGpuCompatible() && parityValidator.shouldSample(idx)) {
                    if (!parityValidator.verifyChunk(finalDensityProgram, xs[i], zs[i], minY, 8, cellCountY, slice, 1e-4f)) {
                        return;
                    }
                }
                GpuDensityCache.put(xs[i], zs[i], slice);
            }
        }
    }

    public void cleanup() {
        for (ChunkPos pos : inFlight.keySet()) {
            chunkSource.removeRegionTicket(PREGEN_TICKET, pos, 0, pos);
        }
        inFlight.clear();
        GpuDensityCache.clear();
        chunkSource.save(false);
    }
}

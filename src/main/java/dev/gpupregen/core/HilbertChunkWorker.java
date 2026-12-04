package dev.gpupregen.core;

import com.mojang.datafixers.util.Either;
import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.algo.HilbertChunkPlanner;
import dev.gpupregen.cuda.ParityValidator;
import dev.gpupregen.gpu.ChunkComputeEngine;
import dev.gpupregen.mixin.ChunkMapAccessor;
import dev.gpupregen.mixin.ServerChunkCacheAccessor;
import dev.gpupregen.noise.DensityCompiler;
import dev.gpupregen.noise.DensityProgram;
import dev.gpupregen.noise.VeinProgramExtractor;
import net.minecraft.server.level.ChunkHolder;
import net.minecraft.server.level.ServerChunkCache;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.TicketType;
import net.minecraft.util.Mth;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.ChunkStatus;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.NoiseSettings;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * Drives full-chunk pregeneration in 32x32 region Hilbert order using a bounded
 * sliding window of {@link ChunkStatus#FULL} futures, overlapping asynchronous
 * CUDA density batch precomputation on {@code GpuPregen-CudaWorker} with C2ME workers.
 */
public final class HilbertChunkWorker {

    private static final int MAX_IN_FLIGHT = computeAdaptiveInFlightLimit();
    private static final int SAVE_INTERVAL_CHUNKS = 2048;
    private static final int GPU_MICRO_BATCH = 256;
    private static final int MAX_CACHED_GPU_CHUNKS = 1024;
    private static final TicketType<ChunkPos> PREGEN_TICKET =
            TicketType.create("gpu_pregen", Comparator.comparingLong(ChunkPos::toLong));

    private static int computeAdaptiveInFlightLimit() {
        long maxHeapMb = Runtime.getRuntime().maxMemory() / (1024L * 1024L);
        return (int) Math.max(128L, Math.min(256L, maxHeapMb / 32L));
    }

    private final ServerLevel level;
    private final ServerChunkCache chunkSource;
    private final HilbertChunkPlanner planner;
    private final int centerX;
    private final int centerZ;
    private final int radius;
    private final ChunkComputeEngine computeEngine;
    private final DensityProgram finalDensityProgram;
    private volatile VeinProgramExtractor.VeinPlan veinPlan;
    private final ParityValidator parityValidator = new ParityValidator(64);
    private long dispatchedChunks = 0L;
    private final int minY;
    private final int cellHeight;
    private final int cellCountY;
    private final Map<ChunkPos, CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>>> inFlight =
            new LinkedHashMap<>();
    private final Map<ChunkPos, Long> inFlightDispatchedMs = new LinkedHashMap<>();

    private final boolean useAsyncGpu;
    private final ConcurrentLinkedQueue<HilbertChunkPlanner.ChunkCoord> readyInteriorQueue =
            new ConcurrentLinkedQueue<>();
    private volatile boolean gpuProducerStopped = false;
    private volatile boolean gpuProducerDone = false;
    private Thread gpuProducerThread;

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
        this.centerX = centerX;
        this.centerZ = centerZ;
        this.radius = radius;
        this.computeEngine = computeEngine;

        int resolvedMinY = level.getMinBuildHeight();
        int resolvedCellHeight = 8;
        int resolvedCellCountY = Math.max(1, (level.getHeight() / 8) + 1);
        DensityProgram compiled = null;
        net.minecraft.world.level.levelgen.DensityFunction vanillaFinalDensity = null;
        VeinProgramExtractor.VeinPlan compiledVeinPlan = VeinProgramExtractor.VeinPlan.EMPTY;
        if (chunkSource.getGenerator() instanceof NoiseBasedChunkGenerator nbcg) {
            NoiseSettings ns = nbcg.generatorSettings().value().noiseSettings().clampToHeightAccessor(level);
            resolvedMinY = ns.minY();
            resolvedCellHeight = Math.max(1, ns.getCellHeight());
            resolvedCellCountY = Math.max(1, Mth.floorDiv(ns.height(), resolvedCellHeight) + 1);
            NoiseRouter router = chunkSource.randomState().router();
            vanillaFinalDensity = router.finalDensity();
            compiled = DensityCompiler.compile(vanillaFinalDensity);
            compiledVeinPlan = VeinProgramExtractor.extract(router.veinToggle(), router.veinRidged());
        }
        this.minY = resolvedMinY;
        this.cellHeight = resolvedCellHeight;
        this.cellCountY = resolvedCellCountY;
        GpuDensityCache.setCellHeight(this.cellHeight);

        boolean canUseGpu = computeEngine != null
                && compiled != null
                && vanillaFinalDensity != null
                && computeEngine.getBackendType().isGpuAccelerated()
                && compiled.isPureGpuCompatible();
        if (canUseGpu) {
            boolean oracleOk = this.parityValidator.verifyAgainstVanillaOracle(
                    "finalDensity", vanillaFinalDensity, compiled, computeEngine,
                    this.minY, this.cellHeight, this.cellCountY, 1e-3D, true);
            if (!oracleOk) {
                canUseGpu = false;
                compiledVeinPlan = VeinProgramExtractor.VeinPlan.EMPTY;
            } else if (compiledVeinPlan.isActive()) {
                DensityProgram[] vp = compiledVeinPlan.programs();
                net.minecraft.world.level.levelgen.DensityFunction[] vOrig = compiledVeinPlan.originalInners();
                boolean veinsOk = (vOrig != null && vOrig.length == vp.length);
                if (veinsOk) {
                    for (int k = 0; k < vp.length; k++) {
                        if (!this.parityValidator.verifyAgainstVanillaOracle(
                                "vein[" + k + "]", vOrig[k], vp[k], computeEngine,
                                this.minY, this.cellHeight, this.cellCountY, 1e-3D, false)) {
                            veinsOk = false;
                            break;
                        }
                    }
                }
                if (!veinsOk) {
                    compiledVeinPlan = VeinProgramExtractor.VeinPlan.EMPTY;
                }
            }
        }

        this.veinPlan = compiledVeinPlan;
        GpuDensityCache.setVeinPlan(this.veinPlan);
        if (compiled != null) {
            GpuPregenMod.LOGGER.info(
                    "Compiled Overworld finalDensity AST: instructions={}, maxStack={}, pureGpu={}, minY={}, cellHeight={}, cellCountY={}",
                    compiled.getInstructionCount(), compiled.getMaxStackDepth(), compiled.isPureGpuCompatible(),
                    this.minY, this.cellHeight, this.cellCountY);
        }
        if (this.veinPlan.isActive()) {
            StringBuilder veinInsts = new StringBuilder();
            for (int i = 0; i < this.veinPlan.programs().length; i++) {
                if (i > 0) veinInsts.append(',');
                veinInsts.append(this.veinPlan.programs()[i].getInstructionCount());
            }
            GpuPregenMod.LOGGER.info(
                    "Compiled Overworld vein interpolators: active=true, count={}, veinToggleSlot={}, instructions=[{}]",
                    this.veinPlan.programs().length, this.veinPlan.veinToggleSlot(), veinInsts);
        } else {
            GpuPregenMod.LOGGER.info("Compiled Overworld vein interpolators: active=false");
        }
        this.finalDensityProgram = compiled;

        this.useAsyncGpu = canUseGpu;
        if (this.useAsyncGpu) {
            this.gpuProducerThread = new Thread(this::runAsyncGpuProducer, "GpuPregen-CudaWorker");
            this.gpuProducerThread.setDaemon(true);
            this.gpuProducerThread.start();
        } else {
            this.gpuProducerDone = true;
        }
    }

    private void waitForCacheBackpressure() {
        while (!gpuProducerStopped && readyInteriorQueue.size() >= MAX_CACHED_GPU_CHUNKS) {
            java.util.concurrent.locks.LockSupport.parkNanos(2_000_000L);
        }
    }

    public boolean hasPendingDispatchOrInFlight() {
        return !inFlight.isEmpty() || !readyInteriorQueue.isEmpty();
    }

    private void runAsyncGpuProducer() {
        try {
            while (!gpuProducerStopped && planner.hasNext()) {
                waitForCacheBackpressure();
                if (gpuProducerStopped) {
                    break;
                }
                List<HilbertChunkPlanner.ChunkCoord> batch = planner.nextBatch(GPU_MICRO_BATCH);
                if (batch.isEmpty()) {
                    break;
                }
                if (!gpuProducerStopped && !parityValidator.isKernelDisabled()) {
                    precomputeBatchOnGpu(batch);
                }
                readyInteriorQueue.addAll(batch);
            }
            if (!gpuProducerStopped && !parityValidator.isKernelDisabled()) {
                precomputeBorderRingOnGpu(4);
            }
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.error("Async CUDA producer encountered error", t);
        } finally {
            gpuProducerDone = true;
        }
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
        long nowMs = System.currentTimeMillis();
        ChunkStatus targetStatus = "SURFACE".equalsIgnoreCase(System.getProperty("gpupregen.parityStatus"))
                ? ChunkStatus.SURFACE
                : ChunkStatus.FULL;
        List<ChunkPos> stallRequeue = null;

        Iterator<Map.Entry<ChunkPos, CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>>>> it =
                inFlight.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<ChunkPos, CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>>> entry = it.next();
            ChunkPos pos = entry.getKey();
            if (entry.getValue().isDone()
                    || (targetStatus == ChunkStatus.FULL && chunkSource.getChunkNow(pos.x, pos.z) != null)) {
                chunkSource.removeRegionTicket(PREGEN_TICKET, pos, 0, pos);
                it.remove();
                inFlightDispatchedMs.remove(pos);
                completedCount++;
            } else {
                long since = inFlightDispatchedMs.getOrDefault(pos, nowMs);
                if (nowMs - since >= 10_000L) {
                    if (stallRequeue == null) {
                        stallRequeue = new ArrayList<>();
                    }
                    stallRequeue.add(pos);
                }
            }
        }

        if (stallRequeue != null && !stallRequeue.isEmpty()) {
            for (ChunkPos pos : stallRequeue) {
                chunkSource.addRegionTicket(PREGEN_TICKET, pos, 0, pos);
            }
            ((ServerChunkCacheAccessor) chunkSource).gpuPregen$runDistanceManagerUpdates();
            for (ChunkPos pos : stallRequeue) {
                inFlight.put(pos, chunkSource.getChunkFuture(pos.x, pos.z, targetStatus, true));
                inFlightDispatchedMs.put(pos, nowMs);
            }
            GpuPregenMod.LOGGER.warn("Pregen watchdog re-queued {} stalled in-flight chunks.", stallRequeue.size());
        }

        int needed = MAX_IN_FLIGHT - inFlight.size();
        if (needed > 0) {
            List<HilbertChunkPlanner.ChunkCoord> nextBatch = pollDispatchBatch(needed);
            if (!nextBatch.isEmpty()) {
                for (HilbertChunkPlanner.ChunkCoord coord : nextBatch) {
                    ChunkPos pos = new ChunkPos(coord.x(), coord.z());
                    chunkSource.addRegionTicket(PREGEN_TICKET, pos, 0, pos);
                }
                ((ServerChunkCacheAccessor) chunkSource).gpuPregen$runDistanceManagerUpdates();
                for (HilbertChunkPlanner.ChunkCoord coord : nextBatch) {
                    ChunkPos pos = new ChunkPos(coord.x(), coord.z());
                    CompletableFuture<Either<ChunkAccess, ChunkHolder.ChunkLoadingFailure>> future =
                            chunkSource.getChunkFuture(coord.x(), coord.z(), targetStatus, true);
                    inFlight.put(pos, future);
                    inFlightDispatchedMs.put(pos, nowMs);
                }
            }
        }

        // Pump main-thread chunk tasks cooperatively
        int pumped = 0;
        while (pumped < 2048 && chunkSource.pollTask()) {
            pumped++;
        }

        if (completedCount >= lastSaveThreshold) {
            chunkSource.save(false);
            lastSaveThreshold += SAVE_INTERVAL_CHUNKS;
        }

        boolean producerFinished = useAsyncGpu ? (gpuProducerDone && readyInteriorQueue.isEmpty()) : !planner.hasNext();
        return producerFinished && inFlight.isEmpty();
    }

    private List<HilbertChunkPlanner.ChunkCoord> pollDispatchBatch(int needed) {
        if (useAsyncGpu) {
            int maxPoll = Math.min(needed, 64);
            List<HilbertChunkPlanner.ChunkCoord> batch = new ArrayList<>(Math.min(maxPoll, 128));
            for (int i = 0; i < maxPoll; i++) {
                HilbertChunkPlanner.ChunkCoord c = readyInteriorQueue.poll();
                if (c == null) {
                    break;
                }
                batch.add(c);
            }
            return batch;
        }
        int minBatch = Math.min(64, Math.max(16, MAX_IN_FLIGHT / 8));
        boolean shouldDispatch = needed >= minBatch
                || (inFlight.isEmpty() && planner.hasNext())
                || (inFlight.size() < minBatch && planner.hasNext());
        if (shouldDispatch && planner.hasNext()) {
            return planner.nextBatch(Math.min(needed, 256));
        }
        return List.of();
    }

    private void precomputeBatchOnGpu(List<HilbertChunkPlanner.ChunkCoord> batch) {
        if (gpuProducerStopped || computeEngine == null || finalDensityProgram == null || batch.isEmpty()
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
        float[] flat = computeEngine.evaluateDensityBatch(finalDensityProgram, xs, zs, minY, cellHeight, cellCountY);
        int pointsPerChunk = 25 * cellCountY;
        if (flat != null && flat.length >= count * pointsPerChunk) {
            float[][] extraFlats = null;
            if (veinPlan.isActive()) {
                int veinCount = veinPlan.programs().length;
                float[][] candidate = new float[veinCount][];
                boolean allOk = true;
                for (int k = 0; k < veinCount; k++) {
                    if (gpuProducerStopped) {
                        return;
                    }
                    float[] vf = computeEngine.evaluateDensityBatch(veinPlan.programs()[k], xs, zs, minY, cellHeight, cellCountY);
                    if (vf == null || vf.length < count * pointsPerChunk) {
                        allOk = false;
                        break;
                    }
                    candidate[k] = vf;
                }
                if (allOk) {
                    extraFlats = candidate;
                }
            }

            for (int i = 0; i < count; i++) {
                if (gpuProducerStopped) {
                    return;
                }
                float[] slice = new float[pointsPerChunk];
                System.arraycopy(flat, i * pointsPerChunk, slice, 0, pointsPerChunk);
                float[][] chunkExtras = null;
                if (extraFlats != null) {
                    chunkExtras = new float[extraFlats.length][pointsPerChunk];
                    for (int k = 0; k < extraFlats.length; k++) {
                        System.arraycopy(extraFlats[k], i * pointsPerChunk, chunkExtras[k], 0, pointsPerChunk);
                    }
                }
                long idx = dispatchedChunks++;
                if (finalDensityProgram.isPureGpuCompatible() && parityValidator.shouldSample(idx)) {
                    if (!parityValidator.verifyChunk(finalDensityProgram, xs[i], zs[i], minY, cellHeight, cellCountY, slice, 1e-4f)) {
                        return;
                    }
                    if (chunkExtras != null) {
                        DensityProgram[] veinPrograms = veinPlan.programs();
                        for (int k = 0; k < veinPrograms.length; k++) {
                            if (!parityValidator.verifyChunk(veinPrograms[k], xs[i], zs[i], minY, cellHeight, cellCountY, chunkExtras[k], 1e-4f)) {
                                return;
                            }
                        }
                    }
                }
                GpuDensityCache.put(xs[i], zs[i], slice, chunkExtras);
            }
        }
    }

    private void precomputeBorderRingOnGpu(int margin) {
        if (gpuProducerStopped || computeEngine == null || finalDensityProgram == null
                || !computeEngine.getBackendType().isGpuAccelerated()
                || !finalDensityProgram.isPureGpuCompatible()
                || parityValidator.isKernelDisabled()) {
            return;
        }
        int outer = radius + margin;
        ArrayList<HilbertChunkPlanner.ChunkCoord> batch = new ArrayList<>(GPU_MICRO_BATCH);
        for (int dx = -outer; dx <= outer && !gpuProducerStopped; dx++) {
            for (int dz = -outer; dz <= outer && !gpuProducerStopped; dz++) {
                if (Math.abs(dx) <= radius && Math.abs(dz) <= radius) {
                    continue;
                }
                int cx = centerX + dx;
                int cz = centerZ + dz;
                if (GpuDensityCache.peek(cx, cz) != null) {
                    continue;
                }
                batch.add(new HilbertChunkPlanner.ChunkCoord(cx, cz));
                if (batch.size() >= GPU_MICRO_BATCH) {
                    waitForCacheBackpressure();
                    if (gpuProducerStopped) {
                        return;
                    }
                    precomputeBatchOnGpu(batch);
                    batch.clear();
                }
            }
        }
        if (!batch.isEmpty() && !gpuProducerStopped) {
            precomputeBatchOnGpu(batch);
        }
    }

    public void cleanup() {
        gpuProducerStopped = true;
        if (gpuProducerThread != null) {
            try {
                gpuProducerThread.join(2000L);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
            gpuProducerThread = null;
        }
        readyInteriorQueue.clear();
        for (ChunkPos pos : inFlight.keySet()) {
            chunkSource.removeRegionTicket(PREGEN_TICKET, pos, 0, pos);
        }
        inFlight.clear();
        GpuDensityCache.clear();
        chunkSource.save(false);
    }
}

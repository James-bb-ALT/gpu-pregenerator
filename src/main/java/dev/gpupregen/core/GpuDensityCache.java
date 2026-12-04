package dev.gpupregen.core;

import dev.gpupregen.noise.VeinProgramExtractor;
import net.minecraft.world.level.ChunkPos;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Thread-safe cache of GPU-evaluated density grids keyed by {@link ChunkPos#toLong()}.
 * Stores the primary {@code finalDensity} grid plus any offloaded vein interpolator grids,
 * along with runtime counters for pregeneration telemetry.
 */
public final class GpuDensityCache {

    public record Entry(float[] finalGrid, float[][] extraGrids) {
    }

    private static final ConcurrentHashMap<Long, Entry> CACHE = new ConcurrentHashMap<>();
    private static final AtomicLong CACHE_HITS = new AtomicLong(0L);
    private static final AtomicLong CACHE_MISSES = new AtomicLong(0L);
    private static final AtomicLong GPU_FULL_CHUNK_APPLIED = new AtomicLong(0L);
    private static final AtomicLong GPU_COL_PROBE_APPLIED = new AtomicLong(0L);
    private static final AtomicLong GPU_VEIN_GRIDS_APPLIED = new AtomicLong(0L);
    private static final AtomicLong GPU_FILLSLICE_CANCELLED = new AtomicLong(0L);
    private static final AtomicLong GPU_DOFILL_FAST_AIR_SKIPS = new AtomicLong(0L);
    private static final AtomicLong GPU_DOFILL_FAST_SOLID_CELLS = new AtomicLong(0L);
    private static final AtomicLong GPU_FAST_AIR_CELLS = new AtomicLong(0L);
    private static final AtomicLong GPU_FAST_SOLID_CELLS = new AtomicLong(0L);
    private static volatile int activeCellHeight = 8;
    private static volatile VeinProgramExtractor.VeinPlan activeVeinPlan = VeinProgramExtractor.VeinPlan.EMPTY;

    private GpuDensityCache() {
    }

    public static void put(int cx, int cz, float[] densities) {
        put(cx, cz, densities, null);
    }

    public static void put(int cx, int cz, float[] finalGrid, float[][] extraGrids) {
        if (finalGrid != null && finalGrid.length > 0) {
            CACHE.put(ChunkPos.asLong(cx, cz), new Entry(finalGrid, extraGrids));
        }
    }

    public static Entry peekEntry(int cx, int cz) {
        return CACHE.get(ChunkPos.asLong(cx, cz));
    }

    public static float[] peek(int cx, int cz) {
        Entry entry = CACHE.get(ChunkPos.asLong(cx, cz));
        return entry != null ? entry.finalGrid() : null;
    }

    public static float[] consume(int cx, int cz) {
        Entry entry = CACHE.remove(ChunkPos.asLong(cx, cz));
        if (entry != null) {
            CACHE_HITS.incrementAndGet();
            return entry.finalGrid();
        }
        CACHE_MISSES.incrementAndGet();
        return null;
    }

    public static int size() {
        return CACHE.size();
    }

    public static long getHits() {
        return CACHE_HITS.get();
    }

    public static long getMisses() {
        return CACHE_MISSES.get();
    }

    public static void recordFullChunkApplied() {
        GPU_FULL_CHUNK_APPLIED.incrementAndGet();
    }

    public static void recordColProbeApplied() {
        GPU_COL_PROBE_APPLIED.incrementAndGet();
    }

    public static void recordVeinGridsApplied() {
        GPU_VEIN_GRIDS_APPLIED.incrementAndGet();
    }

    public static void recordFillSliceCancelled() {
        GPU_FILLSLICE_CANCELLED.incrementAndGet();
    }

    public static void recordDoFillFastAirSkip() {
        GPU_DOFILL_FAST_AIR_SKIPS.incrementAndGet();
    }

    public static void recordDoFillFastSolidCell() {
        GPU_DOFILL_FAST_SOLID_CELLS.incrementAndGet();
    }

    public static long getFullChunkApplied() {
        return GPU_FULL_CHUNK_APPLIED.get();
    }

    public static long getColProbeApplied() {
        return GPU_COL_PROBE_APPLIED.get();
    }

    public static long getVeinGridsApplied() {
        return GPU_VEIN_GRIDS_APPLIED.get();
    }

    public static long getFillSliceCancelled() {
        return GPU_FILLSLICE_CANCELLED.get();
    }

    public static long getDoFillFastAirSkips() {
        return GPU_DOFILL_FAST_AIR_SKIPS.get();
    }

    public static long getDoFillFastSolidCells() {
        return GPU_DOFILL_FAST_SOLID_CELLS.get();
    }

    public static void setCellHeight(int cellHeight) {
        activeCellHeight = Math.max(1, cellHeight);
    }

    public static int getCellHeight() {
        return activeCellHeight;
    }

    public static void setVeinPlan(VeinProgramExtractor.VeinPlan plan) {
        activeVeinPlan = plan != null ? plan : VeinProgramExtractor.VeinPlan.EMPTY;
    }

    public static VeinProgramExtractor.VeinPlan getVeinPlan() {
        return activeVeinPlan;
    }

    public static void recordFastAirCell() {
        GPU_FAST_AIR_CELLS.incrementAndGet();
    }

    public static void recordFastSolidCell() {
        GPU_FAST_SOLID_CELLS.incrementAndGet();
    }

    public static long getFastAirCells() {
        return GPU_FAST_AIR_CELLS.get();
    }

    public static long getFastSolidCells() {
        return GPU_FAST_SOLID_CELLS.get();
    }

    public static void clear() {
        CACHE.clear();
        CACHE_HITS.set(0L);
        CACHE_MISSES.set(0L);
        GPU_FULL_CHUNK_APPLIED.set(0L);
        GPU_COL_PROBE_APPLIED.set(0L);
        GPU_VEIN_GRIDS_APPLIED.set(0L);
        GPU_FILLSLICE_CANCELLED.set(0L);
        GPU_DOFILL_FAST_AIR_SKIPS.set(0L);
        GPU_DOFILL_FAST_SOLID_CELLS.set(0L);
        GPU_FAST_AIR_CELLS.set(0L);
        GPU_FAST_SOLID_CELLS.set(0L);
        activeVeinPlan = VeinProgramExtractor.VeinPlan.EMPTY;
    }
}

package dev.gpupregen.core;

import net.minecraft.world.level.ChunkPos;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Thread-safe cache of GPU-evaluated density grids keyed by {@link ChunkPos#toLong()}.
 * Entries are produced in batches by {@link HilbertChunkWorker} and consumed by
 * {@code NoiseBasedChunkGenerator} worker threads.
 */
public final class GpuDensityCache {

    private static final ConcurrentHashMap<Long, float[]> CACHE = new ConcurrentHashMap<>();
    private static final AtomicLong CACHE_HITS = new AtomicLong(0L);
    private static final AtomicLong CACHE_MISSES = new AtomicLong(0L);

    private GpuDensityCache() {
    }

    public static void put(int cx, int cz, float[] densities) {
        if (densities != null && densities.length > 0) {
            CACHE.put(ChunkPos.asLong(cx, cz), densities);
        }
    }

    public static float[] peek(int cx, int cz) {
        return CACHE.get(ChunkPos.asLong(cx, cz));
    }

    public static float[] consume(int cx, int cz) {
        float[] data = CACHE.remove(ChunkPos.asLong(cx, cz));
        if (data != null) {
            CACHE_HITS.incrementAndGet();
        } else {
            CACHE_MISSES.incrementAndGet();
        }
        return data;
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

    public static void clear() {
        CACHE.clear();
        CACHE_HITS.set(0L);
        CACHE_MISSES.set(0L);
    }
}

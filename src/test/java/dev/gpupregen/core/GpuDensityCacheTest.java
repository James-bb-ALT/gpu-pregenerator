package dev.gpupregen.core;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

class GpuDensityCacheTest {

    @Test
    void storesAndConsumesDensitySlicesCleanly() {
        GpuDensityCache.clear();
        float[] slice = new float[]{1.0f, -0.5f, 0.25f};
        GpuDensityCache.put(12, -34, slice);
        assertEquals(1, GpuDensityCache.size());

        float[] consumed = GpuDensityCache.consume(12, -34);
        assertArrayEquals(slice, consumed);
        assertEquals(0, GpuDensityCache.size());
        assertEquals(1L, GpuDensityCache.getHits());

        assertNull(GpuDensityCache.consume(12, -34));
        assertEquals(1L, GpuDensityCache.getMisses());
        GpuDensityCache.clear();
    }
}

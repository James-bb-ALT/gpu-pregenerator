package dev.gpupregen.algo;

import org.junit.jupiter.api.Test;

import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HilbertChunkPlannerTest {

    @Test
    void emitsExactUniqueChunksWithinRadius() {
        int centerX = 10;
        int centerZ = -5;
        int radius = 35; // Spans multiple 32x32 .mca regions
        HilbertChunkPlanner planner = new HilbertChunkPlanner(centerX, centerZ, radius);

        long expectedTotal = (2L * radius + 1L) * (2L * radius + 1L);
        assertEquals(expectedTotal, planner.getTotalChunks());

        Set<HilbertChunkPlanner.ChunkCoord> seen = new HashSet<>();
        while (planner.hasNext()) {
            List<HilbertChunkPlanner.ChunkCoord> batch = planner.nextBatch(128);
            assertFalse(batch.isEmpty());
            for (HilbertChunkPlanner.ChunkCoord c : batch) {
                assertTrue(Math.abs(c.x() - centerX) <= radius);
                assertTrue(Math.abs(c.z() - centerZ) <= radius);
                assertTrue(seen.add(c), "Duplicate chunk emitted: " + c);
            }
        }
        assertEquals(expectedTotal, seen.size());
    }

    @Test
    void hilbertCurveCovers32x32RegionBijectively() {
        Set<String> coords = new HashSet<>();
        for (int d = 0; d < 1024; d++) {
            int[] xy = HilbertChunkPlanner.hilbertD2XY(32, d);
            assertTrue(xy[0] >= 0 && xy[0] < 32);
            assertTrue(xy[1] >= 0 && xy[1] < 32);
            assertTrue(coords.add(xy[0] + "," + xy[1]));
        }
        assertEquals(1024, coords.size());
    }
}

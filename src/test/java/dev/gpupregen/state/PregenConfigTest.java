package dev.gpupregen.state;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PregenConfigTest {

    @Test
    void computesTotalChunksFromRadius() {
        assertEquals(0L, PregenConfig.computeTotalChunks(0));
        assertEquals(16_129L, PregenConfig.computeTotalChunks(63));
        assertEquals(17_161L, PregenConfig.computeTotalChunks(65));
        assertEquals(1_002_001L, PregenConfig.computeTotalChunks(500));
    }

    @Test
    void clampsRadiusAndManagesArming() {
        PregenConfig.setChunkRadius(-10);
        assertEquals(0, PregenConfig.getChunkRadius());
        PregenConfig.armForFirstLaunch();
        assertFalse(PregenConfig.isArmedForFirstLaunch());

        PregenConfig.setChunkRadius(999);
        assertEquals(500, PregenConfig.getChunkRadius());
        PregenConfig.armForFirstLaunch();
        assertTrue(PregenConfig.isArmedForFirstLaunch());

        PregenConfig.disarm();
        assertFalse(PregenConfig.isArmedForFirstLaunch());
        PregenConfig.setChunkRadius(PregenConfig.DEFAULT_RADIUS);
    }
}

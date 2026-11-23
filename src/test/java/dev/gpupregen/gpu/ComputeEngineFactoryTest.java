package dev.gpupregen.gpu;

import dev.gpupregen.backend.ComputeBackendType;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ComputeEngineFactoryTest {

    @Test
    void forcedCpuFallbackReturnsCpuEngine() {
        try (ChunkComputeEngine engine = ComputeEngineFactory.createBestAvailable(true)) {
            assertEquals(ComputeBackendType.CPU_FALLBACK, engine.getBackendType());
            assertTrue(engine.selfTest());
        }
    }

    @Test
    void autoSelectionFallsBackGracefullyAndPassesSelfTest() {
        try (ChunkComputeEngine engine = ComputeEngineFactory.createBestAvailable(false)) {
            assertNotNull(engine.getBackendType());
            assertTrue(engine.selfTest(), "Selected engine failed selfTest: " + engine.getDeviceDescription());
        }
    }
}

package dev.gpupregen.cuda;

import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Phase 2 validation: tests bounded backpressure (8 batches over 3 CUDA stream slots),
 * async completion, and clean teardown on the RTX 3080.
 */
class BatchLifecycleTest {

    @Test
    void processesMultipleBatchesWithBoundedBackpressureOnRealCuda() throws Exception {
        try (CudaBackend backend = new CudaBackend(0, 512L * 1024L * 1024L);
             BatchScheduler scheduler = new BatchScheduler(backend, 3)) {

            int batchCount = 8;
            int workItems = 4096;
            List<CompletableFuture<BatchResult>> futures = new ArrayList<>();

            for (int b = 0; b < batchCount; b++) {
                ByteBuffer input = ByteBuffer.allocateDirect(16 + workItems * 12).order(ByteOrder.LITTLE_ENDIAN);
                input.putInt(NativeCudaBridge.MAGIC);
                input.putInt(NativeCudaBridge.ABI_VERSION);
                input.putInt(NativeCudaBridge.OP_MODE_SMOKE_SAMPLE);
                input.putInt(workItems);
                for (int i = 0; i < workItems; i++) {
                    input.putInt(b * 16 + (i % 16));
                    input.putInt((i / 16) % 64);
                    input.putInt(b);
                }
                input.flip();
                WorldgenBatch batch = new WorldgenBatch(scheduler.allocateBatchId(), workItems, 4, input);
                futures.add(scheduler.schedule(batch).toCompletableFuture());
            }

            CompletableFuture.allOf(futures.toArray(CompletableFuture[]::new)).join();
            assertEquals(batchCount, scheduler.getCompletedBatches());
            assertEquals(0L, scheduler.getFailedBatches());
            assertTrue(scheduler.getTotalGpuNanos() > 0L);

            for (int b = 0; b < batchCount; b++) {
                BatchResult res = futures.get(b).get();
                double expected0 = (double) (b * 16) * 0.125 + 0.0 - (double) b * 0.0625;
                assertEquals(
                        Double.doubleToRawLongBits(expected0),
                        Double.doubleToRawLongBits(res.compactOutput().getDouble(0))
                );
            }
        }
    }
}

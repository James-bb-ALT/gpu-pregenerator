package dev.gpupregen.cuda;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionStage;
import java.util.concurrent.Semaphore;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Bounded, backpressure-aware asynchronous batch scheduler for {@link ChunkComputeBackend}.
 * Enforces {@code maxInflight} slots so GPU queues never starve CPU/IO or overflow VRAM.
 */
public final class BatchScheduler implements AutoCloseable {

    public enum BatchState {
        REQUESTED,
        QUEUED_GPU,
        RUNNING,
        READY_TO_COMMIT,
        COMMITTED,
        CANCELLED,
        FAILED
    }

    private final ChunkComputeBackend backend;
    private final Semaphore inflightPermits;
    private final AtomicLong nextBatchId = new AtomicLong(1L);
    private final AtomicLong completedBatches = new AtomicLong(0L);
    private final AtomicLong failedBatches = new AtomicLong(0L);
    private final AtomicLong totalGpuNanos = new AtomicLong(0L);
    private final AtomicBoolean closed = new AtomicBoolean(false);

    public BatchScheduler(ChunkComputeBackend backend, int maxInflight) {
        if (maxInflight <= 0) {
            throw new IllegalArgumentException("maxInflight must be > 0");
        }
        this.backend = backend;
        this.inflightPermits = new Semaphore(maxInflight);
    }

    public long allocateBatchId() {
        return nextBatchId.getAndIncrement();
    }

    public CompletionStage<BatchResult> schedule(WorldgenBatch batch) {
        if (closed.get()) {
            return CompletableFuture.failedFuture(new IllegalStateException("BatchScheduler is closed"));
        }
        try {
            inflightPermits.acquire();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return CompletableFuture.failedFuture(e);
        }

        if (closed.get()) {
            inflightPermits.release();
            return CompletableFuture.failedFuture(new IllegalStateException("BatchScheduler is closed"));
        }

        return backend.submit(batch).whenComplete((result, err) -> {
            inflightPermits.release();
            if (err != null) {
                failedBatches.incrementAndGet();
            } else if (result != null) {
                completedBatches.incrementAndGet();
                totalGpuNanos.addAndGet(result.gpuNanoseconds());
            }
        });
    }

    public long getCompletedBatches() {
        return completedBatches.get();
    }

    public long getFailedBatches() {
        return failedBatches.get();
    }

    public long getTotalGpuNanos() {
        return totalGpuNanos.get();
    }

    @Override
    public void close() {
        closed.set(true);
    }
}

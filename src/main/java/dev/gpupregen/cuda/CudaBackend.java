package dev.gpupregen.cuda;

import dev.gpupregen.GpuPregenMod;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionStage;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Asynchronous CUDA backend backed by {@code cuda_worldgen.dll} (NVIDIA Driver API + sm_86).
 */
public final class CudaBackend implements ChunkComputeBackend {

    private static final int OUTPUT_HEADER_BYTES = 24;

    private final long contextHandle;
    private final BackendCapabilities capabilities;
    private final ExecutorService pollerExecutor;
    private volatile boolean closed = false;

    public CudaBackend(int deviceId, long maxGpuBytes) {
        if (!NativeCudaBridge.isLoaded()) {
            throw new IllegalStateException("cuda_worldgen.dll could not be loaded");
        }
        this.contextHandle = NativeCudaBridge.createContext(deviceId, maxGpuBytes);
        if (this.contextHandle == 0L) {
            throw new IllegalStateException("Failed to create CUDA context on device " + deviceId);
        }
        String gpuName = NativeCudaBridge.getGpuName(this.contextHandle);
        int major = NativeCudaBridge.getComputeMajor(this.contextHandle);
        int minor = NativeCudaBridge.getComputeMinor(this.contextHandle);
        long vram = NativeCudaBridge.getTotalVramBytes(this.contextHandle);
        this.capabilities = new BackendCapabilities("CUDA", gpuName, major, minor, vram, true);
        this.pollerExecutor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "gpu-pregen-cuda-poller");
            t.setDaemon(true);
            return t;
        });
        GpuPregenMod.LOGGER.info("CUDA ACTIVE: {} (sm_{}{}, {} MiB VRAM)",
                gpuName, major, minor, vram / (1024L * 1024L));
    }

    @Override
    public BackendCapabilities capabilities() {
        return capabilities;
    }

    @Override
    public CompletionStage<BatchResult> submit(WorldgenBatch batch) {
        if (closed) {
            return CompletableFuture.failedFuture(new IllegalStateException("CudaBackend is closed"));
        }
        long ticket = NativeCudaBridge.submit(contextHandle, batch.inputDirect(), batch.workItems());
        if (ticket <= 0) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("NativeCudaBridge.submit failed with code " + ticket));
        }

        CompletableFuture<BatchResult> future = new CompletableFuture<>();
        pollerExecutor.execute(() -> {
            try {
                while (!closed && !NativeCudaBridge.isDone(contextHandle, ticket)) {
                    Thread.onSpinWait();
                }
                if (closed) {
                    NativeCudaBridge.cancel(contextHandle, ticket);
                    future.cancel(false);
                    return;
                }
                int outBytes = OUTPUT_HEADER_BYTES + batch.workItems() * Double.BYTES;
                ByteBuffer outputDirect = ByteBuffer.allocateDirect(outBytes).order(ByteOrder.LITTLE_ENDIAN);
                int status = NativeCudaBridge.collect(contextHandle, ticket, outputDirect);
                if (status != 0) {
                    future.completeExceptionally(new IllegalStateException("CUDA collect failed: " + status));
                    return;
                }
                int magic = outputDirect.getInt(0);
                int abi = outputDirect.getInt(4);
                int hdrStatus = outputDirect.getInt(8);
                int items = outputDirect.getInt(12);
                long gpuNs = outputDirect.getLong(16);
                if (magic != NativeCudaBridge.MAGIC || abi != NativeCudaBridge.ABI_VERSION || hdrStatus != 0) {
                    future.completeExceptionally(new IllegalStateException("Invalid CUDA output header"));
                    return;
                }
                outputDirect.position(OUTPUT_HEADER_BYTES);
                outputDirect.limit(OUTPUT_HEADER_BYTES + items * Double.BYTES);
                future.complete(new BatchResult(batch.batchId(), gpuNs, batch.chunkCount(), 0, outputDirect.slice().order(ByteOrder.LITTLE_ENDIAN)));
            } catch (Throwable t) {
                future.completeExceptionally(t);
            }
        });
        return future;
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        pollerExecutor.shutdownNow();
        NativeCudaBridge.destroyContext(contextHandle);
    }
}

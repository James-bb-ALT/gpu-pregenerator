package dev.gpupregen.cuda;

import java.util.concurrent.CompletionStage;

public interface ChunkComputeBackend extends AutoCloseable {

    BackendCapabilities capabilities();

    CompletionStage<BatchResult> submit(WorldgenBatch batch);

    @Override
    void close();
}

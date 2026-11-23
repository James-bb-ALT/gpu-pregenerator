package dev.gpupregen.cuda;

import java.nio.ByteBuffer;

public record WorldgenBatch(
        long batchId,
        int workItems,
        int chunkCount,
        ByteBuffer inputDirect
) {
}

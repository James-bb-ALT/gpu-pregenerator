package dev.gpupregen.cuda;

import java.nio.ByteBuffer;

public record BatchResult(
        long batchId,
        long gpuNanoseconds,
        int chunksProcessed,
        int chunksFallback,
        ByteBuffer compactOutput
) {
}

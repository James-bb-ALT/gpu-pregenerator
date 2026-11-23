package dev.gpupregen.cuda;

public record BackendCapabilities(
        String backend,
        String gpuName,
        int computeMajor,
        int computeMinor,
        long totalVramBytes,
        boolean exactSupported
) {
}

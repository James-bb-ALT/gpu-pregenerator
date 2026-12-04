package dev.gpupregen.core;

/**
 * Exposes fast per-cell air checks on {@code Aquifer.NoiseBasedAquifer} so
 * {@code NoiseChunkMixin} can skip entire guaranteed-air density cells cleanly.
 */
public interface FastAirAquifer {

    boolean gpuPregen$isCellAllAir(int minX, int minY, int minZ, int sizeX, int sizeY, int sizeZ);

    void gpuPregen$clearFluidUpdate();
}

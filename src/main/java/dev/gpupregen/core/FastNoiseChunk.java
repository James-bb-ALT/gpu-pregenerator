package dev.gpupregen.core;

import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Aquifer;

/**
 * Exposes GPU grid readiness, cell dimensions, and current-cell fast classification on
 * {@code NoiseChunk} so {@code NoiseBasedChunkGeneratorMixin} can fast-skip guaranteed air
 * and stone cells during {@code doFill}.
 */
public interface FastNoiseChunk {

    /**
     * @return {@code true} when a full 4x4xCellY GPU density grid is backing this {@code NoiseChunk}.
     */
    boolean gpuPregen$isGpuAccelerated();

    /**
     * @return {@code 0} for normal cell evaluation, {@code 1} for guaranteed solid ({@code defaultBlock}),
     * or {@code 2} for guaranteed {@code AIR}.
     */
    int gpuPregen$getCellFastMode();

    int gpuPregen$getCellWidth();

    int gpuPregen$getCellHeight();

    Aquifer gpuPregen$getAquifer();

    BlockState gpuPregen$getInterpolatedStateDirect();
}

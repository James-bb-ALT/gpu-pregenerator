package dev.gpupregen.mixin.density;

import it.unimi.dsi.fastutil.doubles.DoubleList;
import net.minecraft.world.level.levelgen.synth.ImprovedNoise;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(PerlinNoise.class)
public interface PerlinNoiseAccessor {
    @Accessor("noiseLevels")
    ImprovedNoise[] gpuPregen$noiseLevels();

    @Accessor("amplitudes")
    DoubleList gpuPregen$amplitudes();

    @Accessor("lowestFreqInputFactor")
    double gpuPregen$lowestFreqInputFactor();

    @Accessor("lowestFreqValueFactor")
    double gpuPregen$lowestFreqValueFactor();
}

package dev.gpupregen.mixin.density;

import net.minecraft.world.level.levelgen.synth.BlendedNoise;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(BlendedNoise.class)
public interface BlendedNoiseAccessor {
    @Accessor("minLimitNoise")
    PerlinNoise gpuPregen$minLimitNoise();

    @Accessor("maxLimitNoise")
    PerlinNoise gpuPregen$maxLimitNoise();

    @Accessor("mainNoise")
    PerlinNoise gpuPregen$mainNoise();

    @Accessor("xzMultiplier")
    double gpuPregen$xzMultiplier();

    @Accessor("yMultiplier")
    double gpuPregen$yMultiplier();

    @Accessor("xzFactor")
    double gpuPregen$xzFactor();

    @Accessor("yFactor")
    double gpuPregen$yFactor();

    @Accessor("smearScaleMultiplier")
    double gpuPregen$smearScaleMultiplier();
}

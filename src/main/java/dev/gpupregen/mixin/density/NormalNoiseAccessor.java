package dev.gpupregen.mixin.density;

import net.minecraft.world.level.levelgen.synth.NormalNoise;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(NormalNoise.class)
public interface NormalNoiseAccessor {
    @Accessor("valueFactor")
    double gpuPregen$valueFactor();

    @Accessor("first")
    PerlinNoise gpuPregen$first();

    @Accessor("second")
    PerlinNoise gpuPregen$second();
}

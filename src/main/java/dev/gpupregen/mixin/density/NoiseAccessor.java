package dev.gpupregen.mixin.density;

import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$Noise")
public interface NoiseAccessor {
    @Accessor("noise")
    DensityFunction.NoiseHolder gpuPregen$noise();

    @Accessor("xzScale")
    double gpuPregen$xzScale();

    @Accessor("yScale")
    double gpuPregen$yScale();
}

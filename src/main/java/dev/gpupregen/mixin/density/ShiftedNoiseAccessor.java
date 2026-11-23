package dev.gpupregen.mixin.density;

import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$ShiftedNoise")
public interface ShiftedNoiseAccessor {
    @Accessor("shiftX")
    DensityFunction gpuPregen$shiftX();

    @Accessor("shiftY")
    DensityFunction gpuPregen$shiftY();

    @Accessor("shiftZ")
    DensityFunction gpuPregen$shiftZ();

    @Accessor("xzScale")
    double gpuPregen$xzScale();

    @Accessor("yScale")
    double gpuPregen$yScale();

    @Accessor("noise")
    DensityFunction.NoiseHolder gpuPregen$noise();
}

package dev.gpupregen.mixin.density;

import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$WeirdScaledSampler")
public interface WeirdScaledAccessor {
    @Accessor("input")
    DensityFunction gpuPregen$input();

    @Accessor("noise")
    DensityFunction.NoiseHolder gpuPregen$noise();
}

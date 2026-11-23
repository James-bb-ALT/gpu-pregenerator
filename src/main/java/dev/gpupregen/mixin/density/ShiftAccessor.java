package dev.gpupregen.mixin.density;

import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$Shift")
public interface ShiftAccessor {
    @Accessor("offsetNoise")
    DensityFunction.NoiseHolder gpuPregen$offsetNoise();
}

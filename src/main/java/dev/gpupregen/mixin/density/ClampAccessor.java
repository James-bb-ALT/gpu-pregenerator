package dev.gpupregen.mixin.density;

import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$Clamp")
public interface ClampAccessor {
    @Accessor("input")
    DensityFunction gpuPregen$input();

    @Accessor("minValue")
    double gpuPregen$minValue();

    @Accessor("maxValue")
    double gpuPregen$maxValue();
}

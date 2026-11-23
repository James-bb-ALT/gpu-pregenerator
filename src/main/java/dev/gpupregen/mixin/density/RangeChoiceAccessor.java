package dev.gpupregen.mixin.density;

import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$RangeChoice")
public interface RangeChoiceAccessor {
    @Accessor("input")
    DensityFunction gpuPregen$input();

    @Accessor("minInclusive")
    double gpuPregen$minInclusive();

    @Accessor("maxExclusive")
    double gpuPregen$maxExclusive();

    @Accessor("whenInRange")
    DensityFunction gpuPregen$whenInRange();

    @Accessor("whenOutOfRange")
    DensityFunction gpuPregen$whenOutOfRange();
}

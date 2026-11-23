package dev.gpupregen.mixin.density;

import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$YClampedGradient")
public interface YClampedGradientAccessor {
    @Accessor("fromY")
    int gpuPregen$fromY();

    @Accessor("toY")
    int gpuPregen$toY();

    @Accessor("fromValue")
    double gpuPregen$fromValue();

    @Accessor("toValue")
    double gpuPregen$toValue();
}

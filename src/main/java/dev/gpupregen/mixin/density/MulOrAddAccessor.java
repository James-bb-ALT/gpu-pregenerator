package dev.gpupregen.mixin.density;

import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$MulOrAdd")
public interface MulOrAddAccessor {
    @Accessor("input")
    DensityFunction gpuPregen$input();

    @Accessor("argument")
    double gpuPregen$argument();
}

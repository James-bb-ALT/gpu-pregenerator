package dev.gpupregen.mixin.density;

import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$Ap2")
public interface Ap2Accessor {
    @Accessor("argument1")
    DensityFunction gpuPregen$arg1();

    @Accessor("argument2")
    DensityFunction gpuPregen$arg2();
}

package dev.gpupregen.mixin.density;

import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(targets = "net.minecraft.world.level.levelgen.DensityFunctions$Constant")
public interface ConstantAccessor {
    @Accessor("value")
    double gpuPregen$value();
}

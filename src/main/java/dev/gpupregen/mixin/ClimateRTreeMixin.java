package dev.gpupregen.mixin;

import dev.gpupregen.core.FastClimateRTree;
import dev.gpupregen.core.FlatRTreeIndex;
import net.minecraft.world.level.biome.Climate;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;

/**
 * Attaches a lazily built {@link FlatRTreeIndex} onto each {@code Climate.RTree}.
 */
@Mixin(targets = "net.minecraft.world.level.biome.Climate$RTree")
public abstract class ClimateRTreeMixin<T> implements FastClimateRTree<T> {

    @Unique
    private volatile FlatRTreeIndex<T> gpuPregen$flatIndex;

    @Override
    public FlatRTreeIndex<T> gpuPregen$getFlatIndex() {
        FlatRTreeIndex<T> index = this.gpuPregen$flatIndex;
        if (index == null) {
            synchronized (this) {
                index = this.gpuPregen$flatIndex;
                if (index == null) {
                    index = FlatRTreeIndex.build(this);
                    this.gpuPregen$flatIndex = index;
                }
            }
        }
        return index;
    }
}

package dev.gpupregen.core;

/**
 * Duck interface mixed into {@link net.minecraft.world.level.biome.Climate.RTree}
 * to provide a lazily compiled {@link FlatRTreeIndex}.
 */
public interface FastClimateRTree<T> {

    FlatRTreeIndex<T> gpuPregen$getFlatIndex();
}

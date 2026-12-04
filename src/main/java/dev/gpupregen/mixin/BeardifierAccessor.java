package dev.gpupregen.mixin;

import it.unimi.dsi.fastutil.objects.ObjectListIterator;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.structure.pools.JigsawJunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/**
 * Exposes {@link Beardifier}'s rigid piece and jigsaw junction iterators so
 * {@link NoiseChunkMixin} can check whether a chunk actually contains structure
 * beardification adjustments.
 */
@Mixin(Beardifier.class)
public interface BeardifierAccessor {

    @Accessor("pieceIterator")
    ObjectListIterator<Beardifier.Rigid> gpuPregen$pieceIterator();

    @Accessor("junctionIterator")
    ObjectListIterator<JigsawJunction> gpuPregen$junctionIterator();
}

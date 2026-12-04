package dev.gpupregen.mixin;

import dev.gpupregen.core.FastAirAquifer;
import net.minecraft.core.BlockPos;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.PositionalRandomFactory;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.gen.Invoker;

/**
 * Implements {@link FastAirAquifer} for vanilla {@link Aquifer.NoiseBasedAquifer},
 * proving when an entire noise cell is strictly above every surrounding aquifer's
 * fluid surface level so {@link NoiseChunkMixin} can return air directly.
 */
@Mixin(Aquifer.NoiseBasedAquifer.class)
public abstract class NoiseBasedAquiferMixin implements FastAirAquifer {

    @Shadow @Final private Aquifer.FluidPicker globalFluidPicker;
    @Shadow @Final private PositionalRandomFactory positionalRandomFactory;
    @Shadow @Final protected Aquifer.FluidStatus[] aquiferCache;
    @Shadow @Final protected long[] aquiferLocationCache;
    @Shadow protected boolean shouldScheduleFluidUpdate;

    @Shadow
    protected abstract int getIndex(int gridX, int gridY, int gridZ);

    @Invoker("computeFluid")
    protected abstract Aquifer.FluidStatus gpuPregen$computeFluid(int x, int y, int z);

    @Override
    public void gpuPregen$clearFluidUpdate() {
        this.shouldScheduleFluidUpdate = false;
    }

    @Override
    public boolean gpuPregen$isCellAllAir(int minX, int minY, int minZ, int sizeX, int sizeY, int sizeZ) {
        if (!this.globalFluidPicker.computeFluid(minX, minY, minZ).at(minY).isAir()) {
            return false;
        }
        int gx0 = Math.floorDiv(minX - 5, 16);
        int gx1 = Math.floorDiv(minX + sizeX - 1 - 5, 16) + 1;
        int gy0 = Math.floorDiv(minY + 1, 12) - 1;
        int gy1 = Math.floorDiv(minY + sizeY - 1 + 1, 12) + 1;
        int gz0 = Math.floorDiv(minZ - 5, 16);
        int gz1 = Math.floorDiv(minZ + sizeZ - 1 - 5, 16) + 1;

        for (int gx = gx0; gx <= gx1; gx++) {
            for (int gy = gy0; gy <= gy1; gy++) {
                for (int gz = gz0; gz <= gz1; gz++) {
                    int idx = this.getIndex(gx, gy, gz);
                    if (idx < 0 || idx >= this.aquiferCache.length) {
                        return false;
                    }
                    long packed = this.aquiferLocationCache[idx];
                    if (packed == Long.MAX_VALUE) {
                        RandomSource rng = this.positionalRandomFactory.at(gx, gy, gz);
                        packed = BlockPos.asLong(
                                gx * 16 + rng.nextInt(10),
                                gy * 12 + rng.nextInt(9),
                                gz * 16 + rng.nextInt(10)
                        );
                        this.aquiferLocationCache[idx] = packed;
                    }
                    Aquifer.FluidStatus fs = this.aquiferCache[idx];
                    if (fs == null) {
                        fs = this.gpuPregen$computeFluid(
                                BlockPos.getX(packed),
                                BlockPos.getY(packed),
                                BlockPos.getZ(packed)
                        );
                        this.aquiferCache[idx] = fs;
                    }
                    if (!fs.at(minY).isAir()) {
                        return false;
                    }
                }
            }
        }
        this.shouldScheduleFluidUpdate = false;
        return true;
    }
}

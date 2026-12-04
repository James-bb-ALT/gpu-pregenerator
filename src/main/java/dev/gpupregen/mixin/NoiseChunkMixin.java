package dev.gpupregen.mixin;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.core.FastAirAquifer;
import dev.gpupregen.core.FastNoiseChunk;
import dev.gpupregen.core.GpuDensityCache;
import dev.gpupregen.mixin.density.ConstantAccessor;
import dev.gpupregen.noise.VeinProgramExtractor;
import it.unimi.dsi.fastutil.objects.ObjectListIterator;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.pools.JigsawJunction;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Injects GPU-evaluated {@code finalDensity} and ore-vein cell slices directly into
 * {@link NoiseChunk} when a pure-GPU exact grid is present in {@link GpuDensityCache},
 * cancels {@code fillSlice} when every interpolator is GPU-backed, and short-circuits
 * both guaranteed-solid (vein-free + beard-free) and guaranteed-air cells at {@code selectCellYZ} head.
 */
@Mixin(NoiseChunk.class)
public abstract class NoiseChunkMixin implements FastNoiseChunk {

    @Shadow @Final int cellCountXZ;
    @Shadow @Final int cellCountY;
    @Shadow @Final int cellNoiseMinY;
    @Shadow @Final private int firstCellX;
    @Shadow @Final private int firstCellZ;
    @Shadow @Final List<NoiseChunk.NoiseInterpolator> interpolators;
    @Shadow @Final private Aquifer aquifer;
    @Shadow @Final private DensityFunctions.BeardifierOrMarker beardifier;
    @Shadow @Final private Blender blender;
    @Shadow @Final int cellWidth;
    @Shadow @Final int cellHeight;
    @Shadow boolean fillingCell;
    @Shadow int inCellY;
    @Shadow int inCellX;
    @Shadow int inCellZ;
    @Shadow int cellStartBlockY;
    @Shadow private int cellStartBlockX;
    @Shadow private int cellStartBlockZ;

    @Shadow
    protected abstract BlockState getInterpolatedState();

    @Unique private static final AtomicBoolean GPU_PREGEN_LOGGED_REJECT = new AtomicBoolean(false);
    @Unique private NoiseChunk.NoiseInterpolator gpuPregen$gpuInterpolator;
    @Unique private NoiseChunk.NoiseInterpolator gpuPregen$veinToggleInterpolator;
    @Unique private NoiseChunk.NoiseInterpolator[] gpuPregen$veinRidgedInterpolators;
    @Unique private double gpuPregen$veinRidgedAbsThreshold = -1.0D;
    @Unique private NoiseChunk.NoiseInterpolator[] gpuPregen$boundInterpolators;
    @Unique private float[][] gpuPregen$boundGrids;
    @Unique private boolean gpuPregen$allInterpolatorsGpuBacked;
    @Unique private int gpuPregen$beardMinY;
    @Unique private int gpuPregen$beardMaxY;
    /** {@code 0} = normal cell evaluation, {@code 1} = guaranteed solid ({@code null}), {@code 2} = guaranteed air. */
    @Unique private int gpuPregen$cellFastMode;

    @Redirect(
            method = "<init>",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/world/level/levelgen/NoiseRouter;mapAll(Lnet/minecraft/world/level/levelgen/DensityFunction$Visitor;)Lnet/minecraft/world/level/levelgen/NoiseRouter;"
            )
    )
    private NoiseRouter gpuPregen$onNoiseRouterMapAll(NoiseRouter router, DensityFunction.Visitor visitor) {
        int chunkX = Math.floorDiv(this.firstCellX, 4);
        int chunkZ = Math.floorDiv(this.firstCellZ, 4);
        GpuDensityCache.Entry entry = GpuDensityCache.peekEntry(chunkX, chunkZ);
        float[] gpuGrid = entry != null ? entry.finalGrid() : null;
        float[][] extraGrids = entry != null ? entry.extraGrids() : null;
        int cacheCellHeight = GpuDensityCache.getCellHeight();
        int expectedLen = 25 * (this.cellCountY + 1);
        boolean blenderEmpty = this.blender == Blender.empty();

        if (gpuGrid != null && !Boolean.getBoolean("gpupregen.disableAccelerators")) {
            if ((this.cellCountXZ == 4 || this.cellCountXZ == 1)
                    && this.cellWidth == 4
                    && this.cellHeight == cacheCellHeight
                    && blenderEmpty
                    && gpuGrid.length == expectedLen) {
                boolean colOnly = this.cellCountXZ == 1;
                VeinProgramExtractor.VeinPlan veinPlan = GpuDensityCache.getVeinPlan();
                boolean useGpuVeins = !colOnly
                        && veinPlan.isActive()
                        && extraGrids != null
                        && extraGrids.length == veinPlan.programs().length;

                // Distinct constant placeholder 0.0 for finalDensity vs 1.0..N for veins avoids Marker key aliasing
                NoiseRouter slim = new NoiseRouter(
                        router.barrierNoise(),
                        router.fluidLevelFloodednessNoise(),
                        router.fluidLevelSpreadNoise(),
                        router.lavaNoise(),
                        DensityFunctions.zero(),
                        DensityFunctions.zero(),
                        DensityFunctions.zero(),
                        colOnly ? DensityFunctions.zero() : router.erosion(),
                        colOnly ? DensityFunctions.zero() : router.depth(),
                        DensityFunctions.zero(),
                        colOnly ? DensityFunctions.zero() : router.initialDensityWithoutJaggedness(),
                        DensityFunctions.interpolated(DensityFunctions.constant(0.0D)),
                        colOnly ? DensityFunctions.zero() : (useGpuVeins ? veinPlan.veinToggleTemplate() : router.veinToggle()),
                        colOnly ? DensityFunctions.zero() : (useGpuVeins ? veinPlan.veinRidgedTemplate() : router.veinRidged()),
                        colOnly ? DensityFunctions.zero() : router.veinGap()
                );
                NoiseRouter mapped = slim.mapAll(visitor);
                int totalInterps = this.interpolators.size();
                NoiseChunk.NoiseInterpolator[] boundInterps = new NoiseChunk.NoiseInterpolator[totalInterps];
                float[][] boundGrids = new float[totalInterps][];
                int boundCount = 0;

                for (int idx = 0; idx < totalInterps; idx++) {
                    NoiseChunk.NoiseInterpolator ni = this.interpolators.get(idx);
                    DensityFunction wrapped = ni.wrapped();
                    if (wrapped instanceof ConstantAccessor ca) {
                        double val = ca.gpuPregen$value();
                        int slot = (int) Math.round(val);
                        if (Math.abs(val - (double) slot) < 1e-9D) {
                            if (slot == 0) {
                                this.gpuPregen$gpuInterpolator = ni;
                                boundInterps[boundCount] = ni;
                                boundGrids[boundCount] = gpuGrid;
                                boundCount++;
                            } else if (useGpuVeins && slot >= 1 && slot <= extraGrids.length) {
                                boundInterps[boundCount] = ni;
                                boundGrids[boundCount] = extraGrids[slot - 1];
                                boundCount++;
                                if ((slot - 1) == veinPlan.veinToggleSlot()) {
                                    this.gpuPregen$veinToggleInterpolator = ni;
                                }
                            }
                        }
                    }
                }

                if (this.gpuPregen$gpuInterpolator != null && boundCount > 0) {
                    if (boundCount == totalInterps) {
                        this.gpuPregen$boundInterpolators = boundInterps;
                        this.gpuPregen$boundGrids = boundGrids;
                    } else {
                        NoiseChunk.NoiseInterpolator[] compactInterps = new NoiseChunk.NoiseInterpolator[boundCount];
                        float[][] compactGrids = new float[boundCount][];
                        System.arraycopy(boundInterps, 0, compactInterps, 0, boundCount);
                        System.arraycopy(boundGrids, 0, compactGrids, 0, boundCount);
                        this.gpuPregen$boundInterpolators = compactInterps;
                        this.gpuPregen$boundGrids = compactGrids;
                    }
                    this.gpuPregen$allInterpolatorsGpuBacked = (boundCount == totalInterps);
                    if (useGpuVeins && veinPlan.veinRidgedAbsThreshold() > 0.0D && boundCount > 2) {
                        NoiseChunk.NoiseInterpolator[] ridged = new NoiseChunk.NoiseInterpolator[boundCount - 2];
                        int ri = 0;
                        for (int idx = 0; idx < boundCount; idx++) {
                            NoiseChunk.NoiseInterpolator candidate = boundInterps[idx];
                            if (candidate != this.gpuPregen$gpuInterpolator
                                    && candidate != this.gpuPregen$veinToggleInterpolator
                                    && ri < ridged.length) {
                                ridged[ri++] = candidate;
                            }
                        }
                        if (ri > 0) {
                            this.gpuPregen$veinRidgedInterpolators = ridged;
                            this.gpuPregen$veinRidgedAbsThreshold = veinPlan.veinRidgedAbsThreshold();
                        }
                    }

                    if (!colOnly && this.gpuPregen$veinToggleInterpolator == null && !useGpuVeins) {
                        if (mapped.veinToggle() instanceof NoiseChunk.NoiseInterpolator directVni) {
                            this.gpuPregen$veinToggleInterpolator = directVni;
                        } else if (totalInterps == 4 && this.interpolators.get(0) == this.gpuPregen$gpuInterpolator) {
                            this.gpuPregen$veinToggleInterpolator = this.interpolators.get(1);
                        }
                    }

                    gpuPregen$computeBeardifierYBounds();
                    if (useGpuVeins && boundCount > 1) {
                        GpuDensityCache.recordVeinGridsApplied();
                    }
                    if (colOnly) {
                        GpuDensityCache.recordColProbeApplied();
                    } else {
                        GpuDensityCache.recordFullChunkApplied();
                    }
                } else if (GPU_PREGEN_LOGGED_REJECT.compareAndSet(false, true)) {
                    DensityFunction mappedFinal = mapped.finalDensity();
                    GpuPregenMod.LOGGER.info(
                            "NoiseChunkMixin rejected GPU grid: cellCountXZ={}, cellWidth={}, cellHeight={}, cacheCellHeight={}, gpuGridLen={}, expectedLen={}, blenderEmpty={}, mappedFinalClass={}, totalInterps={}",
                            this.cellCountXZ, this.cellWidth, this.cellHeight, cacheCellHeight,
                            gpuGrid.length, expectedLen, blenderEmpty,
                            mappedFinal != null ? mappedFinal.getClass().getName() : "null",
                            totalInterps);
                }
                return mapped;
            } else if (GPU_PREGEN_LOGGED_REJECT.compareAndSet(false, true)) {
                GpuPregenMod.LOGGER.info(
                        "NoiseChunkMixin rejected GPU grid: cellCountXZ={}, cellWidth={}, cellHeight={}, cacheCellHeight={}, gpuGridLen={}, expectedLen={}, blenderEmpty={}, mappedFinalClass=N/A",
                        this.cellCountXZ, this.cellWidth, this.cellHeight, cacheCellHeight,
                        gpuGrid.length, expectedLen, blenderEmpty);
            }
        }
        return router.mapAll(visitor);
    }

    @Unique
    private void gpuPregen$computeBeardifierYBounds() {
        int bMinY = Integer.MAX_VALUE;
        int bMaxY = Integer.MIN_VALUE;
        if (!(this.beardifier.minValue() == 0.0D && this.beardifier.maxValue() == 0.0D)) {
            if (this.beardifier instanceof BeardifierAccessor ba) {
                ObjectListIterator<Beardifier.Rigid> pieces = ba.gpuPregen$pieceIterator();
                int pCount = 0;
                while (pieces.hasNext()) {
                    Beardifier.Rigid rigid = pieces.next();
                    pCount++;
                    BoundingBox box = rigid.box();
                    int gDelta = rigid.groundLevelDelta();
                    int lo = Math.min(box.minY(), box.minY() + gDelta) - 14;
                    int hi = Math.max(box.maxY(), box.maxY() + gDelta) + 14;
                    if (lo < bMinY) bMinY = lo;
                    if (hi > bMaxY) bMaxY = hi;
                }
                if (pCount > 0) {
                    pieces.back(pCount);
                }
                ObjectListIterator<JigsawJunction> junctions = ba.gpuPregen$junctionIterator();
                int jCount = 0;
                while (junctions.hasNext()) {
                    JigsawJunction junc = junctions.next();
                    jCount++;
                    int gy = junc.getSourceGroundY();
                    int lo = gy - 14;
                    int hi = gy + 14;
                    if (lo < bMinY) bMinY = lo;
                    if (hi > bMaxY) bMaxY = hi;
                }
                if (jCount > 0) {
                    junctions.back(jCount);
                }
            } else {
                bMinY = Integer.MIN_VALUE;
                bMaxY = Integer.MAX_VALUE;
            }
        }
        this.gpuPregen$beardMinY = bMinY;
        this.gpuPregen$beardMaxY = bMaxY;
    }

    @Unique
    private void gpuPregen$copyAllBoundSlices(boolean isSlice0, int cellX) {
        NoiseChunk.NoiseInterpolator[] boundInterps = this.gpuPregen$boundInterpolators;
        float[][] boundGrids = this.gpuPregen$boundGrids;
        if (boundInterps == null || boundGrids == null) {
            return;
        }
        int localX = cellX - this.firstCellX;
        int strideY = this.cellCountY + 1;
        if (localX < 0 || localX > this.cellCountXZ) {
            return;
        }
        int baseCellX = this.cellCountXZ == 4 ? 0 : Math.floorMod(this.firstCellX, 4);
        int baseCellZ = this.cellCountXZ == 4 ? 0 : Math.floorMod(this.firstCellZ, 4);
        for (int k = 0; k < boundInterps.length; k++) {
            float[] grid = boundGrids[k];
            NoiseChunk.NoiseInterpolator ni = boundInterps[k];
            if (grid == null || ni == null || grid.length < 25 * strideY) {
                continue;
            }
            NoiseInterpolatorAccessor accessor = (NoiseInterpolatorAccessor) (Object) ni;
            double[][] targetSlice = isSlice0 ? accessor.gpuPregen$getSlice0() : accessor.gpuPregen$getSlice1();
            if (targetSlice == null || targetSlice.length <= this.cellCountXZ || targetSlice[0].length < strideY) {
                continue;
            }
            for (int z = 0; z <= this.cellCountXZ; z++) {
                int colOffset = ((baseCellZ + z) * 5 + (baseCellX + localX)) * strideY;
                double[] dst = targetSlice[z];
                for (int y = 0; y < strideY; y++) {
                    dst[y] = grid[colOffset + y];
                }
            }
        }
    }

    @Inject(method = "fillSlice", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onFillSliceHead(boolean isSlice0, int cellX, CallbackInfo ci) {
        if (this.gpuPregen$allInterpolatorsGpuBacked) {
            gpuPregen$copyAllBoundSlices(isSlice0, cellX);
            GpuDensityCache.recordFillSliceCancelled();
            ci.cancel();
        }
    }

    @Inject(method = "fillSlice", at = @At("TAIL"))
    private void gpuPregen$onFillSliceTail(boolean isSlice0, int cellX, CallbackInfo ci) {
        if (!this.gpuPregen$allInterpolatorsGpuBacked && this.gpuPregen$boundInterpolators != null) {
            gpuPregen$copyAllBoundSlices(isSlice0, cellX);
        }
    }

    @Inject(method = "selectCellYZ", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onSelectCellYZHead(int cellY, int cellZ, CallbackInfo ci) {
        this.gpuPregen$cellFastMode = 0;
        if (this.gpuPregen$gpuInterpolator == null
                || this.cellCountXZ != 4
                || cellZ < 0 || cellZ >= 4
                || cellY < 0 || cellY >= this.cellCountY) {
            return;
        }

        int minBlockY = (cellY + this.cellNoiseMinY) * this.cellHeight;
        int maxBlockY = minBlockY + this.cellHeight - 1;
        boolean cellBeardFree = (this.gpuPregen$beardMinY > this.gpuPregen$beardMaxY)
                || (maxBlockY < this.gpuPregen$beardMinY)
                || (minBlockY > this.gpuPregen$beardMaxY);
        if (!cellBeardFree) {
            return;
        }

        NoiseInterpolatorAccessor accessor = (NoiseInterpolatorAccessor) (Object) this.gpuPregen$gpuInterpolator;
        double[][] slice0 = accessor.gpuPregen$getSlice0();
        double[][] slice1 = accessor.gpuPregen$getSlice1();
        double c000 = slice0[cellZ][cellY];
        double c001 = slice0[cellZ + 1][cellY];
        double c100 = slice1[cellZ][cellY];
        double c101 = slice1[cellZ + 1][cellY];
        double c010 = slice0[cellZ][cellY + 1];
        double c011 = slice0[cellZ + 1][cellY + 1];
        double c110 = slice1[cellZ][cellY + 1];
        double c111 = slice1[cellZ + 1][cellY + 1];

        if (c000 > 0.0D && c001 > 0.0D && c100 > 0.0D && c101 > 0.0D
                && c010 > 0.0D && c011 > 0.0D && c110 > 0.0D && c111 > 0.0D) {
            boolean veinFree = (minBlockY >= 51 || (minBlockY + this.cellHeight) <= -60);
            if (!veinFree && this.gpuPregen$veinToggleInterpolator != null) {
                NoiseInterpolatorAccessor vtAcc =
                        (NoiseInterpolatorAccessor) (Object) this.gpuPregen$veinToggleInterpolator;
                double[][] vs0 = vtAcc.gpuPregen$getSlice0();
                double[][] vs1 = vtAcc.gpuPregen$getSlice1();
                if (vs0 != null && vs1 != null
                        && vs0.length > cellZ + 1 && vs0[cellZ].length > cellY + 1
                        && Math.abs(vs0[cellZ][cellY]) < 0.399D
                        && Math.abs(vs0[cellZ + 1][cellY]) < 0.399D
                        && Math.abs(vs1[cellZ][cellY]) < 0.399D
                        && Math.abs(vs1[cellZ + 1][cellY]) < 0.399D
                        && Math.abs(vs0[cellZ][cellY + 1]) < 0.399D
                        && Math.abs(vs0[cellZ + 1][cellY + 1]) < 0.399D
                        && Math.abs(vs1[cellZ][cellY + 1]) < 0.399D
                        && Math.abs(vs1[cellZ + 1][cellY + 1]) < 0.399D) {
                    veinFree = true;
                }
            }
            if (!veinFree && this.gpuPregen$veinRidgedAbsThreshold > 0.0D && this.gpuPregen$veinRidgedInterpolators != null) {
                double thresh = this.gpuPregen$veinRidgedAbsThreshold;
                for (NoiseChunk.NoiseInterpolator rni : this.gpuPregen$veinRidgedInterpolators) {
                    if (rni == null) {
                        continue;
                    }
                    NoiseInterpolatorAccessor rAcc = (NoiseInterpolatorAccessor) (Object) rni;
                    double[][] rs0 = rAcc.gpuPregen$getSlice0();
                    double[][] rs1 = rAcc.gpuPregen$getSlice1();
                    if (rs0 != null && rs1 != null
                            && rs0.length > cellZ + 1 && rs0[cellZ].length > cellY + 1) {
                        double r000 = rs0[cellZ][cellY];
                        double r001 = rs0[cellZ + 1][cellY];
                        double r100 = rs1[cellZ][cellY];
                        double r101 = rs1[cellZ + 1][cellY];
                        double r010 = rs0[cellZ][cellY + 1];
                        double r011 = rs0[cellZ + 1][cellY + 1];
                        double r110 = rs1[cellZ][cellY + 1];
                        double r111 = rs1[cellZ + 1][cellY + 1];
                        boolean allPos = r000 >= thresh && r001 >= thresh && r100 >= thresh && r101 >= thresh
                                && r010 >= thresh && r011 >= thresh && r110 >= thresh && r111 >= thresh;
                        boolean allNeg = r000 <= -thresh && r001 <= -thresh && r100 <= -thresh && r101 <= -thresh
                                && r010 <= -thresh && r011 <= -thresh && r110 <= -thresh && r111 <= -thresh;
                        if (allPos || allNeg) {
                            veinFree = true;
                            break;
                        }
                    }
                }
            }
            if (veinFree) {
                this.fillingCell = true;
                this.cellStartBlockY = minBlockY;
                this.cellStartBlockZ = (this.firstCellZ + cellZ) * this.cellWidth;
                if (this.aquifer instanceof FastAirAquifer fa) {
                    fa.gpuPregen$clearFluidUpdate();
                }
                this.gpuPregen$cellFastMode = 1;
                GpuDensityCache.recordFastSolidCell();
                ci.cancel();
            }
            return;
        }

        if (c000 <= 0.0D && c001 <= 0.0D && c100 <= 0.0D && c101 <= 0.0D
                && c010 <= 0.0D && c011 <= 0.0D && c110 <= 0.0D && c111 <= 0.0D
                && this.aquifer instanceof FastAirAquifer fa) {
            int minBlockZ = (this.firstCellZ + cellZ) * this.cellWidth;
            if (fa.gpuPregen$isCellAllAir(this.cellStartBlockX, minBlockY, minBlockZ,
                    this.cellWidth, this.cellHeight, this.cellWidth)) {
                this.fillingCell = true;
                this.cellStartBlockY = minBlockY;
                this.cellStartBlockZ = minBlockZ;
                this.gpuPregen$cellFastMode = 2;
                GpuDensityCache.recordFastAirCell();
                ci.cancel();
            }
        }
    }

    @Inject(method = "stopInterpolation", at = @At("HEAD"))
    private void gpuPregen$onStopInterpolation(CallbackInfo ci) {
        this.gpuPregen$cellFastMode = 0;
    }

    @Inject(method = "updateForY", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onUpdateForY(int blockY, double deltaY, CallbackInfo ci) {
        if (this.gpuPregen$cellFastMode != 0) {
            this.inCellY = blockY - this.cellStartBlockY;
            ci.cancel();
        }
    }

    @Inject(method = "updateForX", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onUpdateForX(int blockX, double deltaX, CallbackInfo ci) {
        if (this.gpuPregen$cellFastMode != 0) {
            this.inCellX = blockX - this.cellStartBlockX;
            ci.cancel();
        }
    }

    @Inject(method = "updateForZ", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onUpdateForZ(int blockZ, double deltaZ, CallbackInfo ci) {
        if (this.gpuPregen$cellFastMode != 0) {
            this.inCellZ = blockZ - this.cellStartBlockZ;
            ci.cancel();
        }
    }

    @Inject(method = "getInterpolatedState", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onGetInterpolatedState(CallbackInfoReturnable<BlockState> cir) {
        if (this.gpuPregen$cellFastMode == 1) {
            cir.setReturnValue(null);
        } else if (this.gpuPregen$cellFastMode == 2) {
            cir.setReturnValue(Blocks.AIR.defaultBlockState());
        }
    }

    @Override
    public boolean gpuPregen$isGpuAccelerated() {
        return this.gpuPregen$gpuInterpolator != null && this.cellCountXZ == 4;
    }

    @Override
    public int gpuPregen$getCellFastMode() {
        return this.gpuPregen$cellFastMode;
    }

    @Override
    public int gpuPregen$getCellWidth() {
        return this.cellWidth;
    }

    @Override
    public int gpuPregen$getCellHeight() {
        return this.cellHeight;
    }

    @Override
    public Aquifer gpuPregen$getAquifer() {
        return this.aquifer;
    }

    @Override
    public BlockState gpuPregen$getInterpolatedStateDirect() {
        if (this.gpuPregen$cellFastMode == 1) {
            return null;
        }
        if (this.gpuPregen$cellFastMode == 2) {
            return Blocks.AIR.defaultBlockState();
        }
        return this.getInterpolatedState();
    }
}

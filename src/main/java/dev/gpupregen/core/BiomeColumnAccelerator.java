package dev.gpupregen.core;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.mixin.MultiNoiseBiomeSourceAccessor;
import net.minecraft.core.Holder;
import net.minecraft.core.QuartPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeResolver;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.NoiseRouter;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Accelerates {@code minecraft:biomes} by resolving all vertical quart cells of each
 * 4x4 column via 5D-pruned {@link FlatRTreeIndex} shortlists, bypassing per-cell
 * {@code RTree} traversals and {@code TargetPoint.toParameterArray()} allocations.
 */
public final class BiomeColumnAccelerator {

    private static final int SHORTLIST_CAP = 64;
    private static final ResourceKey<Biome> TB_DEFERRED_PLACEHOLDER =
            ResourceKey.create(Registries.BIOME, new ResourceLocation("terrablender", "deferred_placeholder"));

    private static final AtomicLong ACCELERATED_CHUNKS = new AtomicLong();
    private static final AtomicLong FALLBACK_CHUNKS = new AtomicLong();
    private static final AtomicLong TOTAL_COLUMNS = new AtomicLong();
    private static final AtomicLong CONSTANT_COLUMNS = new AtomicLong();
    private static final AtomicLong SHORTLIST_SUM = new AtomicLong();
    private static final AtomicInteger LOGGED_WARN_COUNT = new AtomicInteger();

    private static final class ReflectionBridge {
        static final Field PARAM_LIST_INDEX;
        static final Class<?> TB_EXTENDED_LIST_CLASS;
        static final Method TB_IS_INITIALIZED;
        static final Method TB_GET_UNIQUENESS;
        static final Method TB_GET_TREE;

        static {
            Field idxField = null;
            for (Field f : Climate.ParameterList.class.getDeclaredFields()) {
                if (f.getType().getName().endsWith("Climate$RTree")) {
                    f.setAccessible(true);
                    idxField = f;
                    break;
                }
            }
            PARAM_LIST_INDEX = idxField;

            Class<?> tbClass = null;
            Method tbInit = null;
            Method tbUniq = null;
            Method tbTree = null;
            try {
                tbClass = Class.forName("terrablender.worldgen.IExtendedParameterList");
                tbInit = tbClass.getMethod("isInitialized");
                tbUniq = tbClass.getMethod("getUniqueness", int.class, int.class, int.class);
                tbTree = tbClass.getMethod("getTree", int.class);
            } catch (Throwable ignored) {
                tbClass = null;
            }
            TB_EXTENDED_LIST_CLASS = tbClass;
            TB_IS_INITIALIZED = tbInit;
            TB_GET_UNIQUENESS = tbUniq;
            TB_GET_TREE = tbTree;
        }
    }

    private BiomeColumnAccelerator() {
    }

    public static void resetStats() {
        ACCELERATED_CHUNKS.set(0L);
        FALLBACK_CHUNKS.set(0L);
        TOTAL_COLUMNS.set(0L);
        CONSTANT_COLUMNS.set(0L);
        SHORTLIST_SUM.set(0L);
    }

    public static String formatSummary() {
        long accel = ACCELERATED_CHUNKS.get();
        long fb = FALLBACK_CHUNKS.get();
        long cols = TOTAL_COLUMNS.get();
        long constCols = CONSTANT_COLUMNS.get();
        double avgShortlist = cols > 0L ? (double) SHORTLIST_SUM.get() / (double) cols : 0.0;
        double constPct = cols > 0L ? (constCols * 100.0) / cols : 0.0;
        return String.format(
                "accelerated=%d, fallback=%d, columns=%d, constantCols=%d (%.1f%%), avgShortlist=%.2f",
                accel, fb, cols, constCols, constPct, avgShortlist);
    }

    /**
     * Wraps {@code originalResolver} in a per-chunk {@link ColumnBiomeResolver} when backed by
     * a {@link MultiNoiseBiomeSource} whose {@link Climate.RTree} implements {@link FastClimateRTree}.
     */
    public static BiomeResolver wrapResolver(
            BiomeResolver originalResolver,
            ChunkAccess chunk,
            NoiseRouter router
    ) {
        if (Boolean.getBoolean("gpupregen.disableAccelerators")
                || !Boolean.getBoolean("gpupregen.enableBiomeColumnShortlist")) {
            return originalResolver;
        }
        if (!(originalResolver instanceof MultiNoiseBiomeSource multiNoise) || chunk == null) {
            FALLBACK_CHUNKS.incrementAndGet();
            return originalResolver;
        }
        try {
            Climate.ParameterList<Holder<Biome>> params =
                    ((MultiNoiseBiomeSourceAccessor) multiNoise).gpuPregen$parameters();
            if (params == null) {
                FALLBACK_CHUNKS.incrementAndGet();
                return originalResolver;
            }

            boolean isTerraBlender = ReflectionBridge.TB_EXTENDED_LIST_CLASS != null
                    && ReflectionBridge.TB_EXTENDED_LIST_CLASS.isInstance(params)
                    && Boolean.TRUE.equals(ReflectionBridge.TB_IS_INITIALIZED.invoke(params));

            Object vanillaTree = null;
            if (!isTerraBlender) {
                if (ReflectionBridge.PARAM_LIST_INDEX == null) {
                    FALLBACK_CHUNKS.incrementAndGet();
                    return originalResolver;
                }
                Object t = ReflectionBridge.PARAM_LIST_INDEX.get(params);
                if (!(t instanceof FastClimateRTree<?>)) {
                    FALLBACK_CHUNKS.incrementAndGet();
                    return originalResolver;
                }
                vanillaTree = t;
            }

            ClimateAstAnalyzer.DepthHoistedPlan depthPlan =
                    router != null ? ClimateAstAnalyzer.compileDepthHoisted(router.depth()) : null;

            ChunkPos pos = chunk.getPos();
            int qx0 = QuartPos.fromBlock(pos.getMinBlockX());
            int qz0 = QuartPos.fromBlock(pos.getMinBlockZ());
            int minQuartY = QuartPos.fromBlock(chunk.getMinBuildHeight());
            int quartHeight = QuartPos.fromBlock(chunk.getHeight());
            if (quartHeight <= 0) {
                FALLBACK_CHUNKS.incrementAndGet();
                return originalResolver;
            }

            ACCELERATED_CHUNKS.incrementAndGet();
            return new ColumnBiomeResolver(
                    originalResolver,
                    params,
                    isTerraBlender,
                    vanillaTree,
                    depthPlan,
                    qx0,
                    qz0,
                    minQuartY,
                    quartHeight);
        } catch (Throwable t) {
            FALLBACK_CHUNKS.incrementAndGet();
            if (LOGGED_WARN_COUNT.incrementAndGet() <= 5) {
                GpuPregenMod.LOGGER.warn("BiomeColumnAccelerator fallback cleanly", t);
            }
            return originalResolver;
        }
    }

    private static final class ColumnBiomeResolver implements BiomeResolver {
        private final BiomeResolver fallback;
        private final Climate.ParameterList<Holder<Biome>> params;
        private final boolean isTerraBlender;
        private final Object vanillaTree;
        private final ClimateAstAnalyzer.DepthHoistedPlan depthPlan;
        private final int qx0;
        private final int qz0;
        private final int minQuartY;
        private final int quartHeight;

        private final boolean[] colReady = new boolean[16];
        private final Holder<Biome>[] constantCol;
        private final Object[][] colBiomes = new Object[16][];

        private final int[] shortlistIdx = new int[SHORTLIST_CAP];
        private final long[] shortlistD5 = new long[SHORTLIST_CAP];
        private final int[] baseShortlistIdx = new int[SHORTLIST_CAP];
        private final long[] baseShortlistD5 = new long[SHORTLIST_CAP];
        private final long[] colDepths;
        private final float[] depth2dScratch;

        @SuppressWarnings("unchecked")
        ColumnBiomeResolver(
                BiomeResolver fallback,
                Climate.ParameterList<Holder<Biome>> params,
                boolean isTerraBlender,
                Object vanillaTree,
                ClimateAstAnalyzer.DepthHoistedPlan depthPlan,
                int qx0,
                int qz0,
                int minQuartY,
                int quartHeight
        ) {
            this.fallback = fallback;
            this.params = params;
            this.isTerraBlender = isTerraBlender;
            this.vanillaTree = vanillaTree;
            this.depthPlan = depthPlan;
            this.qx0 = qx0;
            this.qz0 = qz0;
            this.minQuartY = minQuartY;
            this.quartHeight = quartHeight;
            this.constantCol = new Holder[16];
            this.colDepths = new long[quartHeight];
            this.depth2dScratch = depthPlan != null ? new float[depthPlan.slots2d().length] : null;
        }

        @Override
        @SuppressWarnings("unchecked")
        public Holder<Biome> getNoiseBiome(int qx, int qy, int qz, Climate.Sampler sampler) {
            int lx = qx - qx0;
            int lz = qz - qz0;
            int ly = qy - minQuartY;
            if ((lx & ~3) != 0 || (lz & ~3) != 0 || ly < 0 || ly >= quartHeight) {
                return fallback.getNoiseBiome(qx, qy, qz, sampler);
            }
            int colIdx = (lx << 2) | lz;
            if (!colReady[colIdx]) {
                computeColumn(colIdx, qx, qz, sampler);
                colReady[colIdx] = true;
            }
            Holder<Biome> constant = constantCol[colIdx];
            if (constant != null) {
                return constant;
            }
            return (Holder<Biome>) colBiomes[colIdx][ly];
        }

        @SuppressWarnings("unchecked")
        private void computeColumn(int colIdx, int qx, int qz, Climate.Sampler sampler) {
            TOTAL_COLUMNS.incrementAndGet();
            try {
                Object tree;
                Object baseTree = null;
                if (isTerraBlender) {
                    int uniq = (int) ReflectionBridge.TB_GET_UNIQUENESS.invoke(params, qx, minQuartY, qz);
                    tree = ReflectionBridge.TB_GET_TREE.invoke(params, uniq);
                    if (uniq != 0) {
                        baseTree = ReflectionBridge.TB_GET_TREE.invoke(params, 0);
                    }
                } else {
                    tree = vanillaTree;
                }

                if (!(tree instanceof FastClimateRTree<?> fastRaw)) {
                    if (LOGGED_WARN_COUNT.incrementAndGet() <= 5) {
                        GpuPregenMod.LOGGER.warn("BiomeColumnAccelerator: tree is not FastClimateRTree (tree={}, isTB={})",
                                tree != null ? tree.getClass().getName() : "null", isTerraBlender);
                    }
                    fillViaFallback(colIdx, qx, qz, sampler);
                    return;
                }
                FlatRTreeIndex<Holder<Biome>> flatTree = ((FastClimateRTree<Holder<Biome>>) fastRaw).gpuPregen$getFlatIndex();

                Climate.TargetPoint tp0 = sampler.sample(qx, minQuartY, qz);
                long t = tp0.temperature();
                long h = tp0.humidity();
                long c = tp0.continentalness();
                long e = tp0.erosion();
                long w = tp0.weirdness();

                if (depthPlan != null) {
                    int bx = QuartPos.toBlock(qx);
                    int bz = QuartPos.toBlock(qz);
                    DensityFunction[] slots2d = depthPlan.slots2d();
                    if (slots2d.length > 0) {
                        DensityFunction.SinglePointContext ctx =
                                new DensityFunction.SinglePointContext(bx, QuartPos.toBlock(minQuartY), bz);
                        for (int k = 0; k < slots2d.length; k++) {
                            depth2dScratch[k] = (float) slots2d[k].compute(ctx);
                        }
                    }
                    for (int ly = 0; ly < quartHeight; ly++) {
                        int by = QuartPos.toBlock(minQuartY + ly);
                        colDepths[ly] = Climate.quantizeCoord((float) depthPlan.evaluate(by, depth2dScratch, 0));
                    }
                } else {
                    colDepths[0] = tp0.depth();
                    for (int ly = 1; ly < quartHeight; ly++) {
                        colDepths[ly] = sampler.sample(qx, minQuartY + ly, qz).depth();
                    }
                }

                int count = flatTree.collectColumnShortlist(
                        t, h, c, e, w, colDepths, quartHeight, shortlistIdx, shortlistD5);
                if (count <= 0) {
                    fillViaFlatFullSearch(colIdx, flatTree, baseTree, t, h, c, e, w);
                    return;
                }

                SHORTLIST_SUM.addAndGet(count);
                if (count == 1) {
                    Holder<Biome> only = flatTree.getLeafValue(shortlistIdx[0]);
                    if (!isDeferred(only)) {
                        CONSTANT_COLUMNS.incrementAndGet();
                        constantCol[colIdx] = only;
                        return;
                    }
                }

                Object[] columnArr = new Object[quartHeight];
                FlatRTreeIndex<Holder<Biome>> baseFlat = null;
                int baseCount = -1;
                int lastLeafIdx = -1;
                int baseLastLeafIdx = -1;
                boolean allSame = true;
                Holder<Biome> firstBiome = null;

                for (int ly = 0; ly < quartHeight; ly++) {
                    long d = colDepths[ly];
                    lastLeafIdx = flatTree.evalShortlistIndex(shortlistIdx, shortlistD5, count, d, lastLeafIdx);
                    Holder<Biome> b = lastLeafIdx >= 0 ? flatTree.getLeafValue(lastLeafIdx) : null;
                    if (isDeferred(b) && baseTree instanceof FastClimateRTree<?> baseFastRaw) {
                        if (baseFlat == null) {
                            baseFlat = ((FastClimateRTree<Holder<Biome>>) baseFastRaw).gpuPregen$getFlatIndex();
                            baseCount = baseFlat.collectColumnShortlist(
                                    t, h, c, e, w, colDepths, quartHeight, baseShortlistIdx, baseShortlistD5);
                        }
                        if (baseCount > 0) {
                            baseLastLeafIdx = baseFlat.evalShortlistIndex(
                                    baseShortlistIdx, baseShortlistD5, baseCount, d, baseLastLeafIdx);
                            b = baseLastLeafIdx >= 0 ? baseFlat.getLeafValue(baseLastLeafIdx) : null;
                        } else {
                            baseLastLeafIdx = baseFlat.searchLeafIndex(t, h, c, e, d, w, baseLastLeafIdx);
                            b = baseFlat.getLeafValue(baseLastLeafIdx);
                        }
                    }
                    columnArr[ly] = b;
                    if (ly == 0) {
                        firstBiome = b;
                    } else if (b != firstBiome) {
                        allSame = false;
                    }
                }

                if (allSame && firstBiome != null) {
                    CONSTANT_COLUMNS.incrementAndGet();
                    constantCol[colIdx] = firstBiome;
                } else {
                    colBiomes[colIdx] = columnArr;
                }
            } catch (Throwable ex) {
                if (LOGGED_WARN_COUNT.incrementAndGet() <= 5) {
                    GpuPregenMod.LOGGER.warn("BiomeColumnAccelerator column fallback", ex);
                }
                fillViaFallback(colIdx, qx, qz, sampler);
            }
        }

        @SuppressWarnings("unchecked")
        private void fillViaFlatFullSearch(
                int colIdx,
                FlatRTreeIndex<Holder<Biome>> flatTree,
                Object baseTree,
                long t, long h, long c, long e, long w
        ) {
            Object[] columnArr = new Object[quartHeight];
            FlatRTreeIndex<Holder<Biome>> baseFlat = null;
            int lastLeafIdx = -1;
            int baseLastLeafIdx = -1;
            boolean allSame = true;
            Holder<Biome> firstBiome = null;
            for (int ly = 0; ly < quartHeight; ly++) {
                long d = colDepths[ly];
                lastLeafIdx = flatTree.searchLeafIndex(t, h, c, e, d, w, lastLeafIdx);
                Holder<Biome> b = flatTree.getLeafValue(lastLeafIdx);
                if (isDeferred(b) && baseTree instanceof FastClimateRTree<?> baseFastRaw) {
                    if (baseFlat == null) {
                        baseFlat = ((FastClimateRTree<Holder<Biome>>) baseFastRaw).gpuPregen$getFlatIndex();
                    }
                    baseLastLeafIdx = baseFlat.searchLeafIndex(t, h, c, e, d, w, baseLastLeafIdx);
                    b = baseFlat.getLeafValue(baseLastLeafIdx);
                }
                columnArr[ly] = b;
                if (ly == 0) {
                    firstBiome = b;
                } else if (b != firstBiome) {
                    allSame = false;
                }
            }
            if (allSame && firstBiome != null) {
                CONSTANT_COLUMNS.incrementAndGet();
                constantCol[colIdx] = firstBiome;
            } else {
                colBiomes[colIdx] = columnArr;
            }
        }

        private void fillViaFallback(int colIdx, int qx, int qz, Climate.Sampler sampler) {
            Object[] columnArr = new Object[quartHeight];
            for (int ly = 0; ly < quartHeight; ly++) {
                columnArr[ly] = fallback.getNoiseBiome(qx, minQuartY + ly, qz, sampler);
            }
            colBiomes[colIdx] = columnArr;
        }

        private static boolean isDeferred(Holder<Biome> holder) {
            return holder != null && holder.is(TB_DEFERRED_PLACEHOLDER);
        }
    }
}

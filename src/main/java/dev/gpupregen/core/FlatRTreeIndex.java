package dev.gpupregen.core;

import net.minecraft.world.level.biome.Climate;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.List;

/**
 * Primitive, allocation-free flattened representation of a {@link Climate.RTree}
 * preserving exact DFS traversal order and strict-{@code <} tie-breaking.
 *
 * <p>Supports both fast 6D point queries and 5D-pruned vertical column shortlisting
 * across all Y slices sharing fixed {@code (T, H, C, E, W)} coordinates.
 */
public final class FlatRTreeIndex<T> {

    private static final int DIMS = 7;

    private final int nodeCount;
    private final long[] nodeMin;
    private final long[] nodeMax;
    private final int[] childStart;
    private final int[] childCount;
    private final int[] nodeLeafIdx;

    private final int leafCount;
    private final long[] leafMin;
    private final long[] leafMax;
    private final Object[] leafValues;

    private static final class ReflectionHandles {
        static final Field RTREE_ROOT;
        static final Field NODE_PARAM_SPACE;
        static final Field SUBTREE_CHILDREN;
        static final Field LEAF_VALUE;
        static final Class<?> SUBTREE_CLASS;
        static final Class<?> LEAF_CLASS;

        static {
            try {
                Class<?> rtreeClass = Class.forName("net.minecraft.world.level.biome.Climate$RTree");
                Class<?> nodeClass = null;
                Field rootField = null;
                for (Field f : rtreeClass.getDeclaredFields()) {
                    if (!java.lang.reflect.Modifier.isStatic(f.getModifiers())
                            && f.getType() != ThreadLocal.class) {
                        f.setAccessible(true);
                        rootField = f;
                        nodeClass = f.getType();
                        break;
                    }
                }
                if (rootField == null || nodeClass == null) {
                    throw new IllegalStateException("Could not locate RTree.root field");
                }
                RTREE_ROOT = rootField;

                Field paramSpaceField = null;
                for (Field f : nodeClass.getDeclaredFields()) {
                    if (f.getType() == Climate.Parameter[].class) {
                        f.setAccessible(true);
                        paramSpaceField = f;
                        break;
                    }
                }
                if (paramSpaceField == null) {
                    throw new IllegalStateException("Could not locate Node.parameterSpace field");
                }
                NODE_PARAM_SPACE = paramSpaceField;

                Class<?> subTreeCls = null;
                Class<?> leafCls = null;
                for (Class<?> inner : rtreeClass.getDeclaredClasses()) {
                    if (nodeClass.isAssignableFrom(inner) && inner != nodeClass) {
                        boolean hasNodeArray = false;
                        for (Field f : inner.getDeclaredFields()) {
                            if (f.getType().isArray() && f.getType().getComponentType() == nodeClass) {
                                hasNodeArray = true;
                                break;
                            }
                        }
                        if (hasNodeArray) {
                            subTreeCls = inner;
                        } else {
                            leafCls = inner;
                        }
                    }
                }
                if (subTreeCls == null || leafCls == null) {
                    throw new IllegalStateException("Could not locate RTree SubTree/Leaf classes");
                }
                SUBTREE_CLASS = subTreeCls;
                LEAF_CLASS = leafCls;

                Field childrenField = null;
                for (Field f : subTreeCls.getDeclaredFields()) {
                    if (f.getType().isArray() && f.getType().getComponentType() == nodeClass) {
                        f.setAccessible(true);
                        childrenField = f;
                        break;
                    }
                }
                SUBTREE_CHILDREN = childrenField;

                Field valueField = null;
                for (Field f : leafCls.getDeclaredFields()) {
                    if (!java.lang.reflect.Modifier.isStatic(f.getModifiers())) {
                        f.setAccessible(true);
                        valueField = f;
                        break;
                    }
                }
                LEAF_VALUE = valueField;
            } catch (Throwable t) {
                throw new IllegalStateException("Failed to initialize FlatRTreeIndex reflection", t);
            }
        }
    }

    private FlatRTreeIndex(
            int nodeCount,
            long[] nodeMin,
            long[] nodeMax,
            int[] childStart,
            int[] childCount,
            int[] nodeLeafIdx,
            int leafCount,
            long[] leafMin,
            long[] leafMax,
            Object[] leafValues
    ) {
        this.nodeCount = nodeCount;
        this.nodeMin = nodeMin;
        this.nodeMax = nodeMax;
        this.childStart = childStart;
        this.childCount = childCount;
        this.nodeLeafIdx = nodeLeafIdx;
        this.leafCount = leafCount;
        this.leafMin = leafMin;
        this.leafMax = leafMax;
        this.leafValues = leafValues;
    }

    public static <T> FlatRTreeIndex<T> build(Object tree) {
        try {
            Object root = ReflectionHandles.RTREE_ROOT.get(tree);
            if (root == null) {
                return new FlatRTreeIndex<>(0, new long[0], new long[0], new int[0], new int[0], new int[0],
                        0, new long[0], new long[0], new Object[0]);
            }
            List<long[]> nMins = new ArrayList<>();
            List<long[]> nMaxs = new ArrayList<>();
            List<Integer> cStart = new ArrayList<>();
            List<Integer> cCount = new ArrayList<>();
            List<Integer> nLeafIdx = new ArrayList<>();

            List<long[]> lMins = new ArrayList<>();
            List<long[]> lMaxs = new ArrayList<>();
            List<Object> lVals = new ArrayList<>();

            // Allocate root slot 0, then BFS/level-wise child allocation while keeping DFS leaf order
            // Using explicit DFS-order child blocks: reserve children contiguous block per SubTree
            buildSubTree(root, nMins, nMaxs, cStart, cCount, nLeafIdx, lMins, lMaxs, lVals);

            int nc = nMins.size();
            long[] flatNMin = new long[nc * DIMS];
            long[] flatNMax = new long[nc * DIMS];
            int[] flatCStart = new int[nc];
            int[] flatCCount = new int[nc];
            int[] flatNLeaf = new int[nc];
            for (int i = 0; i < nc; i++) {
                System.arraycopy(nMins.get(i), 0, flatNMin, i * DIMS, DIMS);
                System.arraycopy(nMaxs.get(i), 0, flatNMax, i * DIMS, DIMS);
                flatCStart[i] = cStart.get(i);
                flatCCount[i] = cCount.get(i);
                flatNLeaf[i] = nLeafIdx.get(i);
            }

            int lc = lVals.size();
            long[] flatLMin = new long[lc * DIMS];
            long[] flatLMax = new long[lc * DIMS];
            for (int i = 0; i < lc; i++) {
                System.arraycopy(lMins.get(i), 0, flatLMin, i * DIMS, DIMS);
                System.arraycopy(lMaxs.get(i), 0, flatLMax, i * DIMS, DIMS);
            }
            return new FlatRTreeIndex<>(
                    nc, flatNMin, flatNMax, flatCStart, flatCCount, flatNLeaf,
                    lc, flatLMin, flatLMax, lVals.toArray());
        } catch (Throwable t) {
            throw new IllegalStateException("Failed to flatten Climate.RTree", t);
        }
    }

    private static int buildSubTree(
            Object node,
            List<long[]> nMins,
            List<long[]> nMaxs,
            List<Integer> cStart,
            List<Integer> cCount,
            List<Integer> nLeafIdx,
            List<long[]> lMins,
            List<long[]> lMaxs,
            List<Object> lVals
    ) throws Exception {
        int myIdx = nMins.size();
        Climate.Parameter[] ps = (Climate.Parameter[]) ReflectionHandles.NODE_PARAM_SPACE.get(node);
        long[] mins = new long[DIMS];
        long[] maxs = new long[DIMS];
        for (int d = 0; d < DIMS; d++) {
            mins[d] = ps[d].min();
            maxs[d] = ps[d].max();
        }
        nMins.add(mins);
        nMaxs.add(maxs);
        cStart.add(-1);
        cCount.add(0);
        nLeafIdx.add(-1);

        if (ReflectionHandles.LEAF_CLASS.isInstance(node)) {
            int leafIdx = lVals.size();
            lMins.add(mins);
            lMaxs.add(maxs);
            lVals.add(ReflectionHandles.LEAF_VALUE.get(node));
            nLeafIdx.set(myIdx, leafIdx);
            return myIdx;
        }

        Object[] children = (Object[]) ReflectionHandles.SUBTREE_CHILDREN.get(node);
        if (children == null || children.length == 0) {
            return myIdx;
        }
        // Reserve contiguous child slots first? No, we store child indices in a pre-order block or recurse:
        // Actually, reserve children slots immediately so childStart..childStart+childCount-1 are contiguous!
        int firstChildSlot = nMins.size();
        for (int i = 0; i < children.length; i++) {
            nMins.add(null);
            nMaxs.add(null);
            cStart.add(-1);
            cCount.add(0);
            nLeafIdx.add(-1);
        }
        cStart.set(myIdx, firstChildSlot);
        cCount.set(myIdx, children.length);

        for (int i = 0; i < children.length; i++) {
            populateAtSlot(firstChildSlot + i, children[i], nMins, nMaxs, cStart, cCount, nLeafIdx, lMins, lMaxs, lVals);
        }
        return myIdx;
    }

    private static void populateAtSlot(
            int slot,
            Object node,
            List<long[]> nMins,
            List<long[]> nMaxs,
            List<Integer> cStart,
            List<Integer> cCount,
            List<Integer> nLeafIdx,
            List<long[]> lMins,
            List<long[]> lMaxs,
            List<Object> lVals
    ) throws Exception {
        Climate.Parameter[] ps = (Climate.Parameter[]) ReflectionHandles.NODE_PARAM_SPACE.get(node);
        long[] mins = new long[DIMS];
        long[] maxs = new long[DIMS];
        for (int d = 0; d < DIMS; d++) {
            mins[d] = ps[d].min();
            maxs[d] = ps[d].max();
        }
        nMins.set(slot, mins);
        nMaxs.set(slot, maxs);

        if (ReflectionHandles.LEAF_CLASS.isInstance(node)) {
            int leafIdx = lVals.size();
            lMins.add(mins);
            lMaxs.add(maxs);
            lVals.add(ReflectionHandles.LEAF_VALUE.get(node));
            nLeafIdx.set(slot, leafIdx);
            return;
        }

        Object[] children = (Object[]) ReflectionHandles.SUBTREE_CHILDREN.get(node);
        if (children == null || children.length == 0) {
            return;
        }
        int firstChildSlot = nMins.size();
        for (int i = 0; i < children.length; i++) {
            nMins.add(null);
            nMaxs.add(null);
            cStart.add(-1);
            cCount.add(0);
            nLeafIdx.add(-1);
        }
        cStart.set(slot, firstChildSlot);
        cCount.set(slot, children.length);

        for (int i = 0; i < children.length; i++) {
            populateAtSlot(firstChildSlot + i, children[i], nMins, nMaxs, cStart, cCount, nLeafIdx, lMins, lMaxs, lVals);
        }
    }

    public int getLeafCount() {
        return leafCount;
    }

    @SuppressWarnings("unchecked")
    public T getLeafValue(int leafIdx) {
        return (T) leafValues[leafIdx];
    }

    public int searchLeafIndex(long t, long h, long c, long e, long d, long w) {
        return searchLeafIndex(t, h, c, e, d, w, -1);
    }

    public int searchLeafIndex(long t, long h, long c, long e, long d, long w, int lastLeafIdx) {
        if (nodeCount == 0) {
            return -1;
        }
        long initDist = Long.MAX_VALUE;
        if (lastLeafIdx >= 0 && lastLeafIdx < leafCount) {
            initDist = dist6D(leafMin, leafMax, lastLeafIdx * DIMS, t, h, c, e, d, w);
            if (initDist == 0L) {
                return lastLeafIdx;
            }
        }
        long[] best = { initDist, lastLeafIdx };
        searchNode6D(0, t, h, c, e, d, w, best);
        return (int) best[1];
    }

    @SuppressWarnings("unchecked")
    public T search(Climate.TargetPoint tp) {
        int idx = searchLeafIndex(
                tp.temperature(),
                tp.humidity(),
                tp.continentalness(),
                tp.erosion(),
                tp.depth(),
                tp.weirdness());
        return idx >= 0 ? (T) leafValues[idx] : null;
    }

    private void searchNode6D(int nodeIdx, long t, long h, long c, long e, long d, long w, long[] best) {
        int leafIdx = nodeLeafIdx[nodeIdx];
        if (leafIdx >= 0) {
            long dist = dist6D(nodeMin, nodeMax, nodeIdx * DIMS, t, h, c, e, d, w);
            if (dist < best[0]) {
                best[0] = dist;
                best[1] = leafIdx;
            }
            return;
        }
        int start = childStart[nodeIdx];
        int count = childCount[nodeIdx];
        for (int i = 0; i < count; i++) {
            int child = start + i;
            long childDist = dist6D(nodeMin, nodeMax, child * DIMS, t, h, c, e, d, w);
            if (childDist < best[0]) {
                searchNode6D(child, t, h, c, e, d, w, best);
            }
        }
    }

    /**
     * Collects the exact minimal subset of leaves that can win at any {@code depth} in
     * {@code colDepths[0..colLen-1]} for fixed {@code (t, h, c, e, w)}, along with each
     * candidate's precomputed 5D+offset squared distance {@code outLeafD5}.
     *
     * <p>Returns the number of shortlist entries written (or {@code -1} if {@code outLeafIndices}
     * is too small, in which case callers should fall back to {@link #searchLeafIndex}).
     */
    public int collectColumnShortlist(
            long t,
            long h,
            long c,
            long e,
            long w,
            long[] colDepths,
            int colLen,
            int[] outLeafIndices,
            long[] outLeafD5
    ) {
        if (nodeCount == 0 || leafCount == 0 || colLen <= 0) {
            return 0;
        }
        long minD = Long.MAX_VALUE;
        long maxD = Long.MIN_VALUE;
        for (int ly = 0; ly < colLen; ly++) {
            long d = colDepths[ly];
            if (d < minD) minD = d;
            if (d > maxD) maxD = d;
        }

        // Collect up to 3 distinct probe leaves (at minD, 0, maxD) and compute the exact
        // tightest column upper bound: max_{ly} min_{probe} dist6D(probe, colDepths[ly]).
        int[] probes = new int[3];
        long[] probeD5 = new long[3];
        int probeCount = 0;

        int pMin = searchLeafIndex(t, h, c, e, minD, w);
        if (pMin >= 0) {
            probes[probeCount] = pMin;
            probeD5[probeCount++] = dist5D(leafMin, leafMax, pMin * DIMS, t, h, c, e, w);
        }
        if (maxD != minD) {
            int pMax = searchLeafIndex(t, h, c, e, maxD, w);
            if (pMax >= 0 && pMax != pMin) {
                probes[probeCount] = pMax;
                probeD5[probeCount++] = dist5D(leafMin, leafMax, pMax * DIMS, t, h, c, e, w);
            }
        }
        if (minD < 0L && maxD > 0L) {
            int pZero = searchLeafIndex(t, h, c, e, 0L, w);
            if (pZero >= 0 && pZero != probes[0] && (probeCount < 2 || pZero != probes[1])) {
                probes[probeCount] = pZero;
                probeD5[probeCount++] = dist5D(leafMin, leafMax, pZero * DIMS, t, h, c, e, w);
            }
        }

        long bestUB = Long.MAX_VALUE;
        if (probeCount > 0) {
            bestUB = 0L;
            for (int ly = 0; ly < colLen; ly++) {
                long d = colDepths[ly];
                long bestAtY = Long.MAX_VALUE;
                for (int p = 0; p < probeCount; p++) {
                    int base = probes[p] * DIMS;
                    long dd = axisDist(leafMin[base + 4], leafMax[base + 4], d);
                    long d6 = probeD5[p] + dd * dd;
                    if (d6 < bestAtY) {
                        bestAtY = d6;
                    }
                }
                if (bestAtY > bestUB) {
                    bestUB = bestAtY;
                }
            }
        }

        int[] countHolder = { 0 };
        collect5D(0, t, h, c, e, w, bestUB, outLeafIndices, outLeafD5, countHolder);
        return countHolder[0];
    }

    private void collect5D(
            int nodeIdx,
            long t,
            long h,
            long c,
            long e,
            long w,
            long bestUB,
            int[] outLeafIndices,
            long[] outLeafD5,
            int[] countHolder
    ) {
        if (countHolder[0] < 0) {
            return;
        }
        int leafIdx = nodeLeafIdx[nodeIdx];
        if (leafIdx >= 0) {
            long d5 = dist5D(nodeMin, nodeMax, nodeIdx * DIMS, t, h, c, e, w);
            if (d5 <= bestUB) {
                int pos = countHolder[0];
                if (pos >= outLeafIndices.length) {
                    countHolder[0] = -1;
                    return;
                }
                outLeafIndices[pos] = leafIdx;
                outLeafD5[pos] = d5;
                countHolder[0] = pos + 1;
            }
            return;
        }
        int start = childStart[nodeIdx];
        int count = childCount[nodeIdx];
        for (int i = 0; i < count; i++) {
            int child = start + i;
            long childD5 = dist5D(nodeMin, nodeMax, child * DIMS, t, h, c, e, w);
            if (childD5 <= bestUB) {
                collect5D(child, t, h, c, e, w, bestUB, outLeafIndices, outLeafD5, countHolder);
                if (countHolder[0] < 0) {
                    return;
                }
            }
        }
    }

    @SuppressWarnings("unchecked")
    public T evalShortlist(int[] leafIndices, long[] leafD5, int count, long d) {
        int bestLeaf = evalShortlistIndex(leafIndices, leafD5, count, d, -1);
        return bestLeaf >= 0 ? (T) leafValues[bestLeaf] : null;
    }

    public int evalShortlistIndex(int[] leafIndices, long[] leafD5, int count, long d, int lastLeafIdx) {
        long bestDist = Long.MAX_VALUE;
        int bestLeaf = -1;
        if (lastLeafIdx >= 0) {
            int base = lastLeafIdx * DIMS;
            long d5 = dist5DOnlyFromLeaf(base, leafIndices, leafD5, count);
            if (d5 >= 0L) {
                long dd = axisDist(leafMin[base + 4], leafMax[base + 4], d);
                bestDist = d5 + dd * dd;
                bestLeaf = lastLeafIdx;
            }
        }
        for (int i = 0; i < count; i++) {
            int leafIdx = leafIndices[i];
            int base = leafIdx * DIMS;
            long dd = axisDist(leafMin[base + 4], leafMax[base + 4], d);
            long total = leafD5[i] + dd * dd;
            if (total < bestDist) {
                bestDist = total;
                bestLeaf = leafIdx;
            }
        }
        return bestLeaf;
    }

    private static long dist5DOnlyFromLeaf(int ignoredBase, int[] leafIndices, long[] leafD5, int count) {
        int targetLeaf = ignoredBase / DIMS;
        for (int i = 0; i < count; i++) {
            if (leafIndices[i] == targetLeaf) {
                return leafD5[i];
            }
        }
        return -1L;
    }

    private long maxDistOverDepthRange(int leafIdx, long t, long h, long c, long e, long w, long minD, long maxD) {
        int base = leafIdx * DIMS;
        long d5 = dist5D(leafMin, leafMax, base, t, h, c, e, w);
        long dLo = axisDist(leafMin[base + 4], leafMax[base + 4], minD);
        long dHi = axisDist(leafMin[base + 4], leafMax[base + 4], maxD);
        long maxDd = Math.max(dLo, dHi);
        return d5 + maxDd * maxDd;
    }

    private static long dist6D(long[] mins, long[] maxs, int base, long t, long h, long c, long e, long d, long w) {
        long dt = axisDist(mins[base], maxs[base], t);
        long dh = axisDist(mins[base + 1], maxs[base + 1], h);
        long dc = axisDist(mins[base + 2], maxs[base + 2], c);
        long de = axisDist(mins[base + 3], maxs[base + 3], e);
        long dd = axisDist(mins[base + 4], maxs[base + 4], d);
        long dw = axisDist(mins[base + 5], maxs[base + 5], w);
        long doff = axisDist(mins[base + 6], maxs[base + 6], 0L);
        return dt * dt + dh * dh + dc * dc + de * de + dd * dd + dw * dw + doff * doff;
    }

    private static long dist5D(long[] mins, long[] maxs, int base, long t, long h, long c, long e, long w) {
        long dt = axisDist(mins[base], maxs[base], t);
        long dh = axisDist(mins[base + 1], maxs[base + 1], h);
        long dc = axisDist(mins[base + 2], maxs[base + 2], c);
        long de = axisDist(mins[base + 3], maxs[base + 3], e);
        long dw = axisDist(mins[base + 5], maxs[base + 5], w);
        long doff = axisDist(mins[base + 6], maxs[base + 6], 0L);
        return dt * dt + dh * dh + dc * dc + de * de + dw * dw + doff * doff;
    }

    private static long axisDist(long min, long max, long val) {
        if (val > max) {
            return val - max;
        }
        if (min > val) {
            return min - val;
        }
        return 0L;
    }
}

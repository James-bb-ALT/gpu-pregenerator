package dev.gpupregen.algo;

import java.util.ArrayList;
import java.util.List;

/**
 * Streaming, O(1)-memory chunk coordinate planner that groups chunks into 32x32 (.mca) regions
 * ordered outward from the spawn region, and traverses each region along a 32x32 Hilbert
 * space-filling curve for maximum cache and disk-write locality.
 */
public final class HilbertChunkPlanner {

    public static final int REGION_SIZE = 32;
    private static final int REGION_CELLS = REGION_SIZE * REGION_SIZE;

    public record ChunkCoord(int x, int z) {
    }

    private final int centerX;
    private final int centerZ;
    private final int radius;
    private final long totalChunks;

    private final int minRx;
    private final int maxRx;
    private final int minRz;
    private final int maxRz;
    private final int centerRx;
    private final int centerRz;
    private final int maxRegionShell;

    // Region-spiral state
    private int currentShell = 0;
    private int shellIdx = 0;
    private final List<long[]> shellRegions = new ArrayList<>();

    // Current region & Hilbert index [0..1023]
    private int currentRx;
    private int currentRz;
    private int hilbertIndex = REGION_CELLS;
    private long emittedCount = 0L;

    public HilbertChunkPlanner(int centerX, int centerZ, int radius) {
        if (radius < 0) {
            throw new IllegalArgumentException("radius must be >= 0");
        }
        this.centerX = centerX;
        this.centerZ = centerZ;
        this.radius = radius;
        this.totalChunks = radius == 0 ? 0L : ((2L * radius + 1L) * (2L * radius + 1L));

        int minCx = centerX - radius;
        int maxCx = centerX + radius;
        int minCz = centerZ - radius;
        int maxCz = centerZ + radius;

        this.minRx = Math.floorDiv(minCx, REGION_SIZE);
        this.maxRx = Math.floorDiv(maxCx, REGION_SIZE);
        this.minRz = Math.floorDiv(minCz, REGION_SIZE);
        this.maxRz = Math.floorDiv(maxCz, REGION_SIZE);

        this.centerRx = Math.floorDiv(centerX, REGION_SIZE);
        this.centerRz = Math.floorDiv(centerZ, REGION_SIZE);

        int dxMax = Math.max(Math.abs(maxRx - centerRx), Math.abs(minRx - centerRx));
        int dzMax = Math.max(Math.abs(maxRz - centerRz), Math.abs(minRz - centerRz));
        this.maxRegionShell = Math.max(dxMax, dzMax);

        if (this.totalChunks > 0) {
            buildShellRegions(0);
            advanceToNextRegion();
        }
    }

    public long getTotalChunks() {
        return totalChunks;
    }

    public long getEmittedCount() {
        return emittedCount;
    }

    public boolean hasNext() {
        return emittedCount < totalChunks;
    }

    /**
     * Returns up to {@code maxCount} chunk coordinates in Hilbert-region order.
     */
    public List<ChunkCoord> nextBatch(int maxCount) {
        List<ChunkCoord> batch = new ArrayList<>(Math.min(maxCount, 256));
        while (batch.size() < maxCount && emittedCount < totalChunks) {
            if (hilbertIndex >= REGION_CELLS) {
                if (!advanceToNextRegion()) {
                    break;
                }
            }
            int[] local = hilbertD2XY(REGION_SIZE, hilbertIndex++);
            int cx = currentRx * REGION_SIZE + local[0];
            int cz = currentRz * REGION_SIZE + local[1];
            if (Math.abs(cx - centerX) <= radius && Math.abs(cz - centerZ) <= radius) {
                batch.add(new ChunkCoord(cx, cz));
                emittedCount++;
            }
        }
        return batch;
    }

    private boolean advanceToNextRegion() {
        while (currentShell <= maxRegionShell) {
            if (shellIdx < shellRegions.size()) {
                long[] r = shellRegions.get(shellIdx++);
                currentRx = (int) r[0];
                currentRz = (int) r[1];
                hilbertIndex = 0;
                return true;
            }
            currentShell++;
            if (currentShell <= maxRegionShell) {
                buildShellRegions(currentShell);
            }
        }
        return false;
    }

    private void buildShellRegions(int shell) {
        shellRegions.clear();
        shellIdx = 0;
        if (shell == 0) {
            addRegionIfInBounds(centerRx, centerRz);
            return;
        }
        // Top & bottom edges of the Chebyshev ring
        for (int rx = centerRx - shell; rx <= centerRx + shell; rx++) {
            addRegionIfInBounds(rx, centerRz - shell);
            addRegionIfInBounds(rx, centerRz + shell);
        }
        // Left & right edges (excluding corners)
        for (int rz = centerRz - shell + 1; rz <= centerRz + shell - 1; rz++) {
            addRegionIfInBounds(centerRx - shell, rz);
            addRegionIfInBounds(centerRx + shell, rz);
        }
    }

    private void addRegionIfInBounds(int rx, int rz) {
        if (rx >= minRx && rx <= maxRx && rz >= minRz && rz <= maxRz) {
            shellRegions.add(new long[]{rx, rz});
        }
    }

    /**
     * Converts a 1D Hilbert index {@code d} in [0, n*n) to 2D coordinates (x, y) in [0, n),
     * where {@code n} is a power of two (32 for Minecraft .mca regions).
     */
    public static int[] hilbertD2XY(int n, int d) {
        int x = 0;
        int y = 0;
        int t = d;
        for (int s = 1; s < n; s <<= 1) {
            int rx = 1 & (t / 2);
            int ry = 1 & (t ^ rx);
            if (ry == 0) {
                if (rx == 1) {
                    x = s - 1 - x;
                    y = s - 1 - y;
                }
                int tmp = x;
                x = y;
                y = tmp;
            }
            x += s * rx;
            y += s * ry;
            t >>>= 2;
        }
        return new int[]{x, y};
    }
}

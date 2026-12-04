package dev.gpupregen.core;

import java.util.Comparator;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;
import java.util.stream.Collectors;

/**
 * Tracks per-{@code ChunkStatus} synchronous dispatch time and end-to-end completion
 * wall time summed across worker threads during first-launch pregeneration.
 */
public final class StageTimingTracker {

    private static final ConcurrentHashMap<String, StageStats> STATS = new ConcurrentHashMap<>();

    private static final class StageStats {
        final LongAdder count = new LongAdder();
        final LongAdder syncNanos = new LongAdder();
        final LongAdder totalNanos = new LongAdder();
    }

    private StageTimingTracker() {
    }

    public static void reset() {
        STATS.clear();
    }

    public static void recordSync(String stage, long syncNs) {
        StageStats stats = STATS.computeIfAbsent(stage, ignored -> new StageStats());
        stats.count.increment();
        stats.syncNanos.add(syncNs);
    }

    public static void recordTotal(String stage, long totalNs) {
        StageStats stats = STATS.computeIfAbsent(stage, ignored -> new StageStats());
        stats.totalNanos.add(totalNs);
    }

    public static String formatSummary() {
        if (STATS.isEmpty()) {
            return "none";
        }
        return STATS.entrySet().stream()
                .sorted(Comparator.comparingLong((Map.Entry<String, StageStats> e) -> e.getValue().totalNanos.sum()).reversed())
                .map(e -> {
                    StageStats s = e.getValue();
                    double syncSec = s.syncNanos.sum() / 1_000_000_000.0;
                    double totalSec = s.totalNanos.sum() / 1_000_000_000.0;
                    return String.format("%s(n=%d, sync=%.2fs, total=%.2fs)",
                            e.getKey(), s.count.sum(), syncSec, totalSec);
                })
                .collect(Collectors.joining(", "));
    }
}

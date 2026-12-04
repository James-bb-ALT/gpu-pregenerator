package dev.gpupregen.core;

import dev.gpupregen.GpuPregenMod;
import net.minecraft.core.Holder;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.level.WorldGenRegion;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.ChunkStatus;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.PalettedContainerRO;
import net.minecraft.world.level.levelgen.SurfaceRules;
import net.minecraft.world.level.levelgen.VerticalAnchor;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.lang.reflect.RecordComponent;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Specializes modded compatibility and multi-biome {@link SurfaceRules.RuleSource} trees per chunk
 * using the finite biome set of the chunk and its 1-quart Voronoi border.
 *
 * <p>Partial evaluation + structural canonicalization removes inactive biome branches and custom
 * modded {@link SurfaceRules.ConditionSource}s so downstream engines (including SuperChunk's
 * {@code DeepSurfaceRules}, {@code DeepSurfacePass}, and {@code CeilingDepth}) can analyze pure
 * vanilla rules without {@code gpu_pregen} touching {@code SurfaceSystem} or {@code SurfaceRules}.
 */
public final class SurfaceRuleNormalizer {

    private static final int MAX_DEPTH = 64;

    private static final String CLS_LITHOSTITCHED = "dev.worldgen.lithostitched.worldgen.surface.LithostitchedSurfaceRules$TransientMergedRuleSource";
    private static final String CLS_BLUEPRINT = "com.teamabnormals.blueprint.core.registry.BlueprintSurfaceRules$TransientMergedRuleSource";
    private static final String CLS_CITADEL = "com.github.alexthe666.citadel.server.generation.CitadelSurfaceRuleWrapper";
    private static final String CLS_TERRABLENDER = "terrablender.worldgen.surface.NamespacedSurfaceRuleSource";

    private static final Comparator<ResourceKey<Biome>> BIOME_KEY_ORDER =
            Comparator.comparing(ResourceKey::location);

    private static final Map<SurfaceRules.RuleSource, RootCache> ROOT_CACHES =
            Collections.synchronizedMap(new IdentityHashMap<>());

    private static final Set<SurfaceRules.RuleSource> LOGGED_ROOTS =
            Collections.synchronizedSet(Collections.newSetFromMap(new IdentityHashMap<>()));

    private static final AtomicLong SPECIALIZED_CHUNKS = new AtomicLong();
    private static final AtomicLong FALLBACK_CHUNKS = new AtomicLong();
    private static final AtomicLong TOTAL_BIOMES_SUM = new AtomicLong();
    private static final AtomicLong SPECIALIZED_NODES_SUM = new AtomicLong();
    private static final AtomicInteger LOGGED_WARN_COUNT = new AtomicInteger();
    private static final AtomicBoolean LOGGED_FIRST_SPEC = new AtomicBoolean(false);

    /**
     * Lazy obfuscation-proof reflection handles for package-private vanilla {@link SurfaceRules} types.
     */
    private static final class VanillaSurfaceReflection {
        static final Class<?> SEQUENCE_CLASS;
        static final Class<?> TEST_CLASS;
        static final Class<?> BLOCK_CLASS;
        static final Class<?> NOT_CLASS;
        static final Class<?> BIOME_COND_CLASS;

        static final Method SEQUENCE_ACCESSOR;
        static final Method TEST_IF_TRUE_ACCESSOR;
        static final Method TEST_THEN_RUN_ACCESSOR;
        static final Method NOT_TARGET_ACCESSOR;
        static final Field BIOME_LIST_FIELD;
        static final SurfaceRules.RuleSource EMPTY_RULE;

        static {
            try {
                SurfaceRules.RuleSource blockSample = SurfaceRules.state(null);
                BLOCK_CLASS = blockSample.getClass();

                SurfaceRules.RuleSource seqSample = SurfaceRules.sequence(blockSample, blockSample);
                SEQUENCE_CLASS = seqSample.getClass();
                RecordComponent[] seqComps = SEQUENCE_CLASS.getRecordComponents();
                SEQUENCE_ACCESSOR = seqComps[0].getAccessor();
                SEQUENCE_ACCESSOR.setAccessible(true);

                SurfaceRules.ConditionSource steepSample = SurfaceRules.steep();
                SurfaceRules.RuleSource testSample = SurfaceRules.ifTrue(steepSample, seqSample);
                TEST_CLASS = testSample.getClass();
                RecordComponent[] testComps = TEST_CLASS.getRecordComponents();
                TEST_IF_TRUE_ACCESSOR = testComps[0].getAccessor();
                TEST_IF_TRUE_ACCESSOR.setAccessible(true);
                TEST_THEN_RUN_ACCESSOR = testComps[1].getAccessor();
                TEST_THEN_RUN_ACCESSOR.setAccessible(true);

                EMPTY_RULE = SurfaceRules.ifTrue(
                        SurfaceRules.verticalGradient(
                                "gpupregen:empty",
                                VerticalAnchor.aboveBottom(-100),
                                VerticalAnchor.aboveBottom(-99)),
                        SurfaceRules.bandlands());

                SurfaceRules.ConditionSource notSample = SurfaceRules.not(steepSample);
                NOT_CLASS = notSample.getClass();
                RecordComponent[] notComps = NOT_CLASS.getRecordComponents();
                NOT_TARGET_ACCESSOR = notComps[0].getAccessor();
                NOT_TARGET_ACCESSOR.setAccessible(true);

                SurfaceRules.ConditionSource biomeSample = SurfaceRules.isBiome();
                BIOME_COND_CLASS = biomeSample.getClass();
                Field foundBiomeList = null;
                for (Field f : BIOME_COND_CLASS.getDeclaredFields()) {
                    if (f.getType() == List.class) {
                        f.setAccessible(true);
                        foundBiomeList = f;
                        break;
                    }
                }
                if (foundBiomeList == null) {
                    throw new IllegalStateException("Could not locate List<ResourceKey<Biome>> field on "
                            + BIOME_COND_CLASS.getName());
                }
                BIOME_LIST_FIELD = foundBiomeList;
            } catch (Throwable t) {
                GpuPregenMod.LOGGER.error("VanillaSurfaceReflection initialization failed", t);
                throw new IllegalStateException("VanillaSurfaceReflection initialization failed", t);
            }
        }

        private VanillaSurfaceReflection() {
        }
    }

    private static final class CachedResult {
        final SurfaceRules.RuleSource rule;
        final int nodeCount;

        CachedResult(SurfaceRules.RuleSource rule, int nodeCount) {
            this.rule = rule;
            this.nodeCount = nodeCount;
        }
    }

    private static final class RootCache {
        final int originalNodeCount;
        final ConcurrentHashMap<Set<ResourceKey<Biome>>, CachedResult> byBiomeSet = new ConcurrentHashMap<>();
        final ConcurrentHashMap<SurfaceRules.RuleSource, SurfaceRules.RuleSource> canonicalTrees = new ConcurrentHashMap<>();

        RootCache(int originalNodeCount) {
            this.originalNodeCount = originalNodeCount;
        }
    }

    private static final class CondResult {
        static final CondResult ALWAYS_TRUE = new CondResult(null, Collections.emptySet(), false);
        static final CondResult ALWAYS_FALSE = new CondResult(null, Collections.emptySet(), false);

        final SurfaceRules.ConditionSource cond;
        final Set<ResourceKey<Biome>> narrowBiomes;
        final boolean isExactBiomeSet;

        CondResult(SurfaceRules.ConditionSource cond, Set<ResourceKey<Biome>> narrowBiomes, boolean isExactBiomeSet) {
            this.cond = cond;
            this.narrowBiomes = narrowBiomes;
            this.isExactBiomeSet = isExactBiomeSet;
        }

        static CondResult reduced(
                SurfaceRules.ConditionSource cond,
                Set<ResourceKey<Biome>> narrowBiomes,
                boolean isExactBiomeSet
        ) {
            return new CondResult(cond, narrowBiomes, isExactBiomeSet);
        }
    }

    private SurfaceRuleNormalizer() {
    }

    /**
     * Returns a specialized, cached, structurally canonical {@link SurfaceRules.RuleSource} tailored
     * to the biomes present in {@code chunk} and its 1-quart Voronoi border in {@code region}.
     * Falls back cleanly to {@code root} if borders are unavailable or any error occurs.
     */
    public static SurfaceRules.RuleSource specializeForChunk(
            SurfaceRules.RuleSource root,
            WorldGenRegion region,
            ChunkAccess chunk
    ) {
        if (root == null) {
            return null;
        }
        if (Boolean.getBoolean("gpupregen.disableAccelerators")) {
            return root;
        }
        if (region == null || chunk == null || !region.getCenter().equals(chunk.getPos())) {
            FALLBACK_CHUNKS.incrementAndGet();
            return root;
        }
        try {
            Set<ResourceKey<Biome>> chunkBiomes = collectChunkAndBorderBiomes(region, chunk);
            if (chunkBiomes == null || chunkBiomes.isEmpty()) {
                FALLBACK_CHUNKS.incrementAndGet();
                return root;
            }
            CachedResult result = specializeForBiomesInternal(root, chunkBiomes);
            SPECIALIZED_CHUNKS.incrementAndGet();
            TOTAL_BIOMES_SUM.addAndGet(chunkBiomes.size());
            SPECIALIZED_NODES_SUM.addAndGet(result.nodeCount);
            return result.rule;
        } catch (Throwable t) {
            FALLBACK_CHUNKS.incrementAndGet();
            if (LOGGED_WARN_COUNT.incrementAndGet() <= 5) {
                GpuPregenMod.LOGGER.warn("SurfaceRuleNormalizer failed cleanly; keeping original RuleSource", t);
            }
            return root;
        }
    }

    /**
     * Package-private test hook allowing unit tests to specialize a rule tree directly against a
     * fixed set of biomes without constructing a {@link WorldGenRegion}.
     */
    static SurfaceRules.RuleSource specializeForBiomes(
            SurfaceRules.RuleSource root,
            Set<ResourceKey<Biome>> allowedBiomes
    ) {
        if (root == null) {
            return null;
        }
        if (allowedBiomes == null || allowedBiomes.isEmpty()) {
            return root;
        }
        return specializeForBiomesInternal(root, allowedBiomes).rule;
    }

    static SurfaceRules.RuleSource emptyRule() {
        return VanillaSurfaceReflection.EMPTY_RULE;
    }

    /**
     * Resets per-session telemetry counters while preserving compiled rule caches across chunks.
     */
    public static void resetStats() {
        SPECIALIZED_CHUNKS.set(0L);
        FALLBACK_CHUNKS.set(0L);
        TOTAL_BIOMES_SUM.set(0L);
        SPECIALIZED_NODES_SUM.set(0L);
        LOGGED_FIRST_SPEC.set(false);
    }

    /**
     * Formats per-session telemetry counters for the pregeneration summary log.
     */
    public static String formatSummary() {
        long spec = SPECIALIZED_CHUNKS.get();
        long fb = FALLBACK_CHUNKS.get();
        double avgBiomes = spec > 0L ? (double) TOTAL_BIOMES_SUM.get() / (double) spec : 0.0;
        double avgNodes = spec > 0L ? (double) SPECIALIZED_NODES_SUM.get() / (double) spec : 0.0;
        int origNodes = 0;
        int uniqueSets = 0;
        int canonicalTrees = 0;
        synchronized (ROOT_CACHES) {
            for (RootCache rc : ROOT_CACHES.values()) {
                origNodes = Math.max(origNodes, rc.originalNodeCount);
                uniqueSets += rc.byBiomeSet.size();
                canonicalTrees += rc.canonicalTrees.size();
            }
        }
        return String.format(
                "specialized=%d, fallback=%d, avgBiomes=%.2f, nodes=%d->%.1f, uniqueBiomeSets=%d, canonicalTrees=%d",
                spec, fb, avgBiomes, origNodes, avgNodes, uniqueSets, canonicalTrees);
    }

    private static Set<ResourceKey<Biome>> collectChunkAndBorderBiomes(WorldGenRegion region, ChunkAccess chunk) {
        Set<Holder<Biome>> holders = new HashSet<>(8);
        for (LevelChunkSection section : chunk.getSections()) {
            section.getBiomes().getAll(holders::add);
        }

        ChunkPos center = chunk.getPos();
        int cx = center.x;
        int cz = center.z;

        for (int dx = -1; dx <= 1; dx++) {
            for (int dz = -1; dz <= 1; dz++) {
                if (dx == 0 && dz == 0) {
                    continue;
                }
                int nx = cx + dx;
                int nz = cz + dz;
                if (!region.hasChunk(nx, nz)) {
                    return null;
                }
                ChunkAccess neighbor = region.getChunk(nx, nz, ChunkStatus.BIOMES, false);
                if (neighbor == null) {
                    return null;
                }

                int qxMin = (dx == -1) ? 3 : 0;
                int qxMax = (dx == 1) ? 0 : 3;
                int qzMin = (dz == -1) ? 3 : 0;
                int qzMax = (dz == 1) ? 0 : 3;

                for (LevelChunkSection section : neighbor.getSections()) {
                    PalettedContainerRO<Holder<Biome>> biomes = section.getBiomes();
                    if (!biomes.maybeHas(b -> !holders.contains(b))) {
                        continue;
                    }
                    for (int qy = 0; qy < 4; qy++) {
                        for (int qx = qxMin; qx <= qxMax; qx++) {
                            for (int qz = qzMin; qz <= qzMax; qz++) {
                                holders.add(biomes.get(qx, qy, qz));
                            }
                        }
                    }
                }
            }
        }

        if (holders.isEmpty()) {
            return null;
        }
        Set<ResourceKey<Biome>> keys = new HashSet<>(holders.size() * 2);
        for (Holder<Biome> holder : holders) {
            if (holder == null) {
                return null;
            }
            Optional<ResourceKey<Biome>> optKey = holder.unwrapKey();
            if (optKey.isEmpty()) {
                return null;
            }
            keys.add(optKey.get());
        }
        return Set.copyOf(keys);
    }

    private static CachedResult specializeForBiomesInternal(
            SurfaceRules.RuleSource root,
            Set<ResourceKey<Biome>> allowedBiomes
    ) {
        RootCache cache = getOrCreateRootCache(root);
        Set<ResourceKey<Biome>> key = Set.copyOf(allowedBiomes);
        CachedResult cached = cache.byBiomeSet.get(key);
        if (cached != null) {
            return cached;
        }

        try {
            SurfaceRules.RuleSource spec = specializeRule(root, key, 0);
            if (spec == null) {
                spec = VanillaSurfaceReflection.EMPTY_RULE;
            }
            SurfaceRules.RuleSource existing = cache.canonicalTrees.putIfAbsent(spec, spec);
            SurfaceRules.RuleSource canonical = existing != null ? existing : spec;
            CachedResult created = new CachedResult(canonical, countNodes(canonical));
            if (LOGGED_FIRST_SPEC.compareAndSet(false, true)) {
                GpuPregenMod.LOGGER.info(
                        "SurfaceRuleNormalizer: first specialized sample biomes={}, nodes={}, top={}",
                        key.size(),
                        created.nodeCount,
                        describeTopLevel(canonical));
            }
            CachedResult raced = cache.byBiomeSet.putIfAbsent(key, created);
            return raced != null ? raced : created;
        } catch (Throwable t) {
            throw new IllegalStateException("Surface rule specialization failed", t);
        }
    }

    private static RootCache getOrCreateRootCache(SurfaceRules.RuleSource root) {
        RootCache cache;
        synchronized (ROOT_CACHES) {
            cache = ROOT_CACHES.get(root);
            if (cache == null) {
                int origNodes = countNodesSafe(root);
                cache = new RootCache(origNodes);
                ROOT_CACHES.put(root, cache);
            }
        }
        if (LOGGED_ROOTS.add(root)) {
            GpuPregenMod.LOGGER.info(
                    "SurfaceRuleNormalizer: specializing root={} (originalNodes={})",
                    root.getClass().getName(),
                    cache.originalNodeCount);
        }
        return cache;
    }

    @SuppressWarnings("unchecked")
    private static SurfaceRules.RuleSource specializeRule(
            SurfaceRules.RuleSource rule,
            Set<ResourceKey<Biome>> allowedBiomes,
            int depth
    ) throws Exception {
        if (rule == null) {
            return null;
        }
        if (depth >= MAX_DEPTH) {
            return rule;
        }

        Class<?> cls = rule.getClass();
        if (cls == VanillaSurfaceReflection.BLOCK_CLASS) {
            return rule;
        }

        if (cls == VanillaSurfaceReflection.SEQUENCE_CLASS) {
            List<SurfaceRules.RuleSource> seq =
                    (List<SurfaceRules.RuleSource>) VanillaSurfaceReflection.SEQUENCE_ACCESSOR.invoke(rule);
            if (seq == null || seq.isEmpty()) {
                return null;
            }
            List<SurfaceRules.RuleSource> out = new ArrayList<>(seq.size());
            for (SurfaceRules.RuleSource child : seq) {
                if (appendSpecialized(specializeRule(child, allowedBiomes, depth + 1), out)) {
                    break;
                }
            }
            return combineSequence(out);
        }

        if (cls == VanillaSurfaceReflection.TEST_CLASS) {
            SurfaceRules.ConditionSource ifTrue =
                    (SurfaceRules.ConditionSource) VanillaSurfaceReflection.TEST_IF_TRUE_ACCESSOR.invoke(rule);
            SurfaceRules.RuleSource thenRun =
                    (SurfaceRules.RuleSource) VanillaSurfaceReflection.TEST_THEN_RUN_ACCESSOR.invoke(rule);

            CondResult condResult = evalCondition(ifTrue, allowedBiomes, 0);
            if (condResult == CondResult.ALWAYS_FALSE) {
                return null;
            }
            if (condResult == CondResult.ALWAYS_TRUE) {
                return specializeRule(thenRun, allowedBiomes, depth + 1);
            }
            SurfaceRules.RuleSource normThen = specializeRule(thenRun, condResult.narrowBiomes, depth + 1);
            if (normThen == null) {
                return null;
            }
            if (condResult.cond == ifTrue && normThen == thenRun) {
                return rule;
            }
            return SurfaceRules.ifTrue(condResult.cond, normThen);
        }

        String clsName = cls.getName();
        if (clsName.startsWith("net.minecraft.world.level.levelgen.SurfaceRules$")) {
            return rule;
        }

        if (CLS_TERRABLENDER.equals(clsName)) {
            SurfaceRules.RuleSource base = (SurfaceRules.RuleSource) invokeNoArg(rule, "base");
            Map<String, SurfaceRules.RuleSource> sources =
                    (Map<String, SurfaceRules.RuleSource>) invokeNoArg(rule, "sources");

            List<SurfaceRules.RuleSource> out = new ArrayList<>();
            boolean hitUnconditionalBlock = false;
            if (sources != null && !sources.isEmpty() && !allowedBiomes.isEmpty()) {
                Map<String, List<ResourceKey<Biome>>> byNs = new TreeMap<>();
                for (ResourceKey<Biome> key : allowedBiomes) {
                    byNs.computeIfAbsent(key.location().getNamespace(), ignored -> new ArrayList<>()).add(key);
                }
                int distinctNamespaces = byNs.size();
                for (Map.Entry<String, List<ResourceKey<Biome>>> entry : byNs.entrySet()) {
                    SurfaceRules.RuleSource nsSource = sources.get(entry.getKey());
                    if (nsSource == null) {
                        continue;
                    }
                    List<ResourceKey<Biome>> nsKeys = entry.getValue();
                    nsKeys.sort(BIOME_KEY_ORDER);
                    SurfaceRules.RuleSource specNs = specializeRule(nsSource, Set.copyOf(nsKeys), depth + 1);
                    if (specNs == null) {
                        continue;
                    }
                    if (distinctNamespaces == 1) {
                        if (appendSpecialized(specNs, out)) {
                            hitUnconditionalBlock = true;
                            break;
                        }
                    } else {
                        out.add(SurfaceRules.ifTrue(SurfaceRules.isBiome(nsKeys.toArray(ResourceKey[]::new)), specNs));
                    }
                }
            }
            if (!hitUnconditionalBlock && base != null) {
                appendSpecialized(specializeRule(base, allowedBiomes, depth + 1), out);
            }
            return combineSequence(out);
        }

        if (CLS_LITHOSTITCHED.equals(clsName)) {
            List<SurfaceRules.RuleSource> seq = (List<SurfaceRules.RuleSource>) invokeNoArg(rule, "sequence");
            SurfaceRules.RuleSource original = (SurfaceRules.RuleSource) invokeNoArg(rule, "original");
            List<SurfaceRules.RuleSource> out = new ArrayList<>();
            if (seq != null && seq.size() == 1) {
                return specializeRule(seq.get(0), allowedBiomes, depth + 1);
            }
            boolean hitUnconditional = false;
            if (seq != null) {
                for (SurfaceRules.RuleSource child : seq) {
                    if (appendSpecialized(specializeRule(child, allowedBiomes, depth + 1), out)) {
                        hitUnconditional = true;
                        break;
                    }
                }
            }
            if (!hitUnconditional && original != null) {
                appendSpecialized(specializeRule(original, allowedBiomes, depth + 1), out);
            }
            return combineSequence(out);
        }

        if (CLS_BLUEPRINT.equals(clsName)) {
            // Blueprint's apply() evaluates only sequence entries (original is already included in sequence)
            List<SurfaceRules.RuleSource> seq = (List<SurfaceRules.RuleSource>) invokeNoArg(rule, "sequence");
            if (seq == null || seq.isEmpty()) {
                return null;
            }
            if (seq.size() == 1) {
                return specializeRule(seq.get(0), allowedBiomes, depth + 1);
            }
            List<SurfaceRules.RuleSource> out = new ArrayList<>(seq.size());
            for (SurfaceRules.RuleSource child : seq) {
                if (appendSpecialized(specializeRule(child, allowedBiomes, depth + 1), out)) {
                    break;
                }
            }
            return combineSequence(out);
        }

        if (CLS_CITADEL.equals(clsName)) {
            SurfaceRules.RuleSource citadelRules = (SurfaceRules.RuleSource) invokeNoArg(rule, "citadelRules");
            SurfaceRules.RuleSource vanillaRules = (SurfaceRules.RuleSource) invokeNoArg(rule, "vanillaRules");
            List<SurfaceRules.RuleSource> out = new ArrayList<>(2);
            boolean hitUnconditional = false;
            if (citadelRules != null) {
                hitUnconditional = appendSpecialized(specializeRule(citadelRules, allowedBiomes, depth + 1), out);
            }
            if (!hitUnconditional && vanillaRules != null) {
                appendSpecialized(specializeRule(vanillaRules, allowedBiomes, depth + 1), out);
            }
            return combineSequence(out);
        }

        return rule;
    }

    @SuppressWarnings("unchecked")
    private static CondResult evalCondition(
            SurfaceRules.ConditionSource cond,
            Set<ResourceKey<Biome>> allowedBiomes,
            int depth
    ) throws Exception {
        if (cond == null || depth >= MAX_DEPTH) {
            return CondResult.reduced(cond, allowedBiomes, false);
        }

        Class<?> cls = cond.getClass();
        if (cls == VanillaSurfaceReflection.BIOME_COND_CLASS) {
            List<ResourceKey<Biome>> condBiomes =
                    (List<ResourceKey<Biome>>) VanillaSurfaceReflection.BIOME_LIST_FIELD.get(cond);
            if (condBiomes == null || condBiomes.isEmpty()) {
                return CondResult.ALWAYS_FALSE;
            }
            List<ResourceKey<Biome>> matched = new ArrayList<>(Math.min(condBiomes.size(), allowedBiomes.size()));
            Set<ResourceKey<Biome>> seen = new HashSet<>(Math.min(condBiomes.size(), allowedBiomes.size()) * 2);
            for (ResourceKey<Biome> key : condBiomes) {
                if (allowedBiomes.contains(key) && seen.add(key)) {
                    matched.add(key);
                }
            }
            if (matched.isEmpty()) {
                return CondResult.ALWAYS_FALSE;
            }
            if (matched.size() == allowedBiomes.size()) {
                return CondResult.ALWAYS_TRUE;
            }
            matched.sort(BIOME_KEY_ORDER);
            SurfaceRules.ConditionSource reducedCond = matched.equals(condBiomes)
                    ? cond
                    : SurfaceRules.isBiome(matched.toArray(ResourceKey[]::new));
            return CondResult.reduced(reducedCond, seen, true);
        }

        if (cls == VanillaSurfaceReflection.NOT_CLASS) {
            SurfaceRules.ConditionSource target =
                    (SurfaceRules.ConditionSource) VanillaSurfaceReflection.NOT_TARGET_ACCESSOR.invoke(cond);
            if (target == null) {
                return CondResult.reduced(cond, allowedBiomes, false);
            }
            if (target.getClass() == VanillaSurfaceReflection.NOT_CLASS) {
                SurfaceRules.ConditionSource inner =
                        (SurfaceRules.ConditionSource) VanillaSurfaceReflection.NOT_TARGET_ACCESSOR.invoke(target);
                return evalCondition(inner, allowedBiomes, depth + 1);
            }
            CondResult sub = evalCondition(target, allowedBiomes, depth + 1);
            if (sub == CondResult.ALWAYS_FALSE) {
                return CondResult.ALWAYS_TRUE;
            }
            if (sub == CondResult.ALWAYS_TRUE) {
                return CondResult.ALWAYS_FALSE;
            }
            if (sub.isExactBiomeSet) {
                List<ResourceKey<Biome>> complement = new ArrayList<>(allowedBiomes.size());
                for (ResourceKey<Biome> key : allowedBiomes) {
                    if (!sub.narrowBiomes.contains(key)) {
                        complement.add(key);
                    }
                }
                if (complement.isEmpty()) {
                    return CondResult.ALWAYS_FALSE;
                }
                if (complement.size() == allowedBiomes.size()) {
                    return CondResult.ALWAYS_TRUE;
                }
                complement.sort(BIOME_KEY_ORDER);
                return CondResult.reduced(
                        SurfaceRules.isBiome(complement.toArray(ResourceKey[]::new)),
                        Set.copyOf(complement),
                        true);
            }
            SurfaceRules.ConditionSource simplified = sub.cond == target ? cond : SurfaceRules.not(sub.cond);
            return CondResult.reduced(simplified, allowedBiomes, false);
        }

        return CondResult.reduced(cond, allowedBiomes, false);
    }

    /**
     * Appends {@code spec} into {@code out}, flattening vanilla sequences and terminating early
     * if an unconditional {@code BlockRuleSource} is reached. Returns {@code true} if an
     * unconditional {@code BlockRuleSource} was appended.
     */
    @SuppressWarnings("unchecked")
    private static boolean appendSpecialized(
            SurfaceRules.RuleSource spec,
            List<SurfaceRules.RuleSource> out
    ) throws Exception {
        if (spec == null) {
            return false;
        }
        Class<?> cls = spec.getClass();
        if (cls == VanillaSurfaceReflection.SEQUENCE_CLASS) {
            List<SurfaceRules.RuleSource> seq =
                    (List<SurfaceRules.RuleSource>) VanillaSurfaceReflection.SEQUENCE_ACCESSOR.invoke(spec);
            if (seq != null) {
                for (SurfaceRules.RuleSource child : seq) {
                    if (child == null) {
                        continue;
                    }
                    out.add(child);
                    if (child.getClass() == VanillaSurfaceReflection.BLOCK_CLASS) {
                        return true;
                    }
                }
            }
            return false;
        }
        out.add(spec);
        return cls == VanillaSurfaceReflection.BLOCK_CLASS;
    }

    private static SurfaceRules.RuleSource combineSequence(List<SurfaceRules.RuleSource> out) {
        if (out == null || out.isEmpty()) {
            return null;
        }
        if (out.size() == 1) {
            return out.get(0);
        }
        return SurfaceRules.sequence(out.toArray(SurfaceRules.RuleSource[]::new));
    }

    private static int countNodesSafe(SurfaceRules.RuleSource root) {
        try {
            return countNodes(root);
        } catch (Exception ignored) {
            return 1;
        }
    }

    @SuppressWarnings("unchecked")
    private static int countNodes(SurfaceRules.RuleSource rule) throws Exception {
        if (rule == null) {
            return 0;
        }
        Class<?> cls = rule.getClass();
        if (cls == VanillaSurfaceReflection.SEQUENCE_CLASS) {
            List<SurfaceRules.RuleSource> seq =
                    (List<SurfaceRules.RuleSource>) VanillaSurfaceReflection.SEQUENCE_ACCESSOR.invoke(rule);
            int total = 1;
            if (seq != null) {
                for (SurfaceRules.RuleSource child : seq) {
                    total += countNodes(child);
                }
            }
            return total;
        }
        if (cls == VanillaSurfaceReflection.TEST_CLASS) {
            SurfaceRules.RuleSource thenRun =
                    (SurfaceRules.RuleSource) VanillaSurfaceReflection.TEST_THEN_RUN_ACCESSOR.invoke(rule);
            return 1 + countNodes(thenRun);
        }
        String clsName = cls.getName();
        if (CLS_TERRABLENDER.equals(clsName)) {
            int total = 1 + countNodes((SurfaceRules.RuleSource) invokeNoArg(rule, "base"));
            Map<String, SurfaceRules.RuleSource> sources =
                    (Map<String, SurfaceRules.RuleSource>) invokeNoArg(rule, "sources");
            if (sources != null) {
                for (SurfaceRules.RuleSource nsRule : sources.values()) {
                    total += countNodes(nsRule);
                }
            }
            return total;
        }
        if (CLS_LITHOSTITCHED.equals(clsName)) {
            int total = 1 + countNodes((SurfaceRules.RuleSource) invokeNoArg(rule, "original"));
            List<SurfaceRules.RuleSource> seq = (List<SurfaceRules.RuleSource>) invokeNoArg(rule, "sequence");
            if (seq != null) {
                for (SurfaceRules.RuleSource child : seq) {
                    total += countNodes(child);
                }
            }
            return total;
        }
        if (CLS_BLUEPRINT.equals(clsName)) {
            int total = 1;
            List<SurfaceRules.RuleSource> seq = (List<SurfaceRules.RuleSource>) invokeNoArg(rule, "sequence");
            if (seq != null) {
                for (SurfaceRules.RuleSource child : seq) {
                    total += countNodes(child);
                }
            }
            return total;
        }
        if (CLS_CITADEL.equals(clsName)) {
            return 1
                    + countNodes((SurfaceRules.RuleSource) invokeNoArg(rule, "citadelRules"))
                    + countNodes((SurfaceRules.RuleSource) invokeNoArg(rule, "vanillaRules"));
        }
        return 1;
    }

    private static String describeTopLevel(SurfaceRules.RuleSource rule) {
        try {
            if (rule.getClass() == VanillaSurfaceReflection.SEQUENCE_CLASS) {
                @SuppressWarnings("unchecked")
                List<SurfaceRules.RuleSource> seq =
                        (List<SurfaceRules.RuleSource>) VanillaSurfaceReflection.SEQUENCE_ACCESSOR.invoke(rule);
                if (seq == null) {
                    return "[]";
                }
                List<String> parts = new ArrayList<>(Math.min(seq.size(), 12));
                for (int i = 0; i < seq.size() && i < 12; i++) {
                    parts.add(describeRuleNode(seq.get(i)));
                }
                if (seq.size() > 12) {
                    parts.add("...+" + (seq.size() - 12));
                }
                return parts.toString();
            }
            return describeRuleNode(rule);
        } catch (Throwable ignored) {
            return rule.getClass().getSimpleName();
        }
    }

    private static String describeRuleNode(SurfaceRules.RuleSource rule) throws Exception {
        if (rule == null) {
            return "null";
        }
        Class<?> cls = rule.getClass();
        if (cls == VanillaSurfaceReflection.TEST_CLASS) {
            SurfaceRules.ConditionSource cond =
                    (SurfaceRules.ConditionSource) VanillaSurfaceReflection.TEST_IF_TRUE_ACCESSOR.invoke(rule);
            return "if(" + (cond != null ? cond.getClass().getSimpleName() : "null") + ")";
        }
        return cls.getSimpleName();
    }

    private static Object invokeNoArg(Object target, String methodName) throws Exception {
        Method m = target.getClass().getMethod(methodName);
        m.setAccessible(true);
        return m.invoke(target);
    }
}

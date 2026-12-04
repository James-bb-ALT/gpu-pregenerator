package dev.gpupregen.core;

import net.minecraft.SharedConstants;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.levelgen.SurfaceRules;
import net.minecraft.world.level.levelgen.VerticalAnchor;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Proxy;
import java.lang.reflect.RecordComponent;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SurfaceRuleNormalizerTest {

    private static ResourceKey<Biome> TERRALITH_UNDERGROUND_JUNGLE;
    private static ResourceKey<Biome> TERRALITH_YELLOWSTONE;
    private static ResourceKey<Biome> ALEXSCAVES_TOXIC;

    @BeforeAll
    static void bootstrapMc() {
        SharedConstants.tryDetectVersion();
        try {
            Bootstrap.bootStrap();
        } catch (Throwable ignored) {
        }
        TERRALITH_UNDERGROUND_JUNGLE = ResourceKey.create(
                Registries.BIOME, new ResourceLocation("terralith", "cave/underground_jungle"));
        TERRALITH_YELLOWSTONE = ResourceKey.create(
                Registries.BIOME, new ResourceLocation("terralith", "yellowstone"));
        ALEXSCAVES_TOXIC = ResourceKey.create(
                Registries.BIOME, new ResourceLocation("alexscaves", "toxic_caves"));
    }

    @SuppressWarnings("unchecked")
    private static List<SurfaceRules.RuleSource> extractSequence(SurfaceRules.RuleSource rule) throws Exception {
        RecordComponent[] comps = rule.getClass().getRecordComponents();
        assertNotNull(comps);
        var accessor = comps[0].getAccessor();
        accessor.setAccessible(true);
        return (List<SurfaceRules.RuleSource>) accessor.invoke(rule);
    }

    private static void collectAllNodes(SurfaceRules.RuleSource rule, List<Object> out) throws Exception {
        if (rule == null) {
            return;
        }
        out.add(rule);
        String name = rule.getClass().getName();
        if (name.endsWith("SurfaceRules$SequenceRuleSource")) {
            for (SurfaceRules.RuleSource child : extractSequence(rule)) {
                collectAllNodes(child, out);
            }
        } else if (name.endsWith("SurfaceRules$TestRuleSource")) {
            RecordComponent[] comps = rule.getClass().getRecordComponents();
            var cAcc = comps[0].getAccessor();
            cAcc.setAccessible(true);
            out.add(cAcc.invoke(rule));
            var tAcc = comps[1].getAccessor();
            tAcc.setAccessible(true);
            collectAllNodes((SurfaceRules.RuleSource) tAcc.invoke(rule), out);
        }
    }

    @Test
    void handlesNullAndFallbackSafely() {
        assertNull(SurfaceRuleNormalizer.specializeForChunk(null, null, null));

        SurfaceRules.RuleSource leaf = SurfaceRules.state(Blocks.STONE.defaultBlockState());
        SurfaceRules.RuleSource fallback = SurfaceRuleNormalizer.specializeForChunk(leaf, null, null);
        assertSame(leaf, fallback);
    }

    @Test
    void specializesTerralithStyleTreeAndPrunesDeepCaveBiomeRules() throws Exception {
        SurfaceRules.RuleSource bedrock = SurfaceRules.ifTrue(
                SurfaceRules.verticalGradient("bedrock_floor", VerticalAnchor.bottom(), VerticalAnchor.aboveBottom(5)),
                SurfaceRules.state(Blocks.BEDROCK.defaultBlockState()));

        SurfaceRules.RuleSource surface = SurfaceRules.ifTrue(
                SurfaceRules.abovePreliminarySurface(),
                SurfaceRules.sequence(
                        SurfaceRules.ifTrue(
                                SurfaceRules.isBiome(TERRALITH_YELLOWSTONE),
                                SurfaceRules.state(Blocks.TUFF.defaultBlockState())),
                        SurfaceRules.ifTrue(
                                SurfaceRules.isBiome(Biomes.DESERT),
                                SurfaceRules.state(Blocks.SAND.defaultBlockState())),
                        SurfaceRules.ifTrue(
                                SurfaceRules.isBiome(Biomes.PLAINS, Biomes.FOREST),
                                SurfaceRules.state(Blocks.GRASS_BLOCK.defaultBlockState()))));

        SurfaceRules.RuleSource caveJungle = SurfaceRules.ifTrue(
                SurfaceRules.not(SurfaceRules.abovePreliminarySurface()),
                SurfaceRules.ifTrue(
                        SurfaceRules.isBiome(TERRALITH_UNDERGROUND_JUNGLE),
                        SurfaceRules.state(Blocks.MUD.defaultBlockState())));

        SurfaceRules.RuleSource deepslate = SurfaceRules.ifTrue(
                SurfaceRules.verticalGradient("deepslate", VerticalAnchor.absolute(0), VerticalAnchor.absolute(8)),
                SurfaceRules.state(Blocks.DEEPSLATE.defaultBlockState()));

        SurfaceRules.RuleSource root = SurfaceRules.sequence(bedrock, surface, caveJungle, deepslate);

        // Plain chunk: must completely drop underground_jungle, yellowstone, desert, and remove redundant isBiome(PLAINS, FOREST)
        SurfaceRules.RuleSource plainsSpec = SurfaceRuleNormalizer.specializeForBiomes(root, Set.of(Biomes.PLAINS));
        List<SurfaceRules.RuleSource> top = extractSequence(plainsSpec);
        assertEquals(3, top.size());
        assertSame(bedrock, top.get(0));
        assertSame(deepslate, top.get(2));

        List<Object> allNodes = new ArrayList<>();
        collectAllNodes(plainsSpec, allNodes);
        assertFalse(allNodes.stream().anyMatch(o -> o.toString().contains("underground_jungle")));
        assertFalse(allNodes.stream().anyMatch(o -> o.toString().contains("yellowstone")));
        assertFalse(allNodes.stream().anyMatch(o -> o.toString().contains("BiomeCondition")));

        // Mixed cave+surface chunk: must keep underground_jungle rule and its biome guard
        SurfaceRules.RuleSource caveSpec = SurfaceRuleNormalizer.specializeForBiomes(
                root, Set.of(Biomes.PLAINS, TERRALITH_UNDERGROUND_JUNGLE));
        List<SurfaceRules.RuleSource> caveTop = extractSequence(caveSpec);
        assertEquals(4, caveTop.size());
        List<Object> caveNodes = new ArrayList<>();
        collectAllNodes(caveSpec, caveNodes);
        assertTrue(caveNodes.stream().anyMatch(o -> o.toString().contains("underground_jungle")));
    }

    @Test
    void simplifiesNotBiomeAndNarrowsThenBranchAndPrunesAfterUnconditionalBlock() throws Exception {
        SurfaceRules.RuleSource deadAfterBlock = SurfaceRules.state(Blocks.STONE.defaultBlockState());
        SurfaceRules.RuleSource unreachable = SurfaceRules.state(Blocks.DIRT.defaultBlockState());

        SurfaceRules.RuleSource notPlains = SurfaceRules.ifTrue(
                SurfaceRules.not(SurfaceRules.isBiome(Biomes.PLAINS)),
                SurfaceRules.sequence(
                        SurfaceRules.ifTrue(
                                SurfaceRules.isBiome(Biomes.PLAINS, Biomes.FOREST),
                                deadAfterBlock),
                        unreachable));

        // Only {PLAINS}: not(isBiome(PLAINS)) -> ALWAYS_FALSE -> empty rule
        SurfaceRules.RuleSource onlyPlains = SurfaceRuleNormalizer.specializeForBiomes(notPlains, Set.of(Biomes.PLAINS));
        assertSame(SurfaceRuleNormalizer.emptyRule(), onlyPlains);

        // Only {FOREST}: not(isBiome(PLAINS)) -> ALWAYS_TRUE, inner isBiome(PLAINS, FOREST) -> ALWAYS_TRUE, unreachable pruned
        SurfaceRules.RuleSource onlyForest = SurfaceRuleNormalizer.specializeForBiomes(notPlains, Set.of(Biomes.FOREST));
        assertSame(deadAfterBlock, onlyForest);

        // {PLAINS, FOREST}: not(isBiome(PLAINS)) narrows to {FOREST}, so inner isBiome(PLAINS, FOREST) becomes ALWAYS_TRUE
        SurfaceRules.RuleSource mixed = SurfaceRuleNormalizer.specializeForBiomes(
                notPlains, Set.of(Biomes.PLAINS, Biomes.FOREST));
        assertTrue(mixed.getClass().getName().endsWith("SurfaceRules$TestRuleSource"));
        RecordComponent[] comps = mixed.getClass().getRecordComponents();
        var condAcc = comps[0].getAccessor();
        condAcc.setAccessible(true);
        assertEquals(SurfaceRules.isBiome(Biomes.FOREST), condAcc.invoke(mixed));
        var thenAcc = comps[1].getAccessor();
        thenAcc.setAccessible(true);
        assertSame(deadAfterBlock, thenAcc.invoke(mixed));

        // Double negation Not(Not(isBiome(ALEXSCAVES_TOXIC))) on {PLAINS} -> ALWAYS_FALSE -> empty rule
        SurfaceRules.RuleSource dblNot = SurfaceRuleNormalizer.specializeForBiomes(
                SurfaceRules.ifTrue(
                        SurfaceRules.not(SurfaceRules.not(SurfaceRules.isBiome(ALEXSCAVES_TOXIC))),
                        deadAfterBlock),
                Set.of(Biomes.PLAINS));
        assertSame(SurfaceRuleNormalizer.emptyRule(), dblNot);
    }

    @Test
    void canonicalizesEquivalentSpecializedTreesAcrossDifferentBiomes() {
        SurfaceRules.RuleSource bedrock = SurfaceRules.state(Blocks.BEDROCK.defaultBlockState());
        SurfaceRules.RuleSource desertOnly = SurfaceRules.ifTrue(
                SurfaceRules.isBiome(Biomes.DESERT),
                SurfaceRules.state(Blocks.SAND.defaultBlockState()));
        SurfaceRules.RuleSource root = SurfaceRules.sequence(desertOnly, bedrock);

        SurfaceRules.RuleSource plainsSpec = SurfaceRuleNormalizer.specializeForBiomes(root, Set.of(Biomes.PLAINS));
        SurfaceRules.RuleSource forestSpec = SurfaceRuleNormalizer.specializeForBiomes(root, Set.of(Biomes.FOREST));
        assertSame(bedrock, plainsSpec);
        assertSame(plainsSpec, forestSpec);

        // Also when composite sequences become identical after pruning
        SurfaceRules.RuleSource shared = SurfaceRules.ifTrue(SurfaceRules.steep(), bedrock);
        SurfaceRules.RuleSource root2 = SurfaceRules.sequence(desertOnly, shared, SurfaceRules.state(Blocks.STONE.defaultBlockState()));
        SurfaceRules.RuleSource specA = SurfaceRuleNormalizer.specializeForBiomes(root2, Set.of(Biomes.PLAINS));
        SurfaceRules.RuleSource specB = SurfaceRuleNormalizer.specializeForBiomes(root2, Set.of(Biomes.FOREST));
        assertNotSame(root2, specA);
        assertSame(specA, specB);
    }

    @Test
    void flattensNestedSequencesAndPreservesCustomRuleLeafSafely() throws Exception {
        SurfaceRules.RuleSource a = SurfaceRules.state(Blocks.STONE.defaultBlockState());
        SurfaceRules.RuleSource b = SurfaceRules.state(Blocks.DEEPSLATE.defaultBlockState());
        SurfaceRules.RuleSource custom = (SurfaceRules.RuleSource) Proxy.newProxyInstance(
                SurfaceRules.RuleSource.class.getClassLoader(),
                new Class<?>[]{SurfaceRules.RuleSource.class},
                (proxy, method, args) -> switch (method.getName()) {
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> args != null && args.length == 1 && args[0] == proxy;
                    case "toString" -> "CustomRuleProxy";
                    default -> null;
                }
        );
        SurfaceRules.RuleSource wrapped = SurfaceRules.ifTrue(
                SurfaceRules.abovePreliminarySurface(),
                SurfaceRules.sequence(SurfaceRules.sequence(a, b)));
        SurfaceRules.RuleSource root = SurfaceRules.sequence(wrapped, custom);

        SurfaceRules.RuleSource specialized = SurfaceRuleNormalizer.specializeForBiomes(root, Set.of(Biomes.PLAINS));
        List<SurfaceRules.RuleSource> top = extractSequence(specialized);
        assertEquals(2, top.size());
        assertTrue(top.get(0).getClass().getName().endsWith("SurfaceRules$TestRuleSource"));
        assertSame(custom, top.get(1));
    }
}

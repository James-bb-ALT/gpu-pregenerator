package dev.gpupregen.core;

import com.mojang.datafixers.util.Pair;
import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.biome.Climate;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FlatRTreeIndexTest {

    @BeforeAll
    static void bootstrapMc() {
        SharedConstants.tryDetectVersion();
        try {
            Bootstrap.bootStrap();
        } catch (Throwable ignored) {
        }
    }

    private static Climate.ParameterList<String> buildSampleParameterList() {
        Random rng = new Random(42L);
        List<Pair<Climate.ParameterPoint, String>> entries = new ArrayList<>();
        // 40 surface biomes at depth=0
        for (int i = 0; i < 40; i++) {
            float t = -1.0F + 2.0F * rng.nextFloat();
            float h = -1.0F + 2.0F * rng.nextFloat();
            float c = -1.0F + 2.0F * rng.nextFloat();
            float e = -1.0F + 2.0F * rng.nextFloat();
            float w = -1.0F + 2.0F * rng.nextFloat();
            Climate.ParameterPoint pt = Climate.parameters(
                    Climate.Parameter.span(t - 0.15F, t + 0.15F),
                    Climate.Parameter.span(h - 0.15F, h + 0.15F),
                    Climate.Parameter.span(c - 0.2F, c + 0.2F),
                    Climate.Parameter.span(e - 0.2F, e + 0.2F),
                    Climate.Parameter.point(0.0F),
                    Climate.Parameter.span(w - 0.2F, w + 0.2F),
                    0.0F);
            entries.add(Pair.of(pt, "surface_" + i));
        }
        // 6 cave biomes at various depths
        entries.add(Pair.of(Climate.parameters(
                Climate.Parameter.span(-1.0F, 1.0F),
                Climate.Parameter.span(0.7F, 1.0F),
                Climate.Parameter.span(-1.0F, 1.0F),
                Climate.Parameter.span(-1.0F, 1.0F),
                Climate.Parameter.span(0.2F, 0.9F),
                Climate.Parameter.span(-1.0F, 1.0F),
                0.0F), "lush_caves"));
        entries.add(Pair.of(Climate.parameters(
                Climate.Parameter.span(-1.0F, 1.0F),
                Climate.Parameter.span(-1.0F, 1.0F),
                Climate.Parameter.span(0.2F, 1.0F),
                Climate.Parameter.span(-1.0F, 1.0F),
                Climate.Parameter.span(0.2F, 0.9F),
                Climate.Parameter.span(-1.0F, 1.0F),
                0.0F), "dripstone_caves"));
        entries.add(Pair.of(Climate.parameters(
                Climate.Parameter.span(-1.0F, 1.0F),
                Climate.Parameter.span(-1.0F, 1.0F),
                Climate.Parameter.span(-1.0F, 1.0F),
                Climate.Parameter.span(-1.0F, -0.375F),
                Climate.Parameter.span(1.1F, 2.0F),
                Climate.Parameter.span(-1.0F, 1.0F),
                0.0F), "deep_dark"));
        return new Climate.ParameterList<>(entries);
    }

    @Test
    void flatSearchAndColumnShortlistMatchVanillaRTreeBitForBit() throws Exception {
        Climate.ParameterList<String> params = buildSampleParameterList();
        Object rtree = null;
        for (var f : Climate.ParameterList.class.getDeclaredFields()) {
            if (f.getType().getName().endsWith("Climate$RTree")) {
                f.setAccessible(true);
                rtree = f.get(params);
                break;
            }
        }
        FlatRTreeIndex<String> flat = FlatRTreeIndex.build(rtree);
        assertEquals(43, flat.getLeafCount());

        Random rng = new Random(1337L);
        int[] shortlistIdx = new int[64];
        long[] shortlistD5 = new long[64];

        for (int col = 0; col < 50; col++) {
            float t = -1.0F + 2.0F * rng.nextFloat();
            float h = -1.0F + 2.0F * rng.nextFloat();
            float c = -1.0F + 2.0F * rng.nextFloat();
            float e = -1.0F + 2.0F * rng.nextFloat();
            float w = -1.0F + 2.0F * rng.nextFloat();

            long qt = Climate.quantizeCoord(t);
            long qh = Climate.quantizeCoord(h);
            long qc = Climate.quantizeCoord(c);
            long qe = Climate.quantizeCoord(e);
            long qw = Climate.quantizeCoord(w);

            long[] colDepths = new long[48];
            for (int yi = 0; yi < 48; yi++) {
                float d = -1.5F + (3.5F * yi / 47.0F);
                colDepths[yi] = Climate.quantizeCoord(d);
            }
            int count = flat.collectColumnShortlist(qt, qh, qc, qe, qw, colDepths, 48, shortlistIdx, shortlistD5);
            assertTrue(count > 0 && count <= 43);

            for (int yi = 0; yi < 48; yi++) {
                long qd = colDepths[yi];
                Climate.TargetPoint tp = new Climate.TargetPoint(qt, qh, qc, qe, qd, qw);

                String expected = params.findValue(tp);
                String actualFull = flat.search(tp);
                String actualShort = flat.evalShortlist(shortlistIdx, shortlistD5, count, qd);
                assertEquals(expected, actualFull, "Full flat search mismatch at col=" + col + " yi=" + yi);
                assertEquals(actualFull, actualShort, "Shortlist mismatch at col=" + col + " yi=" + yi);
            }
        }
    }
}

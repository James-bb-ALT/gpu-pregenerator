package dev.gpupregen.noise;

import com.mojang.serialization.Codec;
import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
import net.minecraft.util.KeyDispatchDataCodec;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class VeinProgramExtractorTest {

    @BeforeAll
    static void bootstrapMc() {
        SharedConstants.tryDetectVersion();
        try {
            Bootstrap.bootStrap();
        } catch (Throwable ignored) {
            // Forge's NetworkHooks.init() tail requires ModLauncher; registries are already bootstrapped.
        }
    }

    private static final class TestBeardifier implements DensityFunctions.BeardifierOrMarker {
        private static final Codec<DensityFunction> CODEC = Codec.unit(() -> new TestBeardifier());
        private static final KeyDispatchDataCodec<DensityFunction> KEY_CODEC = KeyDispatchDataCodec.of(CODEC);

        @Override
        public double compute(FunctionContext ctx) {
            return 0.0;
        }

        @Override
        public void fillArray(double[] array, ContextProvider provider) {
        }

        @Override
        public double minValue() {
            return 0.0;
        }

        @Override
        public double maxValue() {
            return 0.0;
        }

        @Override
        public KeyDispatchDataCodec<? extends DensityFunction> codec() {
            return KEY_CODEC;
        }
    }

    private static final class UnsupportedDensityFunction implements DensityFunction {
        @Override
        public double compute(FunctionContext ctx) {
            return 0.42;
        }

        @Override
        public void fillArray(double[] array, ContextProvider provider) {
        }

        @Override
        public DensityFunction mapAll(Visitor visitor) {
            return visitor.apply(this);
        }

        @Override
        public double minValue() {
            return -1.0;
        }

        @Override
        public double maxValue() {
            return 1.0;
        }

        @Override
        public KeyDispatchDataCodec<? extends DensityFunction> codec() {
            return KeyDispatchDataCodec.of(Codec.unit(this));
        }
    }

    @Test
    void extractsDistinctNonAliasingMarkersForVeinToggleAndRidged() {
        DensityFunction marker0 = DensityFunctions.interpolated(new TestBeardifier());
        DensityFunction marker1 = DensityFunctions.interpolated(new TestBeardifier());
        DensityFunction marker2 = DensityFunctions.interpolated(new TestBeardifier());

        DensityFunction veinToggle = marker0;
        DensityFunction veinRidged = DensityFunctions.max(marker1.abs(), marker2.abs());

        VeinProgramExtractor.VeinPlan plan = VeinProgramExtractor.extract(veinToggle, veinRidged);
        assertTrue(plan.isActive());
        assertEquals(3, plan.programs().length);
        assertEquals(3, plan.originalInners().length);
        for (DensityProgram p : plan.programs()) {
            assertTrue(p.isPureGpuCompatible());
        }

        DensityFunction zeroPlaceholder = DensityFunctions.interpolated(DensityFunctions.constant(0.0D));
        List<DensityFunction> collectedPlaceholders = new ArrayList<>();
        plan.veinToggleTemplate().mapAll(df -> {
            if (df instanceof DensityFunctions.MarkerOrMarked) {
                collectedPlaceholders.add(df);
            }
            return df;
        });
        plan.veinRidgedTemplate().mapAll(df -> {
            if (df instanceof DensityFunctions.MarkerOrMarked) {
                collectedPlaceholders.add(df);
            }
            return df;
        });

        assertEquals(3, collectedPlaceholders.size());
        for (DensityFunction p : collectedPlaceholders) {
            assertNotEquals(zeroPlaceholder, p);
        }
        assertNotEquals(collectedPlaceholders.get(0), collectedPlaceholders.get(1));
        assertNotEquals(collectedPlaceholders.get(1), collectedPlaceholders.get(2));
        assertNotEquals(collectedPlaceholders.get(0), collectedPlaceholders.get(2));
    }

    @Test
    void returnsEmptyPlanWhenUnsupportedDensityNodeAppearsOrInputsNull() {
        VeinProgramExtractor.VeinPlan nullPlan = VeinProgramExtractor.extract(null, null);
        assertFalse(nullPlan.isActive());

        DensityFunction unsupported = DensityFunctions.interpolated(new UnsupportedDensityFunction());
        DensityFunction valid = DensityFunctions.interpolated(new TestBeardifier());
        VeinProgramExtractor.VeinPlan fallback = VeinProgramExtractor.extract(valid, unsupported);
        assertFalse(fallback.isActive());
        assertEquals(0, fallback.programs().length);
    }
}

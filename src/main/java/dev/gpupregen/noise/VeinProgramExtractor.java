package dev.gpupregen.noise;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.mixin.density.Ap2Accessor;
import dev.gpupregen.mixin.density.ConstantAccessor;
import dev.gpupregen.mixin.density.MappedAccessor;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;

/**
 * Extracts and compiles all {@code Marker.Type.Interpolated} subtrees inside
 * {@code NoiseRouter.veinToggle()} and {@code NoiseRouter.veinRidged()} into GPU-compatible
 * {@link DensityProgram}s, replacing each extracted interpolator marker with a uniquely keyed
 * {@code interpolated(constant(slot + 1))} placeholder so {@code NoiseChunk.wrapped} never aliases
 * across vein slots or {@code finalDensity}.
 */
public final class VeinProgramExtractor {

    public static final int MAX_VEIN_SLOTS = 8;
    private static volatile Enum<?> interpolatedType;
    private static volatile com.mojang.serialization.Codec<?> addCodec;
    private static volatile com.mojang.serialization.Codec<?> maxCodec;
    private static volatile com.mojang.serialization.Codec<?> absCodec;

    private static Enum<?> getInterpolatedType() {
        Enum<?> cached = interpolatedType;
        if (cached == null) {
            cached = ((DensityFunctions.MarkerOrMarked) DensityFunctions.interpolated(DensityFunctions.zero())).type();
            interpolatedType = cached;
        }
        return cached;
    }

    private static void ensureCodecs() {
        if (addCodec == null) {
            DensityFunction z = DensityFunctions.zero();
            addCodec = DensityFunctions.add(z, z).codec().codec();
            maxCodec = DensityFunctions.max(z, z).codec().codec();
            absCodec = z.abs().codec().codec();
        }
    }

    public record VeinPlan(
            DensityProgram[] programs,
            DensityFunction[] originalInners,
            int veinToggleSlot,
            DensityFunction veinToggleTemplate,
            DensityFunction veinRidgedTemplate,
            double veinRidgedAbsThreshold
    ) {
        public static final VeinPlan EMPTY =
                new VeinPlan(new DensityProgram[0], new DensityFunction[0], -1, null, null, -1.0D);

        public boolean isActive() {
            return programs.length > 0 && veinToggleTemplate != null && veinRidgedTemplate != null;
        }
    }

    private VeinProgramExtractor() {
    }

    public static VeinPlan extract(DensityFunction veinToggle, DensityFunction veinRidged) {
        if (veinToggle == null || veinRidged == null) {
            return VeinPlan.EMPTY;
        }

        List<DensityProgram> compiledPrograms = new ArrayList<>();
        List<DensityFunction> originalInners = new ArrayList<>();
        IdentityHashMap<DensityFunction, DensityFunction> visitedMarkers = new IdentityHashMap<>();
        boolean[] failed = new boolean[]{false};

        DensityFunction.Visitor extractorVisitor = df -> {
            if (failed[0]) {
                return df;
            }
            if (df instanceof DensityFunctions.MarkerOrMarked marker
                    && marker.type() == getInterpolatedType()) {
                DensityFunction inner = marker.wrapped();
                if (inner instanceof ConstantAccessor ca) {
                    double v = ca.gpuPregen$value();
                    if (v >= 1.0D && v <= (double) MAX_VEIN_SLOTS && Math.abs(v - Math.rint(v)) < 1e-9) {
                        return df;
                    }
                }
                DensityFunction existing = visitedMarkers.get(marker);
                if (existing != null) {
                    return existing;
                }
                if (inner != null) {
                    existing = visitedMarkers.get(inner);
                    if (existing != null) {
                        visitedMarkers.put(marker, existing);
                        return existing;
                    }
                }
                DensityProgram prog = DensityCompiler.compile(inner);
                if (!prog.isPureGpuCompatible() || compiledPrograms.size() >= MAX_VEIN_SLOTS) {
                    failed[0] = true;
                    return df;
                }
                int slot = compiledPrograms.size();
                compiledPrograms.add(prog.withUniqueCacheSalt(slot + 1));
                originalInners.add(inner);
                // Distinct constant keys (1.0, 2.0, ...) avoid DensityFunctions.Marker record collision with 0.0
                DensityFunction placeholder = DensityFunctions.interpolated(DensityFunctions.constant((double) (slot + 1)));
                visitedMarkers.put(marker, placeholder);
                if (inner != null) {
                    visitedMarkers.put(inner, placeholder);
                }
                return placeholder;
            }
            return df;
        };

        try {
            DensityFunction toggleTemplate = veinToggle.mapAll(extractorVisitor);
            if (failed[0]) {
                return VeinPlan.EMPTY;
            }
            int veinToggleSlot = -1;
            if (compiledPrograms.size() == 1) {
                DensityFunction unwrappedToggle = unwrapHolder(toggleTemplate);
                if (unwrappedToggle instanceof DensityFunctions.MarkerOrMarked marker
                        && marker.type() == getInterpolatedType()
                        && marker.wrapped() instanceof ConstantAccessor ca
                        && Math.abs(ca.gpuPregen$value() - 1.0D) < 1e-9) {
                    veinToggleSlot = 0;
                }
            }
            DensityFunction ridgedTemplate = veinRidged.mapAll(extractorVisitor);
            if (failed[0] || compiledPrograms.isEmpty()) {
                return VeinPlan.EMPTY;
            }
            double absThreshold = extractVeinRidgedAbsThreshold(veinRidged);
            return new VeinPlan(
                    compiledPrograms.toArray(DensityProgram[]::new),
                    originalInners.toArray(DensityFunction[]::new),
                    veinToggleSlot,
                    toggleTemplate,
                    ridgedTemplate,
                    absThreshold
            );
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.warn("Failed to extract GPU vein programs cleanly; using CPU veins", t);
            return VeinPlan.EMPTY;
        }
    }

    private static double extractVeinRidgedAbsThreshold(DensityFunction veinRidged) {
        try {
            ensureCodecs();
            DensityFunction root = unwrapHolder(veinRidged);
            if (root == null || root.codec().codec() != addCodec || !(root instanceof Ap2Accessor acc)) {
                return -1.0D;
            }
            DensityFunction a = unwrapHolder(acc.gpuPregen$arg1());
            DensityFunction b = unwrapHolder(acc.gpuPregen$arg2());
            Double constOffset = null;
            DensityFunction maxNode = null;
            if (a instanceof ConstantAccessor ca) {
                constOffset = ca.gpuPregen$value();
                maxNode = b;
            } else if (b instanceof ConstantAccessor cb) {
                constOffset = cb.gpuPregen$value();
                maxNode = a;
            }
            if (constOffset == null || constOffset >= 0.0D
                    || maxNode == null || maxNode.codec().codec() != maxCodec
                    || !(maxNode instanceof Ap2Accessor maxAcc)) {
                return -1.0D;
            }
            if (!isAbsInterpolated(maxAcc.gpuPregen$arg1()) || !isAbsInterpolated(maxAcc.gpuPregen$arg2())) {
                return -1.0D;
            }
            return -constOffset + 1.0e-3D;
        } catch (Throwable ignored) {
            return -1.0D;
        }
    }

    private static boolean isAbsInterpolated(DensityFunction df) {
        DensityFunction unwrapped = unwrapHolder(df);
        if (unwrapped == null || unwrapped.codec().codec() != absCodec || !(unwrapped instanceof MappedAccessor mAcc)) {
            return false;
        }
        DensityFunction inner = unwrapHolder(mAcc.gpuPregen$input());
        return inner instanceof DensityFunctions.MarkerOrMarked marker
                && marker.type() == getInterpolatedType();
    }

    private static DensityFunction unwrapHolder(DensityFunction df) {
        DensityFunction cur = df;
        int guard = 0;
        while (cur instanceof DensityFunctions.HolderHolder hh && guard++ < 8) {
            cur = hh.function().value();
        }
        return cur;
    }
}

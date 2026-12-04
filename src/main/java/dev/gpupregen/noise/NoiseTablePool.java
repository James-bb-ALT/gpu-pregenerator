package dev.gpupregen.noise;

import dev.gpupregen.mixin.density.ImprovedNoiseAccessor;
import dev.gpupregen.mixin.density.NormalNoiseAccessor;
import dev.gpupregen.mixin.density.PerlinNoiseAccessor;
import it.unimi.dsi.fastutil.doubles.DoubleList;
import net.minecraft.world.level.levelgen.synth.ImprovedNoise;
import net.minecraft.world.level.levelgen.synth.NormalNoise;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.List;

/**
 * Extracts immutable POD permutation tables and octave parameters from Minecraft 1.20.1
 * {@link NormalNoise} / {@link PerlinNoise} / {@link ImprovedNoise} instances for GPU upload.
 * Uses Mixin {@code @Accessor} interfaces at runtime and exact Mojmap+SRG reflection names
 * under non-transformed unit tests.
 */
public final class NoiseTablePool {

    private static final double NORMAL_NOISE_SECOND_INPUT_FACTOR = 1.0181268882175227D;

    // Packed per NormalNoise call: [octaveStart, octaveCount, scalarIdx, blendedFlag]
    private final List<Integer> noiseEntries = new ArrayList<>();
    private final List<Double> noiseScalars = new ArrayList<>();

    // Packed per ImprovedNoise octave: 256-byte permutation + 5 doubles (xo, yo, zo, inputFactor, ampFactor)
    private final List<byte[]> permTables = new ArrayList<>();
    private final List<Double> octaveParams = new ArrayList<>();

    public int addNormalNoise(NormalNoise noise, double xzScale, double yScale) {
        if (noise == null) {
            return -1;
        }
        try {
            double valueFactor;
            PerlinNoise first;
            PerlinNoise second;
            if ((Object) noise instanceof NormalNoiseAccessor acc) {
                valueFactor = acc.gpuPregen$valueFactor();
                first = acc.gpuPregen$first();
                second = acc.gpuPregen$second();
            } else {
                valueFactor = readRequiredDoubleField(noise, "valueFactor", "f_75373_");
                first = readRequiredField(noise, "first", "f_75374_", PerlinNoise.class);
                second = readRequiredField(noise, "second", "f_75375_", PerlinNoise.class);
            }
            if (first == null || second == null) {
                return -1;
            }

            int octaveStart = permTables.size();
            extractPerlinOctaves(first, 1.0D);
            extractPerlinOctaves(second, NORMAL_NOISE_SECOND_INPUT_FACTOR);
            return registerEntry(octaveStart, valueFactor, xzScale, yScale);
        } catch (Throwable t) {
            return -1;
        }
    }

    public int addPerlinNoise(PerlinNoise perlin, double valueFactor, double xzScale, double yScale) {
        if (perlin == null) {
            return -1;
        }
        try {
            int octaveStart = permTables.size();
            extractPerlinOctaves(perlin, 1.0D);
            return registerEntry(octaveStart, valueFactor, xzScale, yScale);
        } catch (Throwable t) {
            return -1;
        }
    }

    public int addSimplexPermTable(Object endIslandNode) {
        if (endIslandNode == null) {
            return -1;
        }
        try {
            Object simplex = readRequiredField(endIslandNode, "islandNoise", "f_208627_", Object.class);
            if (simplex == null) {
                return -1;
            }
            int[] pInt = readRequiredField(simplex, "p", "f_75460_", int[].class);
            if (pInt == null || pInt.length < 256) {
                return -1;
            }
            byte[] perm = new byte[256];
            for (int i = 0; i < 256; i++) {
                perm[i] = (byte) pInt[i];
            }
            int octaveStart = permTables.size();
            permTables.add(perm);
            octaveParams.add(0.0);
            octaveParams.add(0.0);
            octaveParams.add(0.0);
            octaveParams.add(1.0);
            octaveParams.add(1.0);
            return octaveStart;
        } catch (Throwable t) {
            return -1;
        }
    }

    /**
     * Registers a BlendedNoise (mainNoise 8 octaves, minLimitNoise 16 octaves, maxLimitNoise 16 octaves)
     * plus its 5 scalar multipliers [xzMult, yMult, xzFactor, yFactor, smearScaleMult].
     */
    public int addBlendedNoise(
            PerlinNoise mainNoise,
            PerlinNoise minLimitNoise,
            PerlinNoise maxLimitNoise,
            double xzMult,
            double yMult,
            double xzFactor,
            double yFactor,
            double smearScaleMult
    ) {
        if (mainNoise == null || minLimitNoise == null || maxLimitNoise == null) {
            return -1;
        }
        try {
            int octaveStart = permTables.size();
            extractPerlinOctavesRaw(mainNoise, 8);
            extractPerlinOctavesRaw(minLimitNoise, 16);
            extractPerlinOctavesRaw(maxLimitNoise, 16);

            int scalarIdx = noiseScalars.size();
            noiseScalars.add(xzMult);
            noiseScalars.add(yMult);
            noiseScalars.add(xzFactor);
            noiseScalars.add(yFactor);
            noiseScalars.add(smearScaleMult);

            int slotIdx = noiseEntries.size() / 4;
            noiseEntries.add(octaveStart);
            noiseEntries.add(40); // 8 + 16 + 16
            noiseEntries.add(scalarIdx);
            noiseEntries.add(1); // blended flag
            return slotIdx;
        } catch (Throwable t) {
            return -1;
        }
    }

    private void extractPerlinOctavesRaw(PerlinNoise perlin, int count) throws Exception {
        ImprovedNoise[] levels = readNoiseLevels(perlin);
        if (levels == null) {
            throw new IllegalStateException("Missing noiseLevels on PerlinNoise");
        }
        for (int i = 0; i < count; i++) {
            ImprovedNoise imp = i < levels.length ? levels[i] : null;
            if (imp != null) {
                byte[] p = readPermTable(imp);
                permTables.add(p != null && p.length == 256 ? p.clone() : new byte[256]);
                octaveParams.add(imp.xo);
                octaveParams.add(imp.yo);
                octaveParams.add(imp.zo);
                octaveParams.add(1.0);
                octaveParams.add(1.0);
            } else {
                permTables.add(new byte[256]);
                octaveParams.add(0.0);
                octaveParams.add(0.0);
                octaveParams.add(0.0);
                octaveParams.add(0.0);
                octaveParams.add(0.0);
            }
        }
    }

    private int registerEntry(int octaveStart, double valueFactor, double xzScale, double yScale) {
        int octaveCount = permTables.size() - octaveStart;
        int scalarIdx = noiseScalars.size();
        noiseScalars.add(valueFactor);
        noiseScalars.add(xzScale);
        noiseScalars.add(yScale);

        int slotIdx = noiseEntries.size() / 4;
        noiseEntries.add(octaveStart);
        noiseEntries.add(octaveCount);
        noiseEntries.add(scalarIdx);
        noiseEntries.add(0);
        return slotIdx;
    }

    private void extractPerlinOctaves(PerlinNoise perlin, double inputFactorMultiplier) throws Exception {
        if (perlin == null) {
            return;
        }
        ImprovedNoise[] levels;
        DoubleList amplitudes;
        double lowestFreqInput;
        double lowestFreqValue;
        if ((Object) perlin instanceof PerlinNoiseAccessor acc) {
            levels = acc.gpuPregen$noiseLevels();
            amplitudes = acc.gpuPregen$amplitudes();
            lowestFreqInput = acc.gpuPregen$lowestFreqInputFactor();
            lowestFreqValue = acc.gpuPregen$lowestFreqValueFactor();
        } else {
            levels = readRequiredField(perlin, "noiseLevels", "f_75390_", ImprovedNoise[].class);
            amplitudes = readRequiredField(perlin, "amplitudes", "f_75391_", DoubleList.class);
            lowestFreqInput = readRequiredDoubleField(perlin, "lowestFreqInputFactor", "f_75393_");
            lowestFreqValue = readRequiredDoubleField(perlin, "lowestFreqValueFactor", "f_75392_");
        }

        if (levels == null || amplitudes == null) {
            throw new IllegalStateException("Missing noiseLevels or amplitudes on PerlinNoise");
        }
        double freq = lowestFreqInput * inputFactorMultiplier;
        double valFactor = lowestFreqValue;
        for (int i = 0; i < levels.length; i++) {
            ImprovedNoise imp = levels[i];
            if (imp != null) {
                double amp = amplitudes.getDouble(i);
                if (amp != 0.0) {
                    byte[] p = readPermTable(imp);
                    if (p == null || p.length != 256) {
                        throw new IllegalStateException("Invalid ImprovedNoise perm table");
                    }
                    permTables.add(p.clone());
                    octaveParams.add(imp.xo);
                    octaveParams.add(imp.yo);
                    octaveParams.add(imp.zo);
                    octaveParams.add(freq);
                    octaveParams.add(amp * valFactor);
                }
            }
            freq *= 2.0;
            valFactor *= 0.5;
        }
    }

    private static ImprovedNoise[] readNoiseLevels(PerlinNoise perlin) throws Exception {
        if ((Object) perlin instanceof PerlinNoiseAccessor acc) {
            return acc.gpuPregen$noiseLevels();
        }
        return readRequiredField(perlin, "noiseLevels", "f_75390_", ImprovedNoise[].class);
    }

    private static byte[] readPermTable(ImprovedNoise imp) throws Exception {
        if ((Object) imp instanceof ImprovedNoiseAccessor acc) {
            return acc.gpuPregen$p();
        }
        return readRequiredField(imp, "p", "f_75324_", byte[].class);
    }

    public int getNoiseCount() {
        return noiseEntries.size() / 4;
    }

    public int getOctaveCount() {
        return permTables.size();
    }

    public int[] toNoiseEntriesArray() {
        return noiseEntries.stream().mapToInt(Integer::intValue).toArray();
    }

    public double[] toNoiseScalarsArray() {
        return noiseScalars.stream().mapToDouble(Double::doubleValue).toArray();
    }

    public byte[] toFlatPermTables() {
        byte[] flat = new byte[permTables.size() * 256];
        for (int i = 0; i < permTables.size(); i++) {
            System.arraycopy(permTables.get(i), 0, flat, i * 256, 256);
        }
        return flat;
    }

    public double[] toOctaveParamsArray() {
        return octaveParams.stream().mapToDouble(Double::doubleValue).toArray();
    }

    @SuppressWarnings("unchecked")
    private static <T> T readRequiredField(Object obj, String mojName, String srgName, Class<T> type) throws Exception {
        for (String name : new String[]{mojName, srgName}) {
            Class<?> cls = obj.getClass();
            while (cls != null) {
                try {
                    Field f = cls.getDeclaredField(name);
                    f.setAccessible(true);
                    return type.cast(f.get(obj));
                } catch (NoSuchFieldException ignored) {
                    cls = cls.getSuperclass();
                }
            }
        }
        throw new NoSuchFieldException("Missing field " + mojName + " / " + srgName + " on " + obj.getClass().getName());
    }

    private static double readRequiredDoubleField(Object obj, String mojName, String srgName) throws Exception {
        for (String name : new String[]{mojName, srgName}) {
            Class<?> cls = obj.getClass();
            while (cls != null) {
                try {
                    Field f = cls.getDeclaredField(name);
                    f.setAccessible(true);
                    return f.getDouble(obj);
                } catch (NoSuchFieldException ignored) {
                    cls = cls.getSuperclass();
                }
            }
        }
        throw new NoSuchFieldException("Missing double field " + mojName + " / " + srgName + " on " + obj.getClass().getName());
    }
}

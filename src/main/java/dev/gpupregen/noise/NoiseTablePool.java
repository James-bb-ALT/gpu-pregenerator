package dev.gpupregen.noise;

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
 */
public final class NoiseTablePool {

    // Packed per NormalNoise call: [octaveStart, octaveCount, valueFactorIdx, xzScaleIdx, yScaleIdx]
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
            double valueFactor = readDoubleField(noise, "valueFactor", 1.0);
            PerlinNoise first = readField(noise, "first", PerlinNoise.class);
            PerlinNoise second = readField(noise, "second", PerlinNoise.class);

            int octaveStart = permTables.size();
            extractPerlinOctaves(first);
            extractPerlinOctaves(second);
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
            extractPerlinOctaves(perlin);
            return registerEntry(octaveStart, valueFactor, xzScale, yScale);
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
        ImprovedNoise[] levels = readField(perlin, "noiseLevels", ImprovedNoise[].class);
        if (levels == null) {
            throw new IllegalStateException("Missing noiseLevels");
        }
        for (int i = 0; i < count; i++) {
            ImprovedNoise imp = i < levels.length ? levels[i] : null;
            if (imp != null) {
                byte[] p = readField(imp, "p", byte[].class);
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

    private void extractPerlinOctaves(PerlinNoise perlin) throws Exception {
        if (perlin == null) {
            return;
        }
        ImprovedNoise[] levels = readField(perlin, "noiseLevels", ImprovedNoise[].class);
        DoubleList amplitudes = readField(perlin, "amplitudes", DoubleList.class);
        double lowestFreqInput = readDoubleField(perlin, "lowestFreqInputFactor", 1.0);
        double lowestFreqValue = readDoubleField(perlin, "lowestFreqValueFactor", 1.0);

        if (levels == null || amplitudes == null) {
            return;
        }
        double freq = lowestFreqInput;
        double valFactor = lowestFreqValue;
        for (int i = 0; i < levels.length; i++) {
            ImprovedNoise imp = levels[i];
            if (imp != null) {
                double amp = amplitudes.getDouble(i);
                if (amp != 0.0) {
                    byte[] p = readField(imp, "p", byte[].class);
                    if (p != null && p.length == 256) {
                        permTables.add(p.clone());
                        octaveParams.add(imp.xo);
                        octaveParams.add(imp.yo);
                        octaveParams.add(imp.zo);
                        octaveParams.add(freq);
                        octaveParams.add(amp * valFactor);
                    }
                }
            }
            freq *= 2.0;
            valFactor *= 0.5;
        }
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
    private static <T> T readField(Object obj, String name, Class<T> type) throws Exception {
        Class<?> cls = obj.getClass();
        while (cls != null) {
            try {
                Field f = cls.getDeclaredField(name);
                f.setAccessible(true);
                return (T) f.get(obj);
            } catch (NoSuchFieldException ignored) {
                cls = cls.getSuperclass();
            }
        }
        // Fallback: find first field of matching type
        for (Field f : obj.getClass().getDeclaredFields()) {
            if (type.isAssignableFrom(f.getType())) {
                f.setAccessible(true);
                return (T) f.get(obj);
            }
        }
        return null;
    }

    private static double readDoubleField(Object obj, String name, double fallback) {
        try {
            Field f = obj.getClass().getDeclaredField(name);
            f.setAccessible(true);
            return f.getDouble(obj);
        } catch (Throwable t) {
            return fallback;
        }
    }
}

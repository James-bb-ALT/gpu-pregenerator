package dev.gpupregen.noise;

import net.minecraft.world.level.levelgen.DensityFunction;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Column hoisting for flat {@link DensityProgram}s.
 *
 * <p>Clean-room port of the idea published in SuperChunk's
 * {@code analysis/gpu-corner-hoist-2026-10-21.md} Sec. 1 ("Column hoisting"), adapted to
 * gpu-pregenerator's own representation. No SuperChunk code was copied: only the published
 * analysis definitions are reused - a node is <em>y-free</em> when its value cannot depend on
 * the block Y, and a y-free node that samples noise becomes a <em>column slot</em> computed
 * once per (chunk, column) instead of once per lattice point.</p>
 *
 * <p>gpu-pregenerator evaluates one {@link DensityProgram} per density point on a
 * {@code 5 x cellCountY x 5} grid per chunk (see {@link dev.gpupregen.gpu.ChunkComputeEngine}),
 * so a y-free leaf is recomputed {@code cellCountY} times (49 in the Overworld) per column.
 * This class splits a program into:</p>
 * <ul>
 *   <li>a <em>column program</em> - the hoisted leaves, in first-appearance order, evaluated
 *       once per (x, z) at y = 0; and</li>
 *   <li>a <em>point program</em> - the original program with each hoisted leaf replaced by
 *       {@link DensityOp#OP_LOAD_COLUMN_SLOT}.</li>
 * </ul>
 *
 * <p>Slice 1 (this class) hoists only y-free <em>leaves</em> - single opcodes that take no
 * stack inputs and provably ignore {@code y}:</p>
 * <ul>
 *   <li>{@code OP_NOISE_3D} whose noise slot has {@code yScale == 0.0} - the sampled
 *       {@code sy} is then {@code y * 0.0 + 0.0}, i.e. {@code +0.0} or {@code -0.0} by the
 *       sign of {@code y}; the sampler absorbs that sign (see
 *       {@link DensityProgram} {@code evaluateNormalNoise} / {@code sampleImprovedNoise}:
 *       {@code wrap(+/-0.0) == +/-0.0}, {@code +/-0.0 + yo == yo} for {@code yo != 0}, and
 *       {@code floor(+/-0.0) == +/-0.0} with identical integer lattice indices), so the value
 *       is bit-identical for every {@code y};</li>
 *   <li>{@code OP_SHIFT_A} / {@code OP_SHIFT_B} - sampled at fixed y by construction;</li>
 *   <li>{@code OP_END_ISLANDS} - a function of (x, z) only.</li>
 * </ul>
 * <p>Identical leaves share one slot (dedup by opcode + operand). Programs containing
 * branches ({@code OP_RANGE_CHECK} / {@code OP_JUMP}), spline variables
 * ({@code OP_STORE_VAR} / {@code OP_SPLINE_EVAL}) or fallback nodes are left untouched
 * ({@link #tryHoist(DensityProgram)} returns {@code null}); hoisting the composite
 * y-free subtrees around those - e.g. a spline over y-free coordinates, or a shifted noise
 * with {@code yScale == 0} and y-free shifts - is the follow-up slice, as is the
 * two-kernel OpenCL emitter. The CPU path ({@link dev.gpupregen.gpu.CpuComputeEngine})
 * is the only consumer in this slice, and it falls back to the original program whenever
 * hoisting is disabled or unavailable, so behaviour is unchanged in those cases.</p>
 *
 * <p>Kill switch: {@link dev.gpupregen.state.PregenConfig#isCornerHoistEnabled()} /
 * {@code -Dgpupregen.cornerHoist=true} (default off).</p>
 */
public final class ColumnHoistedProgram {

    private final DensityProgram columnProgram;
    private final DensityProgram pointProgram;
    private final int slotCount;

    private ColumnHoistedProgram(DensityProgram columnProgram, DensityProgram pointProgram, int slotCount) {
        this.columnProgram = columnProgram;
        this.pointProgram = pointProgram;
        this.slotCount = slotCount;
    }

    /**
     * Splits {@code program} into a column program and a point program, or returns
     * {@code null} when nothing can be hoisted safely (no y-free leaves, or the program
     * contains branches, spline variables or fallback nodes - see class javadoc).
     * The input program is never modified.
     */
    public static ColumnHoistedProgram tryHoist(DensityProgram program) {
        if (program == null || !program.isPureGpuCompatible()) {
            return null;
        }
        int[] opcodes = program.getOpcodes();
        int[] operands = program.getOperands();
        for (int op : opcodes) {
            switch (op) {
                case DensityOp.OP_RANGE_CHECK, DensityOp.OP_JUMP,
                        DensityOp.OP_FALLBACK_NODE, DensityOp.OP_STORE_VAR,
                        DensityOp.OP_SPLINE_EVAL -> {
                    return null;
                }
                default -> {
                }
            }
        }

        Map<Long, Integer> slotByLeaf = new LinkedHashMap<>();
        List<Integer> columnOps = new ArrayList<>();
        List<Integer> columnArgs = new ArrayList<>();
        int[] pointOps = Arrays.copyOf(opcodes, opcodes.length);
        int[] pointArgs = Arrays.copyOf(operands, operands.length);

        for (int pc = 0; pc < opcodes.length; pc++) {
            int op = opcodes[pc];
            int arg = operands[pc];
            if (!isHoistableLeaf(program, op, arg)) {
                continue;
            }
            long key = ((long) op << 32) | (arg & 0xFFFFFFFFL);
            Integer slot = slotByLeaf.get(key);
            if (slot == null) {
                slot = columnOps.size();
                slotByLeaf.put(key, slot);
                columnOps.add(op);
                columnArgs.add(arg);
            }
            pointOps[pc] = DensityOp.OP_LOAD_COLUMN_SLOT;
            pointArgs[pc] = slot;
        }
        if (columnOps.isEmpty()) {
            return null;
        }

        int slots = columnOps.size();
        DensityProgram columnProgram = new DensityProgram(
                toIntArray(columnOps),
                toIntArray(columnArgs),
                program.getConstants(),
                program.getClampBounds(),
                program.getGradientYBounds(),
                program.getGradientValues(),
                program.getRangeBounds(),
                program.getNoiseEntries(),
                program.getNoiseScalars(),
                program.getPermTables(),
                program.getOctaveParams(),
                program.getSplineNodes(),
                program.getSplineFloats(),
                program.getSplineChildren(),
                new DensityFunction[0],
                Math.max(1, slots),
                true
        );
        DensityProgram pointProgram = new DensityProgram(
                pointOps,
                pointArgs,
                program.getConstants(),
                program.getClampBounds(),
                program.getGradientYBounds(),
                program.getGradientValues(),
                program.getRangeBounds(),
                program.getNoiseEntries(),
                program.getNoiseScalars(),
                program.getPermTables(),
                program.getOctaveParams(),
                program.getSplineNodes(),
                program.getSplineFloats(),
                program.getSplineChildren(),
                new DensityFunction[0],
                program.getMaxStackDepth(),
                program.isPureGpuCompatible()
        );
        return new ColumnHoistedProgram(columnProgram, pointProgram, slots);
    }

    /**
     * A leaf opcode is hoistable when it takes no stack inputs and its value cannot
     * depend on the block Y. See the class javadoc for the exactness argument.
     */
    private static boolean isHoistableLeaf(DensityProgram program, int op, int arg) {
        switch (op) {
            case DensityOp.OP_SHIFT_A, DensityOp.OP_SHIFT_B, DensityOp.OP_END_ISLANDS:
                return true;
            case DensityOp.OP_NOISE_3D: {
                // Noise scalars are packed [valueFactor, xzScale, yScale] per slot
                // (NoiseTablePool.registerEntry); entries are [octaveStart, octaveCount, scalarIdx, flag].
                int[] entries = program.getNoiseEntries();
                double[] scalars = program.getNoiseScalars();
                int eBase = arg * 4;
                if (eBase < 0 || eBase + 2 >= entries.length) {
                    return false;
                }
                int scalarIdx = entries[eBase + 2];
                return scalarIdx >= 0 && scalarIdx + 2 < scalars.length && scalars[scalarIdx + 2] == 0.0;
            }
            default:
                return false;
        }
    }

    public DensityProgram columnProgram() {
        return columnProgram;
    }

    public DensityProgram pointProgram() {
        return pointProgram;
    }

    public int slotCount() {
        return slotCount;
    }

    /**
     * Evaluates the column program once for the column at (x, z) and writes one value
     * per slot into {@code columnSlots}. {@code stackScratch} must hold at least
     * {@link #slotCount()} doubles. The column value is evaluated at y = 0; every hoisted
     * leaf is y-free, so this equals its value at any y.
     */
    public void evaluateColumn(int x, int z, double[] stackScratch, double[] columnSlots) {
        int sp = columnProgram.evaluateIntoStack(x, 0, z, stackScratch);
        if (sp != slotCount) {
            throw new IllegalStateException(
                    "Column program pushed " + sp + " values, expected " + slotCount + " slots");
        }
        System.arraycopy(stackScratch, 0, columnSlots, 0, slotCount);
    }

    /**
     * Evaluates the point program at (x, y, z), reusing the column slots previously
     * computed by {@link #evaluateColumn(int, int, double[], double[])} for (x, z).
     */
    public double evaluatePoint(int x, int y, int z, double[] stack, double[] columnSlots) {
        return pointProgram.evaluate(x, y, z, stack, columnSlots);
    }

    private static int[] toIntArray(List<Integer> values) {
        return values.stream().mapToInt(Integer::intValue).toArray();
    }
}

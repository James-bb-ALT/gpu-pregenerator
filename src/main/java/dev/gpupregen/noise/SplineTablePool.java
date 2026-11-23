package dev.gpupregen.noise;

import net.minecraft.util.CubicSpline;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;

import java.util.ArrayList;
import java.util.List;

/**
 * Flattens Minecraft 1.20.1 {@link CubicSpline} trees into POD integer/float tables
 * for zero-recursion evaluation on both CPU and CUDA sm_86.
 */
public final class SplineTablePool {

    // 4 ints per Multipoint node: [coordVarIdx, pointCount, floatOffset, childOffset]
    private final List<Integer> nodes = new ArrayList<>();
    private final List<Float> floats = new ArrayList<>();
    private final List<Integer> children = new ArrayList<>();

    public interface CoordEmitter {
        int emitCoordinate(DensityFunction coordFn);
    }

    public int addSpline(CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> spline,
                         CoordEmitter coordEmitter) {
        if (spline instanceof CubicSpline.Constant<?, ?> c) {
            int constFloatIdx = floats.size();
            floats.add(c.value());
            return -(constFloatIdx + 1);
        }
        if (spline instanceof CubicSpline.Multipoint<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> m) {
            DensityFunction coordFn = m.coordinate().function().value();
            int varIdx = coordEmitter.emitCoordinate(coordFn);
            float[] locs = m.locations();
            float[] derivs = m.derivatives();
            List<CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate>> vals = m.values();

            int count = locs.length;
            int[] childRefs = new int[count];
            for (int i = 0; i < count; i++) {
                childRefs[i] = addSpline(vals.get(i), coordEmitter);
            }

            int floatOffset = floats.size();
            for (float loc : locs) {
                floats.add(loc);
            }
            for (float deriv : derivs) {
                floats.add(deriv);
            }

            int childOffset = children.size();
            for (int ref : childRefs) {
                children.add(ref);
            }

            int nodeIdx = nodes.size() / 4;
            nodes.add(varIdx);
            nodes.add(count);
            nodes.add(floatOffset);
            nodes.add(childOffset);
            return nodeIdx;
        }
        throw new IllegalArgumentException("Unsupported CubicSpline type: " + spline.getClass().getName());
    }

    public int[] toNodesArray() {
        return nodes.stream().mapToInt(Integer::intValue).toArray();
    }

    public float[] toFloatsArray() {
        float[] arr = new float[floats.size()];
        for (int i = 0; i < arr.length; i++) {
            arr[i] = floats.get(i);
        }
        return arr;
    }

    public int[] toChildrenArray() {
        return children.stream().mapToInt(Integer::intValue).toArray();
    }
}

package dev.gpupregen.mixin;

import net.minecraft.util.CubicSpline;
import net.minecraft.util.ToFloatFunction;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.ArrayList;
import java.util.List;

/**
 * Caches {@link CubicSpline.Multipoint#hashCode()} on immutable spline records and
 * replaces {@link CubicSpline.Multipoint#mapAll} stream allocation with a zero-alloc
 * identity-preserving loop so {@code NoiseChunk.wrap(...)} does not allocate thousands
 * of lists per chunk.
 */
@Mixin(CubicSpline.Multipoint.class)
public abstract class CubicSplineMultipointMixin<C, I extends ToFloatFunction<C>> {

    @Shadow @Final private I coordinate;
    @Shadow @Final private float[] locations;
    @Shadow @Final private List<CubicSpline<C, I>> values;
    @Shadow @Final private float[] derivatives;
    @Shadow @Final private float minValue;
    @Shadow @Final private float maxValue;

    @Unique
    private int gpuPregen$cachedHash;

    @Unique
    private boolean gpuPregen$hasHash;

    @Inject(method = "mapAll", at = @At("HEAD"), cancellable = true)
    @SuppressWarnings("unchecked")
    private void gpuPregen$onMapAllHead(
            CubicSpline.CoordinateVisitor<I> visitor,
            CallbackInfoReturnable<CubicSpline<C, I>> cir) {
        I newCoord = visitor.visit(this.coordinate);
        boolean changed = newCoord != this.coordinate;
        int n = this.values.size();
        List<CubicSpline<C, I>> mapped = null;
        for (int i = 0; i < n; i++) {
            CubicSpline<C, I> oldVal = this.values.get(i);
            CubicSpline<C, I> newVal = oldVal.mapAll(visitor);
            if (mapped == null && newVal != oldVal) {
                mapped = new ArrayList<>(n);
                for (int j = 0; j < i; j++) {
                    mapped.add(this.values.get(j));
                }
                changed = true;
            }
            if (mapped != null) {
                mapped.add(newVal);
            }
        }
        if (!changed) {
            cir.setReturnValue((CubicSpline<C, I>) (Object) this);
            return;
        }
        List<CubicSpline<C, I>> finalValues = mapped != null ? List.copyOf(mapped) : this.values;
        cir.setReturnValue(new CubicSpline.Multipoint<>(
                newCoord, this.locations, finalValues, this.derivatives, this.minValue, this.maxValue));
    }

    @Inject(method = "hashCode", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onHashCodeHead(CallbackInfoReturnable<Integer> cir) {
        if (this.gpuPregen$hasHash) {
            cir.setReturnValue(this.gpuPregen$cachedHash);
        }
    }

    @Inject(method = "hashCode", at = @At("RETURN"))
    private void gpuPregen$onHashCodeReturn(CallbackInfoReturnable<Integer> cir) {
        if (!this.gpuPregen$hasHash) {
            this.gpuPregen$cachedHash = cir.getReturnValueI();
            this.gpuPregen$hasHash = true;
        }
    }
}

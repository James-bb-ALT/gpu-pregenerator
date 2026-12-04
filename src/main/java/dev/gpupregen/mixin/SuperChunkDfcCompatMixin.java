package dev.gpupregen.mixin;

import dev.gpupregen.core.DormantTelemetry;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.lang.reflect.Method;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Allows SuperChunk's C2ME Density Function Compiler ({@code useDensityFunctionCompiler=true})
 * to coexist with non-C2ME AST visitors such as DH Turbo ({@code SurfaceSampler$ColumnNoises})
 * and Lithostitched ({@code NoiseWiringHelper}) by delegating {@code mapAll} to
 * {@code superchunk$fallback()} when a third-party visitor traverses a compiled node.
 */
@Pseudo
@Mixin(
        targets = {
                "dev.superchunk.com.ishland.c2me.opts.dfc.common.gen.CompiledDensityFunction",
                "dev.superchunk.com.ishland.c2me.opts.dfc.common.gen.SubCompiledDensityFunction"
        },
        remap = false
)
public abstract class SuperChunkDfcCompatMixin {

    @Unique
    private static final ConcurrentHashMap<Class<?>, Method> GPU_PREGEN_FALLBACK_METHODS = new ConcurrentHashMap<>();

    @Inject(method = "m_207456_", at = @At("HEAD"), cancellable = true, require = 0)
    private void gpuPregen$onMapAllHead(
            DensityFunction.Visitor visitor,
            CallbackInfoReturnable<DensityFunction> cir
    ) {
        if (visitor == null) {
            return;
        }
        String cls = visitor.getClass().getName();
        if (cls.startsWith("net.minecraft.world.level.levelgen.NoiseChunk")
                || cls.startsWith("dev.superchunk.")) {
            return;
        }
        DormantTelemetry.recordDfcFallback();
        if (DormantTelemetry.isStrictDormantBypass()) {
            return;
        }
        Method fallbackMethod = GPU_PREGEN_FALLBACK_METHODS.computeIfAbsent(this.getClass(), c -> {
            try {
                Method m = c.getMethod("superchunk$fallback");
                m.setAccessible(true);
                return m;
            } catch (Throwable t) {
                return null;
            }
        });
        if (fallbackMethod == null) {
            return;
        }
        try {
            Object fb = fallbackMethod.invoke(this);
            if (fb instanceof DensityFunction df && df != (Object) this) {
                cir.setReturnValue(df.mapAll(visitor));
            }
        } catch (Throwable ignored) {
        }
    }
}

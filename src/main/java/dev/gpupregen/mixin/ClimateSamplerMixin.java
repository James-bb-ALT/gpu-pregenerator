package dev.gpupregen.mixin;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.core.ClimateAstAnalyzer;
import dev.gpupregen.core.DormantTelemetry;
import net.minecraft.core.QuartPos;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Thread-local per-column cache for {@link Climate.Sampler#sample(int, int, int)}.
 * Caches Y-independent 2D climate channels and hoisted 2D subtrees of {@code depth}
 * per {@code (samplerId, quartX, quartZ)} column across all vertical quart samples.
 */
@Mixin(Climate.Sampler.class)
public abstract class ClimateSamplerMixin {

    @Unique
    private static final AtomicInteger GPU_PREGEN_NEXT_SAMPLER_ID = new AtomicInteger(1);

    @Unique
    private static final AtomicBoolean GPU_PREGEN_LOGGED = new AtomicBoolean(false);

    @Unique
    private static final ThreadLocal<ClimateAstAnalyzer.ColumnCache> GPU_PREGEN_TL_CACHE =
            ThreadLocal.withInitial(ClimateAstAnalyzer.ColumnCache::new);

    @Shadow @Final private DensityFunction temperature;
    @Shadow @Final private DensityFunction humidity;
    @Shadow @Final private DensityFunction continentalness;
    @Shadow @Final private DensityFunction erosion;
    @Shadow @Final private DensityFunction depth;
    @Shadow @Final private DensityFunction weirdness;

    @Unique private volatile boolean gpuPregen$analyzed;
    @Unique private int gpuPregen$samplerId;
    @Unique private boolean gpuPregen$temp2d;
    @Unique private boolean gpuPregen$hum2d;
    @Unique private boolean gpuPregen$cont2d;
    @Unique private boolean gpuPregen$ero2d;
    @Unique private boolean gpuPregen$weird2d;
    @Unique private boolean gpuPregen$any2d;
    @Unique private ClimateAstAnalyzer.DepthHoistedPlan gpuPregen$depthPlan;

    @Unique
    private void gpuPregen$initAnalysis() {
        synchronized (this) {
            if (this.gpuPregen$analyzed) {
                return;
            }
            this.gpuPregen$samplerId = GPU_PREGEN_NEXT_SAMPLER_ID.getAndIncrement();
            this.gpuPregen$temp2d = ClimateAstAnalyzer.isYIndependent(this.temperature);
            this.gpuPregen$hum2d = ClimateAstAnalyzer.isYIndependent(this.humidity);
            this.gpuPregen$cont2d = ClimateAstAnalyzer.isYIndependent(this.continentalness);
            this.gpuPregen$ero2d = ClimateAstAnalyzer.isYIndependent(this.erosion);
            this.gpuPregen$weird2d = ClimateAstAnalyzer.isYIndependent(this.weirdness);
            this.gpuPregen$depthPlan = ClimateAstAnalyzer.compileDepthHoisted(this.depth);
            this.gpuPregen$any2d = this.gpuPregen$temp2d
                    || this.gpuPregen$hum2d
                    || this.gpuPregen$cont2d
                    || this.gpuPregen$ero2d
                    || this.gpuPregen$weird2d;
            this.gpuPregen$analyzed = true;

            if (this.gpuPregen$temp2d && this.gpuPregen$hum2d && this.gpuPregen$cont2d
                    && this.gpuPregen$ero2d && this.gpuPregen$weird2d
                    && GPU_PREGEN_LOGGED.compareAndSet(false, true)) {
                ClimateAstAnalyzer.DepthHoistedPlan plan = this.gpuPregen$depthPlan;
                if (plan == null) {
                    GpuPregenMod.LOGGER.info(
                            "ClimateSamplerMixin 2D cache active: T={} H={} C={} E={} W={} depthHoisted=false depthAst={}",
                            this.gpuPregen$temp2d, this.gpuPregen$hum2d, this.gpuPregen$cont2d,
                            this.gpuPregen$ero2d, this.gpuPregen$weird2d,
                            ClimateAstAnalyzer.describeDepthAst(this.depth));
                } else {
                    GpuPregenMod.LOGGER.info(
                            "ClimateSamplerMixin 2D cache active: T={} H={} C={} E={} W={} depthHoisted=true (slots={})",
                            this.gpuPregen$temp2d, this.gpuPregen$hum2d, this.gpuPregen$cont2d,
                            this.gpuPregen$ero2d, this.gpuPregen$weird2d,
                            plan.slots2d().length);
                }
            }
        }
    }

    @Inject(method = "sample", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onSampleHead(
            int qx,
            int qy,
            int qz,
            CallbackInfoReturnable<Climate.TargetPoint> cir
    ) {
        DormantTelemetry.recordClimateSample();
        if (DormantTelemetry.isStrictDormantBypass()) {
            return;
        }
        if (!this.gpuPregen$analyzed) {
            this.gpuPregen$initAnalysis();
        }
        ClimateAstAnalyzer.DepthHoistedPlan plan = this.gpuPregen$depthPlan;
        if (!this.gpuPregen$any2d && plan == null) {
            return;
        }

        int sid = this.gpuPregen$samplerId;
        int h = (sid * 0x9E3779B9) ^ (qx * 0x85EBCA6B) ^ (qz * 0xC2B2AE35);
        int slot = (h ^ (h >>> 16)) & ClimateAstAnalyzer.ColumnCache.MASK;
        int depthOffset = slot * ClimateAstAnalyzer.ColumnCache.MAX_DEPTH_SLOTS;
        ClimateAstAnalyzer.ColumnCache cache = GPU_PREGEN_TL_CACHE.get();

        int bx = QuartPos.toBlock(qx);
        int by = QuartPos.toBlock(qy);
        int bz = QuartPos.toBlock(qz);
        DensityFunction.SinglePointContext ctx = null;

        if (cache.samplerIds[slot] == sid && cache.qxs[slot] == qx && cache.qzs[slot] == qz) {
            float t = this.gpuPregen$temp2d ? cache.temp[slot]
                    : (float) this.temperature.compute(ctx = new DensityFunction.SinglePointContext(bx, by, bz));
            float hu = this.gpuPregen$hum2d ? cache.hum[slot]
                    : (float) this.humidity.compute(ctx != null ? ctx : (ctx = new DensityFunction.SinglePointContext(bx, by, bz)));
            float co = this.gpuPregen$cont2d ? cache.cont[slot]
                    : (float) this.continentalness.compute(ctx != null ? ctx : (ctx = new DensityFunction.SinglePointContext(bx, by, bz)));
            float er = this.gpuPregen$ero2d ? cache.ero[slot]
                    : (float) this.erosion.compute(ctx != null ? ctx : (ctx = new DensityFunction.SinglePointContext(bx, by, bz)));
            float we = this.gpuPregen$weird2d ? cache.weird[slot]
                    : (float) this.weirdness.compute(ctx != null ? ctx : (ctx = new DensityFunction.SinglePointContext(bx, by, bz)));
            float d = plan != null
                    ? (float) plan.evaluate(by, cache.depthSlots, depthOffset)
                    : (float) this.depth.compute(ctx != null ? ctx : new DensityFunction.SinglePointContext(bx, by, bz));
            cir.setReturnValue(Climate.target(t, hu, co, er, d, we));
            return;
        }

        ctx = new DensityFunction.SinglePointContext(bx, by, bz);
        float t = (float) this.temperature.compute(ctx);
        float hu = (float) this.humidity.compute(ctx);
        float co = (float) this.continentalness.compute(ctx);
        float er = (float) this.erosion.compute(ctx);
        float we = (float) this.weirdness.compute(ctx);
        float d;
        if (plan != null) {
            DensityFunction[] slots2d = plan.slots2d();
            for (int k = 0; k < slots2d.length; k++) {
                cache.depthSlots[depthOffset + k] = (float) slots2d[k].compute(ctx);
            }
            d = (float) plan.evaluate(by, cache.depthSlots, depthOffset);
        } else {
            d = (float) this.depth.compute(ctx);
        }

        cache.samplerIds[slot] = sid;
        cache.qxs[slot] = qx;
        cache.qzs[slot] = qz;
        cache.temp[slot] = t;
        cache.hum[slot] = hu;
        cache.cont[slot] = co;
        cache.ero[slot] = er;
        cache.weird[slot] = we;

        cir.setReturnValue(Climate.target(t, hu, co, er, d, we));
    }
}

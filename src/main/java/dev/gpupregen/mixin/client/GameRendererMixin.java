package dev.gpupregen.mixin.client;

import com.mojang.blaze3d.vertex.PoseStack;
import dev.gpupregen.client.PregenProgressScreen;
import dev.gpupregen.compat.ModpackCompatGuard;
import dev.gpupregen.core.DormantTelemetry;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Suppresses 3D world/level rendering (terrain, shaders, DH LODs, chunk meshes) while the
 * opaque {@link PregenProgressScreen} is displayed so GPU and CPU go exclusively to pregen.
 */
@Mixin(GameRenderer.class)
public abstract class GameRendererMixin {

    @Shadow @Final Minecraft minecraft;

    @Inject(method = "renderLevel", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onRenderLevelHead(float partialTick, long finishTimeNano, PoseStack poseStack, CallbackInfo ci) {
        DormantTelemetry.recordRenderFrame();
        if (ModpackCompatGuard.isWorldRenderSuppressed()
                && this.minecraft != null
                && this.minecraft.screen instanceof PregenProgressScreen) {
            ci.cancel();
        }
    }
}

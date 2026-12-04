package dev.gpupregen.client;

import dev.gpupregen.compat.ModpackCompatGuard;
import dev.gpupregen.core.PregenSessionCoordinator;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.network.chat.Component;

import java.text.NumberFormat;

/**
 * Progress overlay screen displayed on first world launch while full-chunk pregeneration runs.
 */
public final class PregenProgressScreen extends Screen {

    private final Screen previousScreen;

    public PregenProgressScreen(Screen previousScreen) {
        super(Component.translatable("gpu_pregen.screen.progress.title"));
        this.previousScreen = previousScreen;
    }

    private Button actionButton;

    @Override
    protected void init() {
        int centerX = this.width / 2;
        this.actionButton = this.addRenderableWidget(Button.builder(
                        Component.translatable("gpu_pregen.screen.progress.cancel"),
                        btn -> {
                            if (ModpackCompatGuard.getActivePhase() == ModpackCompatGuard.PregenPhase.CHUNKS) {
                                PregenSessionCoordinator.requestCancel();
                            } else {
                                PregenSessionCoordinator.skipCurrentWaitPhase();
                            }
                        })
                .bounds(centerX - 100, this.height / 2 + 56, 200, 20)
                .build());
    }

    @Override
    public boolean shouldCloseOnEsc() {
        return false;
    }

    @Override
    public void tick() {
        if (!PregenSessionCoordinator.isRunning() && this.minecraft != null) {
            this.minecraft.setScreen(this.previousScreen);
        }
    }

    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick) {
        // Opaque pre-loading background so no live world frame shows behind the progress screen.
        graphics.fill(0, 0, this.width, this.height, 0xFF0E1117);
        int centerX = this.width / 2;
        int centerY = this.height / 2;
        graphics.fill(centerX - 160, centerY - 82, centerX + 160, centerY + 90, 0xFF161B22);
        graphics.renderOutline(centerX - 160, centerY - 82, 320, 172, 0xFF30363D);
        super.render(graphics, mouseX, mouseY, partialTick);

        ModpackCompatGuard.PregenPhase phase = ModpackCompatGuard.getActivePhase();
        if (this.actionButton != null) {
            this.actionButton.setMessage(phase == ModpackCompatGuard.PregenPhase.CHUNKS
                    ? Component.translatable("gpu_pregen.screen.progress.cancel")
                    : Component.literal("Pular espera"));
        }

        if (phase == ModpackCompatGuard.PregenPhase.DISTANT_HORIZONS) {
            graphics.drawCenteredString(this.font, Component.literal("Aguardando Distant Horizons..."), centerX, centerY - 64, 0xFFFFFF);
            graphics.drawCenteredString(this.font,
                    Component.literal("Processando LODs em fila (Diorama e EMI pausados)"),
                    centerX, centerY - 48, 0xCCCCCC);
            int dhQueued = PregenSessionCoordinator.getWaitDhQueued();
            graphics.fill(centerX - 130, centerY - 22, centerX + 130, centerY - 8, 0xFF1A1A1A);
            graphics.fill(centerX - 130, centerY - 22, centerX + 130, centerY - 8, 0xFF2B6CB0);
            graphics.drawCenteredString(this.font,
                    Component.literal("Fila DH: " + dhQueued + " chunks"),
                    centerX, centerY + 6, 0x80E5FF);
            return;
        }

        if (phase == ModpackCompatGuard.PregenPhase.DIORAMA) {
            graphics.drawCenteredString(this.font, Component.literal("Aguardando Diorama..."), centerX, centerY - 64, 0xFFFFFF);
            graphics.drawCenteredString(this.font,
                    Component.literal("Cozinhando tiles do mapa (EMI ainda pausado)"),
                    centerX, centerY - 48, 0xCCCCCC);
            int[] st = PregenSessionCoordinator.getWaitDioramaStatus();
            double dRatio = Math.max(0.0, Math.min(1.0, st[1] / 100.0));
            int dBarW = 260;
            int dBarX = centerX - dBarW / 2;
            int dBarY = centerY - 22;
            graphics.fill(dBarX - 1, dBarY - 1, dBarX + dBarW + 1, dBarY + 15, 0xFF444444);
            graphics.fill(dBarX, dBarY, dBarX + dBarW, dBarY + 14, 0xFF1A1A1A);
            int dFill = (int) Math.round(dBarW * dRatio);
            if (dFill > 0) {
                graphics.fill(dBarX, dBarY, dBarX + dFill, dBarY + 14, 0xFF38C172);
            }
            graphics.drawCenteredString(this.font,
                    Component.literal("Diorama: " + st[1] + "% | chunks restantes: " + st[0] + " | baking: " + st[2]),
                    centerX, centerY + 6, 0x80E5FF);
            return;
        }

        graphics.drawCenteredString(this.font, this.title, centerX, centerY - 64, 0xFFFFFF);
        graphics.drawCenteredString(this.font,
                Component.translatable("gpu_pregen.screen.progress.subtitle"),
                centerX, centerY - 48, 0xCCCCCC);

        long done = PregenSessionCoordinator.getCompletedChunks();
        long total = Math.max(1L, PregenSessionCoordinator.getTotalChunks());
        double ratio = Math.min(1.0, (double) done / (double) total);
        int percent = (int) Math.round(ratio * 100.0);

        // Progress bar
        int barWidth = 260;
        int barHeight = 14;
        int barX = centerX - barWidth / 2;
        int barY = centerY - 22;
        graphics.fill(barX - 1, barY - 1, barX + barWidth + 1, barY + barHeight + 1, 0xFF444444);
        graphics.fill(barX, barY, barX + barWidth, barY + barHeight, 0xFF1A1A1A);
        int fillWidth = (int) Math.round(barWidth * ratio);
        if (fillWidth > 0) {
            graphics.fill(barX, barY, barX + fillWidth, barY + barHeight, 0xFF38C172);
        }

        NumberFormat fmt = NumberFormat.getIntegerInstance();
        graphics.drawCenteredString(this.font,
                Component.translatable("gpu_pregen.screen.progress.status",
                        fmt.format(done), fmt.format(total), percent),
                centerX, centerY + 2, 0xFFFFFF);

        String speedStr = String.format("%.1f", PregenSessionCoordinator.getChunksPerSecond());
        graphics.drawCenteredString(this.font,
                Component.translatable("gpu_pregen.screen.progress.speed",
                        speedStr, PregenSessionCoordinator.getActiveBackendName()),
                centerX, centerY + 18, 0x80E5FF);

        graphics.drawCenteredString(this.font,
                Component.translatable("gpu_pregen.screen.progress.eta",
                        PregenSessionCoordinator.getFormattedEta()),
                centerX, centerY + 32, 0xFFD27F);
    }

    @Override
    public boolean isPauseScreen() {
        return false;
    }
}

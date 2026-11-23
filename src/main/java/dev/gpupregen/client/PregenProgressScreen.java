package dev.gpupregen.client;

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

    @Override
    protected void init() {
        int centerX = this.width / 2;
        this.addRenderableWidget(Button.builder(
                        Component.translatable("gpu_pregen.screen.progress.cancel"),
                        btn -> PregenSessionCoordinator.requestCancel())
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
        this.renderBackground(graphics);
        super.render(graphics, mouseX, mouseY, partialTick);

        int centerX = this.width / 2;
        int centerY = this.height / 2;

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
}

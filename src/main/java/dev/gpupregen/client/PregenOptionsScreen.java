package dev.gpupregen.client;

import dev.gpupregen.backend.GpuBackendDetector;
import dev.gpupregen.state.PregenConfig;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;
import net.minecraftforge.client.gui.widget.ForgeSlider;

import java.text.NumberFormat;

/**
 * Configuration screen opened from CreateWorldScreen with a 0-500 chunk radius slider,
 * quick presets (OFF, 32, 65, 128, 250, 500), GPU/CPU toggle, and live disk/chunk estimates.
 */
public final class PregenOptionsScreen extends Screen {

    private static final int[] PRESETS = {0, 32, 65, 128, 250, 500};

    private final Screen parent;
    private RadiusSlider radiusSlider;
    private Button modeButton;
    private GpuBackendDetector.DetectionResult detectedBackend;

    public PregenOptionsScreen(Screen parent) {
        super(Component.translatable("gpu_pregen.screen.options.title"));
        this.parent = parent;
    }

    @Override
    protected void init() {
        this.detectedBackend = GpuBackendDetector.detect(PregenConfig.isForceCpuFallback());

        int centerX = this.width / 2;
        int startY = this.height / 2 - 70;
        int panelWidth = 280;

        this.radiusSlider = new RadiusSlider(
                centerX - panelWidth / 2,
                startY,
                panelWidth,
                20,
                PregenConfig.getChunkRadius()
        );
        this.addRenderableWidget(this.radiusSlider);

        // Quick preset row: OFF, 32, 65, 128, 250, 500
        int presetCount = PRESETS.length;
        int gap = 4;
        int presetWidth = (panelWidth - gap * (presetCount - 1)) / presetCount;
        int presetY = startY + 26;
        for (int i = 0; i < presetCount; i++) {
            final int presetValue = PRESETS[i];
            Component label = presetValue == 0
                    ? Component.translatable("gpu_pregen.screen.options.preset.off")
                    : Component.literal(String.valueOf(presetValue));
            int px = (centerX - panelWidth / 2) + i * (presetWidth + gap);
            this.addRenderableWidget(Button.builder(label, btn -> applyRadiusPreset(presetValue))
                    .bounds(px, presetY, presetWidth, 20)
                    .build());
        }

        // Compute Mode Toggle (GPU Default vs Force CPU)
        int modeY = presetY + 28;
        this.modeButton = this.addRenderableWidget(Button.builder(buildModeLabel(), btn -> {
            PregenConfig.setForceCpuFallback(!PregenConfig.isForceCpuFallback());
            this.detectedBackend = GpuBackendDetector.detect(PregenConfig.isForceCpuFallback());
            btn.setMessage(buildModeLabel());
        }).bounds(centerX - panelWidth / 2, modeY, panelWidth, 20).build());

        // Done button
        this.addRenderableWidget(Button.builder(CommonComponents.GUI_DONE, btn -> onClose())
                .bounds(centerX - 100, this.height - 36, 200, 20)
                .build());
    }

    private void applyRadiusPreset(int value) {
        PregenConfig.setChunkRadius(value);
        if (this.radiusSlider != null) {
            this.radiusSlider.setValue(value);
            this.radiusSlider.refreshMessage();
        }
        if (value > 0) {
            PregenConfig.armForFirstLaunch();
        } else {
            PregenConfig.disarm();
        }
    }

    private Component buildModeLabel() {
        return PregenConfig.isForceCpuFallback()
                ? Component.translatable("gpu_pregen.screen.options.mode.cpu")
                : Component.translatable("gpu_pregen.screen.options.mode.gpu");
    }

    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick) {
        this.renderBackground(graphics);
        super.render(graphics, mouseX, mouseY, partialTick);

        int centerX = this.width / 2;
        graphics.drawCenteredString(this.font, this.title, centerX, 24, 0xFFFFFF);

        int radius = PregenConfig.getChunkRadius();
        long totalChunks = PregenConfig.computeTotalChunks(radius);
        String formattedChunks = NumberFormat.getIntegerInstance().format(totalChunks);
        String estDisk = PregenConfig.formatEstimatedDiskSize(totalChunks);
        String backendText = this.detectedBackend != null ? this.detectedBackend.formatSummary() : "Unknown";

        int infoY = this.height / 2 + 16;
        graphics.drawCenteredString(this.font,
                Component.translatable("gpu_pregen.screen.options.stats.total_chunks", formattedChunks),
                centerX, infoY, 0xE0E0E0);
        graphics.drawCenteredString(this.font,
                Component.translatable("gpu_pregen.screen.options.stats.est_disk", estDisk),
                centerX, infoY + 14, 0xFFD27F);
        graphics.drawCenteredString(this.font,
                Component.translatable("gpu_pregen.screen.options.stats.backend", backendText),
                centerX, infoY + 28, 0x80E5FF);
    }

    @Override
    public void onClose() {
        if (PregenConfig.getChunkRadius() > 0) {
            PregenConfig.armForFirstLaunch();
        } else {
            PregenConfig.disarm();
        }
        if (this.minecraft != null) {
            this.minecraft.setScreen(this.parent);
        }
    }

    private static final class RadiusSlider extends ForgeSlider {

        RadiusSlider(int x, int y, int width, int height, int initialValue) {
            super(x, y, width, height,
                    Component.empty(),
                    Component.empty(),
                    PregenConfig.MIN_RADIUS,
                    PregenConfig.MAX_RADIUS,
                    initialValue,
                    1.0,
                    0,
                    true);
            refreshMessage();
        }

        @Override
        protected void applyValue() {
            int radius = this.getValueInt();
            PregenConfig.setChunkRadius(radius);
            if (radius > 0) {
                PregenConfig.armForFirstLaunch();
            } else {
                PregenConfig.disarm();
            }
            refreshMessage();
        }

        void refreshMessage() {
            int radius = this.getValueInt();
            if (radius <= 0) {
                this.setMessage(Component.translatable("gpu_pregen.screen.options.slider.off"));
            } else {
                this.setMessage(Component.translatable("gpu_pregen.screen.options.slider", radius));
            }
        }
    }
}

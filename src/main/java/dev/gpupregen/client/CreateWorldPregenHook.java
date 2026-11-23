package dev.gpupregen.client;

import dev.gpupregen.state.PregenConfig;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.client.gui.screens.worldselection.SelectWorldScreen;
import net.minecraft.network.chat.Component;
import net.minecraftforge.client.event.ScreenEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/**
 * Adds the GPU Pregenerator configuration button to CreateWorldScreen and arms
 * first-launch pregeneration when creating a new world.
 */
public final class CreateWorldPregenHook {

    private CreateWorldPregenHook() {
    }

    @SubscribeEvent
    public static void onScreenInitPost(ScreenEvent.Init.Post event) {
        Screen screen = event.getScreen();
        if (screen instanceof CreateWorldScreen createScreen) {
            // Arm while inside CreateWorldScreen; if the user backs out to SelectWorld/TitleScreen, disarm.
            PregenConfig.armForFirstLaunch();

            int buttonWidth = 148;
            int buttonHeight = 20;
            int x = Math.max(8, createScreen.width - buttonWidth - 8);
            int y = 8;

            Button pregenButton = Button.builder(buildButtonLabel(), btn ->
                            Minecraft.getInstance().setScreen(new PregenOptionsScreen(createScreen)))
                    .bounds(x, y, buttonWidth, buttonHeight)
                    .build();

            event.addListener(pregenButton);
        } else if (screen instanceof SelectWorldScreen || screen instanceof TitleScreen) {
            PregenConfig.disarm();
        }
    }

    private static Component buildButtonLabel() {
        int radius = PregenConfig.getChunkRadius();
        if (radius <= 0) {
            return Component.translatable("gpu_pregen.button.create_world.off");
        }
        Component chunksPart = Component.translatable("gpu_pregen.button.create_world.chunks", radius);
        return Component.translatable("gpu_pregen.button.create_world", chunksPart);
    }
}

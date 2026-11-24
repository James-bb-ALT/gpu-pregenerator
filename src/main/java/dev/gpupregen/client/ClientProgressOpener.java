package dev.gpupregen.client;

import net.minecraft.client.Minecraft;

/**
 * Isolated client-only screen opener so dedicated servers never load client Screen classes.
 */
public final class ClientProgressOpener {

    private ClientProgressOpener() {
    }

    public static void open() {
        Minecraft mc = Minecraft.getInstance();
        mc.execute(() -> mc.setScreen(new PregenProgressScreen(null)));
    }
}

package dev.gpupregen.client;

import net.minecraftforge.common.MinecraftForge;

/**
 * Client-only Forge event bus registration.
 */
public final class ClientHooks {

    private ClientHooks() {
    }

    public static void init() {
        MinecraftForge.EVENT_BUS.register(CreateWorldPregenHook.class);
    }
}

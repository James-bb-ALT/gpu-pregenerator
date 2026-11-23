package dev.gpupregen.state;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.saveddata.SavedData;

/**
 * Persists first-launch pregeneration state per world in data/gpu_pregen_state.dat.
 * Guarantees pregeneration only runs once when the world is created.
 */
public final class WorldPregenSavedData extends SavedData {

    private static final String DATA_NAME = "gpu_pregen_state";
    private static final String KEY_COMPLETED = "Completed";
    private static final String KEY_TARGET_RADIUS = "TargetRadius";
    private static final String KEY_GENERATED_CHUNKS = "GeneratedChunks";

    private boolean completed;
    private int targetRadius;
    private long generatedChunks;

    public WorldPregenSavedData() {
        this.completed = false;
        this.targetRadius = 0;
        this.generatedChunks = 0L;
    }

    public static WorldPregenSavedData getOrCreate(ServerLevel overworld) {
        return overworld.getDataStorage().computeIfAbsent(
                WorldPregenSavedData::load,
                WorldPregenSavedData::new,
                DATA_NAME
        );
    }

    public static WorldPregenSavedData load(CompoundTag tag) {
        WorldPregenSavedData data = new WorldPregenSavedData();
        data.completed = tag.getBoolean(KEY_COMPLETED);
        data.targetRadius = tag.getInt(KEY_TARGET_RADIUS);
        data.generatedChunks = tag.getLong(KEY_GENERATED_CHUNKS);
        return data;
    }

    @Override
    public CompoundTag save(CompoundTag tag) {
        tag.putBoolean(KEY_COMPLETED, completed);
        tag.putInt(KEY_TARGET_RADIUS, targetRadius);
        tag.putLong(KEY_GENERATED_CHUNKS, generatedChunks);
        return tag;
    }

    public boolean isCompleted() {
        return completed;
    }

    public void markCompleted(int radius, long chunksGenerated) {
        this.completed = true;
        this.targetRadius = radius;
        this.generatedChunks = chunksGenerated;
        setDirty();
    }

    public int getTargetRadius() {
        return targetRadius;
    }

    public long getGeneratedChunks() {
        return generatedChunks;
    }
}

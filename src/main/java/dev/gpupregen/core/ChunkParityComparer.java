package dev.gpupregen.core;

import dev.gpupregen.GpuPregenMod;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.QuartPos;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.ChunkStatus;
import net.minecraft.world.level.chunk.LevelChunkSection;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;

/**
 * Dumps or compares a 6x6 (36-chunk) area block-by-block and biome-by-biome against
 * a baseline snapshot so terrain parity bugs can be pinpointed in the live modpack.
 */
public final class ChunkParityComparer {

    private static final int GRID_MIN = -2;
    private static final int GRID_MAX = 3; // 6x6 = 36 chunks

    private ChunkParityComparer() {
    }

    public static void runIfConfigured(ServerLevel overworld, int centerChunkX, int centerChunkZ) {
        String mode = System.getProperty("gpupregen.parityMode");
        String filePath = System.getProperty("gpupregen.parityFile");
        if (mode == null || mode.isBlank() || filePath == null || filePath.isBlank() || overworld == null) {
            return;
        }
        ChunkStatus targetStatus = "SURFACE".equalsIgnoreCase(System.getProperty("gpupregen.parityStatus"))
                ? ChunkStatus.SURFACE
                : ChunkStatus.FULL;
        // Shift SURFACE checks away from spawn so player login does not upgrade them to FULL.
        boolean noOffset = Integer.getInteger("gpupregen.autotest.offsetX", 0) == 0
                && Integer.getInteger("gpupregen.autotest.offsetZ", 0) == 0;
        int targetCenterX = (targetStatus == ChunkStatus.SURFACE && noOffset) ? centerChunkX + 20 : centerChunkX;
        int targetCenterZ = (targetStatus == ChunkStatus.SURFACE && noOffset) ? centerChunkZ + 20 : centerChunkZ;
        try {
            if ("dump".equalsIgnoreCase(mode.trim())) {
                dump36Chunks(overworld, targetCenterX, targetCenterZ, targetStatus, Path.of(filePath));
            } else if ("compare".equalsIgnoreCase(mode.trim())) {
                compare36Chunks(overworld, targetCenterX, targetCenterZ, targetStatus, Path.of(filePath));
            }
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.error("ChunkParityComparer failed (mode={})", mode, t);
        }
    }

    private static void dump36Chunks(
            ServerLevel level, int centerX, int centerZ, ChunkStatus status, Path outFile) throws Exception {
        if (outFile.getParent() != null) {
            Files.createDirectories(outFile.getParent());
        }
        long totalBlocks = 0L;
        long totalBiomes = 0L;
        int minY = level.getMinBuildHeight();
        int height = level.getHeight();
        int minQY = QuartPos.fromBlock(minY);
        int qHeight = QuartPos.fromBlock(height);

        try (DataOutputStream out = new DataOutputStream(
                new BufferedOutputStream(new GZIPOutputStream(new FileOutputStream(outFile.toFile()))))) {
            out.writeInt(36);
            out.writeInt(minY);
            out.writeInt(height);

            // State ID palette table for human-readable diffing
            Map<Integer, String> stateNames = new HashMap<>();
            List<int[]> chunkBlocks = new ArrayList<>(36);
            List<String[]> chunkBiomes = new ArrayList<>(36);
            List<int[]> chunkCoords = new ArrayList<>(36);

            for (int dx = GRID_MIN; dx <= GRID_MAX; dx++) {
                for (int dz = GRID_MIN; dz <= GRID_MAX; dz++) {
                    int cx = centerX + dx;
                    int cz = centerZ + dz;
                    ChunkAccess chunk = level.getChunk(cx, cz, status, true);
                    chunkCoords.add(new int[]{cx, cz});

                    int[] blocks = new int[16 * height * 16];
                    int bi = 0;
                    LevelChunkSection[] sections = chunk.getSections();
                    for (LevelChunkSection sec : sections) {
                        for (int y = 0; y < 16; y++) {
                            for (int z = 0; z < 16; z++) {
                                for (int x = 0; x < 16; x++) {
                                    BlockState state = sec.getBlockState(x, y, z);
                                    int id = Block.getId(state);
                                    blocks[bi++] = id;
                                    stateNames.computeIfAbsent(id, k -> state.toString());
                                }
                            }
                        }
                    }
                    chunkBlocks.add(blocks);
                    totalBlocks += blocks.length;

                    String[] biomes = new String[4 * qHeight * 4];
                    int bIdx = 0;
                    int qx0 = QuartPos.fromBlock(cx << 4);
                    int qz0 = QuartPos.fromBlock(cz << 4);
                    for (int qy = 0; qy < qHeight; qy++) {
                        for (int qz = 0; qz < 4; qz++) {
                            for (int qx = 0; qx < 4; qx++) {
                                Holder<Biome> bh = chunk.getNoiseBiome(qx0 + qx, minQY + qy, qz0 + qz);
                                biomes[bIdx++] = bh.unwrapKey()
                                        .map(k -> k.location().toString())
                                        .orElse("unknown");
                            }
                        }
                    }
                    chunkBiomes.add(biomes);
                    totalBiomes += biomes.length;
                }
            }

            out.writeInt(stateNames.size());
            for (Map.Entry<Integer, String> e : stateNames.entrySet()) {
                out.writeInt(e.getKey());
                out.writeUTF(e.getValue());
            }
            for (int i = 0; i < 36; i++) {
                out.writeInt(chunkCoords.get(i)[0]);
                out.writeInt(chunkCoords.get(i)[1]);
                for (int id : chunkBlocks.get(i)) {
                    out.writeInt(id);
                }
                for (String b : chunkBiomes.get(i)) {
                    out.writeUTF(b);
                }
            }
        }
        GpuPregenMod.LOGGER.info(
                "PARITY36 DUMP SAVED: file={}, chunks=36, blocks={}, biomes={}",
                outFile, totalBlocks, totalBiomes);
    }

    private static void compare36Chunks(
            ServerLevel level, int centerX, int centerZ, ChunkStatus status, Path inFile) throws Exception {
        if (!Files.exists(inFile)) {
            GpuPregenMod.LOGGER.error("PARITY36 COMPARE FAILED: snapshot file not found: {}", inFile);
            return;
        }
        int minY = level.getMinBuildHeight();
        int height = level.getHeight();
        int minQY = QuartPos.fromBlock(minY);
        int qHeight = QuartPos.fromBlock(height);

        long totalBlocks = 0L;
        long totalBlockDiffs = 0L;
        long totalBiomes = 0L;
        long totalBiomeDiffs = 0L;
        int chunksWithBlockDiffs = 0;
        int chunksWithBiomeDiffs = 0;
        int loggedBlockSamples = 0;
        int loggedSurfaceStoneSamples = 0;
        int loggedBiomeSamples = 0;

        try (DataInputStream in = new DataInputStream(
                new BufferedInputStream(new GZIPInputStream(new FileInputStream(inFile.toFile()))))) {
            int count = in.readInt();
            int snapMinY = in.readInt();
            int snapHeight = in.readInt();
            if (snapMinY != minY || snapHeight != height) {
                GpuPregenMod.LOGGER.error("PARITY36 height mismatch: snap=({}, {}), live=({}, {})",
                        snapMinY, snapHeight, minY, height);
                return;
            }
            int paletteSize = in.readInt();
            Map<Integer, String> stateNames = new HashMap<>(paletteSize * 2);
            for (int i = 0; i < paletteSize; i++) {
                stateNames.put(in.readInt(), in.readUTF());
            }

            for (int i = 0; i < count; i++) {
                int cx = in.readInt();
                int cz = in.readInt();
                ChunkAccess chunk = level.getChunk(cx, cz, status, true);
                LevelChunkSection[] sections = chunk.getSections();

                long chunkBlockDiffs = 0L;
                long chunkStoneMismatches = 0L;
                long chunkSurfaceStoneMismatches = 0L;
                int loggedInChunk = 0;
                int bi = 0;
                for (int secIdx = 0; secIdx < sections.length; secIdx++) {
                    LevelChunkSection sec = sections[secIdx];
                    int secMinY = minY + secIdx * 16;
                    for (int y = 0; y < 16; y++) {
                        int wy = secMinY + y;
                        for (int z = 0; z < 16; z++) {
                            int wz = (cz << 4) + z;
                            for (int x = 0; x < 16; x++) {
                                int wx = (cx << 4) + x;
                                int expectedId = in.readInt();
                                BlockState actualState = sec.getBlockState(x, y, z);
                                int actualId = Block.getId(actualState);
                                totalBlocks++;
                                if (expectedId != actualId) {
                                    chunkBlockDiffs++;
                                    totalBlockDiffs++;
                                    String actualName = actualState.toString();
                                    if (actualName.contains("minecraft:stone")) {
                                        chunkStoneMismatches++;
                                        if (wy >= 50) {
                                            chunkSurfaceStoneMismatches++;
                                            if (loggedSurfaceStoneSamples < 10) {
                                                loggedSurfaceStoneSamples++;
                                                GpuPregenMod.LOGGER.warn(
                                                        "PARITY36 SURFACE_STONE #{} at ({}, {}, {}): vanilla={}, gpu={}",
                                                        loggedSurfaceStoneSamples, wx, wy, wz,
                                                        stateNames.getOrDefault(expectedId, "id:" + expectedId),
                                                        actualName);
                                            }
                                        }
                                    }
                                    if (loggedInChunk < 3 && loggedBlockSamples < 120) {
                                        loggedInChunk++;
                                        loggedBlockSamples++;
                                        GpuPregenMod.LOGGER.warn(
                                                "PARITY36 BLOCK DIFF #{} at ({}, {}, {}): vanilla={}, gpu={}",
                                                loggedBlockSamples, wx, wy, wz,
                                                stateNames.getOrDefault(expectedId, "id:" + expectedId),
                                                actualName);
                                    }
                                }
                                bi++;
                            }
                        }
                    }
                }
                if (chunkBlockDiffs > 0) {
                    chunksWithBlockDiffs++;
                    GpuPregenMod.LOGGER.warn(
                            "PARITY36 CHUNK ({}, {}) blockDiffs={}/{} (gpuStoneMismatches={}, surfaceStoneY50={})",
                            cx, cz, chunkBlockDiffs, bi, chunkStoneMismatches, chunkSurfaceStoneMismatches);
                }

                long chunkBiomeDiffs = 0L;
                int qx0 = QuartPos.fromBlock(cx << 4);
                int qz0 = QuartPos.fromBlock(cz << 4);
                for (int qy = 0; qy < qHeight; qy++) {
                    for (int qz = 0; qz < 4; qz++) {
                        for (int qx = 0; qx < 4; qx++) {
                            String expectedBiome = in.readUTF();
                            Holder<Biome> bh = chunk.getNoiseBiome(qx0 + qx, minQY + qy, qz0 + qz);
                            String actualBiome = bh.unwrapKey()
                                    .map(k -> k.location().toString())
                                    .orElse("unknown");
                            totalBiomes++;
                            if (!expectedBiome.equals(actualBiome)) {
                                chunkBiomeDiffs++;
                                totalBiomeDiffs++;
                                if (loggedBiomeSamples < 10) {
                                    loggedBiomeSamples++;
                                    GpuPregenMod.LOGGER.warn(
                                            "PARITY36 BIOME DIFF #{} at chunk ({}, {}) q({}, {}, {}): vanilla={}, gpu={}",
                                            loggedBiomeSamples, cx, cz, qx, qy, qz, expectedBiome, actualBiome);
                                }
                            }
                        }
                    }
                }
                if (chunkBiomeDiffs > 0) {
                    chunksWithBiomeDiffs++;
                }
            }
        }

        GpuPregenMod.LOGGER.info(
                "PARITY36 RESULT: chunks=36, blockDiffs={}/{} (chunksWithDiffs={}), biomeDiffs={}/{} (chunksWithDiffs={})",
                totalBlockDiffs, totalBlocks, chunksWithBlockDiffs,
                totalBiomeDiffs, totalBiomes, chunksWithBiomeDiffs);
    }
}

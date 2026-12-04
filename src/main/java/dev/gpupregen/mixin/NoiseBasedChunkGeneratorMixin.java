package dev.gpupregen.mixin;

import dev.gpupregen.core.BiomeColumnAccelerator;
import dev.gpupregen.core.DormantTelemetry;
import dev.gpupregen.core.FastNoiseChunk;
import dev.gpupregen.core.GpuDensityCache;
import dev.gpupregen.core.SurfaceRuleNormalizer;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.Registry;
import net.minecraft.server.level.WorldGenRegion;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeManager;
import net.minecraft.world.level.biome.BiomeResolver;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.SurfaceRules;
import net.minecraft.world.level.levelgen.WorldGenerationContext;
import net.minecraft.world.level.levelgen.blending.Blender;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.gen.Invoker;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;

/**
 * Consumes precomputed GPU density batches when {@link NoiseBasedChunkGenerator#fillFromNoise}
 * completes and accelerates {@code doFill} for GPU-backed {@link NoiseChunk} instances by skipping
 * guaranteed-air cells in O(1) and tightening guaranteed-solid stone cell writes.
 */
@Mixin(NoiseBasedChunkGenerator.class)
public abstract class NoiseBasedChunkGeneratorMixin {

    @Shadow @Final protected Holder<NoiseGeneratorSettings> settings;
    @Shadow @Final private static BlockState AIR;

    @Unique
    private static final ThreadLocal<WorldGenRegion> GPU_PREGEN_SURFACE_REGION = new ThreadLocal<>();

    @Unique
    private static final ThreadLocal<ChunkAccess> GPU_PREGEN_SURFACE_CHUNK = new ThreadLocal<>();

    @Unique
    private static final ThreadLocal<NoiseRouter> GPU_PREGEN_BIOMES_ROUTER = new ThreadLocal<>();

    @Invoker("createNoiseChunk")
    protected abstract NoiseChunk gpuPregen$createNoiseChunk(
            ChunkAccess chunk,
            StructureManager structureManager,
            Blender blender,
            RandomState randomState
    );

    @Invoker("debugPreliminarySurfaceLevel")
    protected abstract BlockState gpuPregen$debugPreliminarySurfaceLevel(
            NoiseChunk noiseChunk,
            int x,
            int y,
            int z,
            BlockState state
    );

    @Inject(
            method = "buildSurface(Lnet/minecraft/server/level/WorldGenRegion;Lnet/minecraft/world/level/StructureManager;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/chunk/ChunkAccess;)V",
            at = @At("HEAD")
    )
    private void gpuPregen$onBuildSurfaceWorldGenHead(
            WorldGenRegion level,
            StructureManager structureManager,
            RandomState randomState,
            ChunkAccess chunk,
            CallbackInfo ci
    ) {
        GPU_PREGEN_SURFACE_REGION.set(level);
    }

    @Inject(
            method = "buildSurface(Lnet/minecraft/server/level/WorldGenRegion;Lnet/minecraft/world/level/StructureManager;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/chunk/ChunkAccess;)V",
            at = @At("RETURN")
    )
    private void gpuPregen$onBuildSurfaceWorldGenReturn(
            WorldGenRegion level,
            StructureManager structureManager,
            RandomState randomState,
            ChunkAccess chunk,
            CallbackInfo ci
    ) {
        GPU_PREGEN_SURFACE_REGION.remove();
    }

    @Inject(
            method = "buildSurface(Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/levelgen/WorldGenerationContext;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/StructureManager;Lnet/minecraft/world/level/biome/BiomeManager;Lnet/minecraft/core/Registry;Lnet/minecraft/world/level/levelgen/blending/Blender;)V",
            at = @At("HEAD")
    )
    private void gpuPregen$onBuildSurfaceHead(
            ChunkAccess chunk,
            WorldGenerationContext context,
            RandomState randomState,
            StructureManager structureManager,
            BiomeManager biomeManager,
            Registry<Biome> biomes,
            Blender blender,
            CallbackInfo ci
    ) {
        GPU_PREGEN_SURFACE_CHUNK.set(chunk);
    }

    @Redirect(
            method = "buildSurface(Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/levelgen/WorldGenerationContext;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/StructureManager;Lnet/minecraft/world/level/biome/BiomeManager;Lnet/minecraft/core/Registry;Lnet/minecraft/world/level/levelgen/blending/Blender;)V",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/world/level/levelgen/NoiseGeneratorSettings;surfaceRule()Lnet/minecraft/world/level/levelgen/SurfaceRules$RuleSource;"
            )
    )
    private SurfaceRules.RuleSource gpuPregen$normalizeSurfaceRule(NoiseGeneratorSettings settings) {
        DormantTelemetry.recordSurfaceRule();
        if (DormantTelemetry.isStrictDormantBypass()) {
            return settings.surfaceRule();
        }
        return SurfaceRuleNormalizer.specializeForChunk(
                settings.surfaceRule(),
                GPU_PREGEN_SURFACE_REGION.get(),
                GPU_PREGEN_SURFACE_CHUNK.get());
    }

    @Inject(
            method = "buildSurface(Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/levelgen/WorldGenerationContext;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/StructureManager;Lnet/minecraft/world/level/biome/BiomeManager;Lnet/minecraft/core/Registry;Lnet/minecraft/world/level/levelgen/blending/Blender;)V",
            at = @At("RETURN")
    )
    private void gpuPregen$onBuildSurfaceReturn(
            ChunkAccess chunk,
            WorldGenerationContext context,
            RandomState randomState,
            StructureManager structureManager,
            BiomeManager biomeManager,
            Registry<Biome> biomes,
            Blender blender,
            CallbackInfo ci
    ) {
        GPU_PREGEN_SURFACE_CHUNK.remove();
    }

    @Inject(method = "doCreateBiomes", at = @At("HEAD"))
    private void gpuPregen$onDoCreateBiomesHead(
            Blender blender,
            RandomState randomState,
            StructureManager structureManager,
            ChunkAccess chunk,
            CallbackInfo ci
    ) {
        GPU_PREGEN_BIOMES_ROUTER.set(randomState.router());
    }

    @Redirect(
            method = "doCreateBiomes",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/world/level/chunk/ChunkAccess;fillBiomesFromNoise(Lnet/minecraft/world/level/biome/BiomeResolver;Lnet/minecraft/world/level/biome/Climate$Sampler;)V"
            )
    )
    private void gpuPregen$wrapFillBiomes(
            ChunkAccess chunk,
            BiomeResolver resolver,
            Climate.Sampler sampler
    ) {
        DormantTelemetry.recordBiomeWrap();
        if (DormantTelemetry.isStrictDormantBypass()) {
            chunk.fillBiomesFromNoise(resolver, sampler);
            return;
        }
        BiomeResolver wrapped = BiomeColumnAccelerator.wrapResolver(resolver, chunk, GPU_PREGEN_BIOMES_ROUTER.get());
        chunk.fillBiomesFromNoise(wrapped, sampler);
    }

    @Inject(method = "doCreateBiomes", at = @At("RETURN"))
    private void gpuPregen$onDoCreateBiomesReturn(
            Blender blender,
            RandomState randomState,
            StructureManager structureManager,
            ChunkAccess chunk,
            CallbackInfo ci
    ) {
        GPU_PREGEN_BIOMES_ROUTER.remove();
    }

    @Inject(method = "fillFromNoise", at = @At("RETURN"))
    private void gpuPregen$onFillFromNoiseReturn(
            Executor executor,
            Blender blender,
            RandomState randomState,
            StructureManager structureManager,
            ChunkAccess chunk,
            CallbackInfoReturnable<CompletableFuture<ChunkAccess>> cir
    ) {
        if (chunk != null && cir.getReturnValue() != null) {
            ChunkPos pos = chunk.getPos();
            cir.getReturnValue().whenComplete((res, err) -> GpuDensityCache.consume(pos.x, pos.z));
        }
    }

    @Inject(method = "doFill", at = @At("HEAD"), cancellable = true)
    private void gpuPregen$onDoFillHead(
            Blender blender,
            StructureManager structureManager,
            RandomState randomState,
            ChunkAccess chunk,
            int minCellY,
            int cellCountY,
            CallbackInfoReturnable<ChunkAccess> cir
    ) {
        ChunkPos chunkPos = chunk.getPos();
        if (SharedConstants.debugVoidTerrain(chunkPos)) {
            return;
        }
        NoiseChunk noiseChunk = chunk.getOrCreateNoiseChunk(
                c -> this.gpuPregen$createNoiseChunk(c, structureManager, blender, randomState)
        );
        if (!(noiseChunk instanceof FastNoiseChunk fastChunk) || !fastChunk.gpuPregen$isGpuAccelerated()) {
            return;
        }

        Heightmap oceanFloor = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.OCEAN_FLOOR_WG);
        Heightmap worldSurface = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.WORLD_SURFACE_WG);
        int startX = chunkPos.getMinBlockX();
        int startZ = chunkPos.getMinBlockZ();
        Aquifer aquifer = fastChunk.gpuPregen$getAquifer();
        noiseChunk.initializeForFirstCellX();
        BlockPos.MutableBlockPos mutablePos = new BlockPos.MutableBlockPos();
        int cellWidth = fastChunk.gpuPregen$getCellWidth();
        int cellHeight = fastChunk.gpuPregen$getCellHeight();
        int cellCountX = 16 / cellWidth;
        int cellCountZ = 16 / cellWidth;
        BlockState defaultBlock = this.settings.value().defaultBlock();
        boolean defaultIsAir = defaultBlock == AIR;
        int sectionsCount = chunk.getSectionsCount();

        for (int cellX = 0; cellX < cellCountX; cellX++) {
            noiseChunk.advanceCellX(cellX);
            int cellWorldXBase = startX + cellX * cellWidth;
            int cellLocalXBase = cellWorldXBase & 15;

            for (int cellZ = 0; cellZ < cellCountZ; cellZ++) {
                int sectionIdx = sectionsCount - 1;
                LevelChunkSection section = chunk.getSection(sectionIdx);
                int cellWorldZBase = startZ + cellZ * cellWidth;
                int cellLocalZBase = cellWorldZBase & 15;
                boolean fastSolidHeightmapsDone = false;

                for (int cellY = cellCountY - 1; cellY >= 0; cellY--) {
                    noiseChunk.selectCellYZ(cellY, cellZ);
                    int fastMode = fastChunk.gpuPregen$getCellFastMode();

                    if (fastMode == 2) {
                        GpuDensityCache.recordDoFillFastAirSkip();
                        continue;
                    }

                    if (fastMode == 1) {
                        GpuDensityCache.recordDoFillFastSolidCell();
                        if (!defaultIsAir) {
                            int baseBlockY = (minCellY + cellY) * cellHeight;
                            int topBlockY = baseBlockY + cellHeight - 1;
                            if ((baseBlockY >> 4) == (topBlockY >> 4)) {
                                int targetSecIdx = chunk.getSectionIndex(topBlockY);
                                if (sectionIdx != targetSecIdx) {
                                    sectionIdx = targetSecIdx;
                                    section = chunk.getSection(sectionIdx);
                                }
                                int topLocalY = topBlockY & 15;
                                for (int inZ = 0; inZ < cellWidth; inZ++) {
                                    int lz = cellLocalZBase + inZ;
                                    for (int inX = 0; inX < cellWidth; inX++) {
                                        section.setBlockState(cellLocalXBase + inX, topLocalY, lz, defaultBlock, false);
                                    }
                                }
                                if (!fastSolidHeightmapsDone) {
                                    int minHm = Integer.MAX_VALUE;
                                    for (int inZ = 0; inZ < cellWidth; inZ++) {
                                        int lz = cellLocalZBase + inZ;
                                        for (int inX = 0; inX < cellWidth; inX++) {
                                            int lx = cellLocalXBase + inX;
                                            oceanFloor.update(lx, topBlockY, lz, defaultBlock);
                                            worldSurface.update(lx, topBlockY, lz, defaultBlock);
                                            int ofY = oceanFloor.getFirstAvailable(lx, lz);
                                            int wsY = worldSurface.getFirstAvailable(lx, lz);
                                            int colMin = Math.min(ofY, wsY);
                                            if (colMin < minHm) {
                                                minHm = colMin;
                                            }
                                        }
                                    }
                                    if (minHm > topBlockY) {
                                        fastSolidHeightmapsDone = true;
                                    }
                                }
                                for (int inY = cellHeight - 2; inY >= 0; inY--) {
                                    int ly = (baseBlockY + inY) & 15;
                                    for (int inZ = 0; inZ < cellWidth; inZ++) {
                                        int lz = cellLocalZBase + inZ;
                                        for (int inX = 0; inX < cellWidth; inX++) {
                                            section.setBlockState(cellLocalXBase + inX, ly, lz, defaultBlock, false);
                                        }
                                    }
                                }
                            } else {
                                for (int inY = cellHeight - 1; inY >= 0; inY--) {
                                    int blockY = baseBlockY + inY;
                                    int localY = blockY & 15;
                                    int targetSecIdx = chunk.getSectionIndex(blockY);
                                    if (sectionIdx != targetSecIdx) {
                                        sectionIdx = targetSecIdx;
                                        section = chunk.getSection(sectionIdx);
                                    }
                                    boolean updateHm = (inY == cellHeight - 1) && !fastSolidHeightmapsDone;
                                    for (int inZ = 0; inZ < cellWidth; inZ++) {
                                        int lz = cellLocalZBase + inZ;
                                        for (int inX = 0; inX < cellWidth; inX++) {
                                            int lx = cellLocalXBase + inX;
                                            section.setBlockState(lx, localY, lz, defaultBlock, false);
                                            if (updateHm) {
                                                oceanFloor.update(lx, blockY, lz, defaultBlock);
                                                worldSurface.update(lx, blockY, lz, defaultBlock);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // Normal trilinear interpolation + Aquifer/OreVeinifier cell
                    for (int inY = cellHeight - 1; inY >= 0; inY--) {
                        int blockY = (minCellY + cellY) * cellHeight + inY;
                        int localY = blockY & 15;
                        int targetSecIdx = chunk.getSectionIndex(blockY);
                        if (sectionIdx != targetSecIdx) {
                            sectionIdx = targetSecIdx;
                            section = chunk.getSection(sectionIdx);
                        }

                        double deltaY = (double) inY / (double) cellHeight;
                        noiseChunk.updateForY(blockY, deltaY);

                        for (int inX = 0; inX < cellWidth; inX++) {
                            int blockX = cellWorldXBase + inX;
                            int localX = blockX & 15;
                            double deltaX = (double) inX / (double) cellWidth;
                            noiseChunk.updateForX(blockX, deltaX);

                            for (int inZ = 0; inZ < cellWidth; inZ++) {
                                int blockZ = cellWorldZBase + inZ;
                                int localZ = blockZ & 15;
                                double deltaZ = (double) inZ / (double) cellWidth;
                                noiseChunk.updateForZ(blockZ, deltaZ);

                                BlockState state = fastChunk.gpuPregen$getInterpolatedStateDirect();
                                if (state == null) {
                                    state = defaultBlock;
                                }
                                state = this.gpuPregen$debugPreliminarySurfaceLevel(
                                        noiseChunk, blockX, blockY, blockZ, state);
                                if (state != AIR) {
                                    section.setBlockState(localX, localY, localZ, state, false);
                                    oceanFloor.update(localX, blockY, localZ, state);
                                    worldSurface.update(localX, blockY, localZ, state);
                                    if (aquifer.shouldScheduleFluidUpdate() && !state.getFluidState().isEmpty()) {
                                        mutablePos.set(blockX, blockY, blockZ);
                                        chunk.markPosForPostprocessing(mutablePos);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            noiseChunk.swapSlices();
        }
        noiseChunk.stopInterpolation();
        cir.setReturnValue(chunk);
    }
}

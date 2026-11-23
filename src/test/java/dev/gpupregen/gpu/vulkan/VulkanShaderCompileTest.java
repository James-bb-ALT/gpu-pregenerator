package dev.gpupregen.gpu.vulkan;

import org.junit.jupiter.api.Test;
import org.lwjgl.util.shaderc.Shaderc;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class VulkanShaderCompileTest {

    @Test
    void compilesTerrainDensityGlslToValidSpirvAndRunsSelfTestIfVulkanPresent() throws IOException {
        Path compPath = Path.of("src/main/resources/assets/gpu_pregen/shaders/terrain_density.comp");
        Path spvPath = Path.of("src/main/resources/assets/gpu_pregen/shaders/terrain_density.spv");
        assertTrue(Files.exists(compPath), "Missing GLSL compute shader: " + compPath.toAbsolutePath());

        String source = Files.readString(compPath);
        long compiler = Shaderc.shaderc_compiler_initialize();
        long options = Shaderc.shaderc_compile_options_initialize();
        assertNotEquals(0L, compiler);

        try {
            Shaderc.shaderc_compile_options_set_optimization_level(
                    options, Shaderc.shaderc_optimization_level_performance);
            long result = Shaderc.shaderc_compile_into_spv(
                    compiler,
                    source,
                    Shaderc.shaderc_glsl_compute_shader,
                    "terrain_density.comp",
                    "main",
                    options
            );
            try {
                int status = Shaderc.shaderc_result_get_compilation_status(result);
                String err = Shaderc.shaderc_result_get_error_message(result);
                assertEquals(Shaderc.shaderc_compilation_status_success, status, "SPIR-V compile failed: " + err);

                ByteBuffer spvBuf = Shaderc.shaderc_result_get_bytes(result);
                byte[] spvBytes = new byte[spvBuf.remaining()];
                spvBuf.get(spvBytes);
                assertTrue(spvBytes.length > 16);

                // Verify SPIR-V magic number 0x07230203 (little-endian: 0x03, 0x02, 0x23, 0x07)
                assertEquals((byte) 0x03, spvBytes[0]);
                assertEquals((byte) 0x02, spvBytes[1]);
                assertEquals((byte) 0x23, spvBytes[2]);
                assertEquals((byte) 0x07, spvBytes[3]);

                Files.write(spvPath, spvBytes);
            } finally {
                Shaderc.shaderc_result_release(result);
            }
        } finally {
            Shaderc.shaderc_compile_options_release(options);
            Shaderc.shaderc_compiler_release(compiler);
        }

        // If a Vulkan GPU is present on this machine, also verify live Vulkan compute execution!
        try (VulkanComputeEngine engine = new VulkanComputeEngine()) {
            assertTrue(engine.selfTest(), "VulkanComputeEngine selfTest failed on " + engine.getDeviceDescription());
        } catch (IllegalStateException noVulkanDevice) {
            // Acceptable on headless CI without GPU; SPIR-V compilation still verified above.
        }
    }
}

package dev.gpupregen.gpu.vulkan;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.backend.ComputeBackendType;
import dev.gpupregen.gpu.ChunkComputeEngine;
import dev.gpupregen.noise.DensityOp;
import dev.gpupregen.noise.DensityProgram;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkApplicationInfo;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkCommandBufferAllocateInfo;
import org.lwjgl.vulkan.VkCommandBufferBeginInfo;
import org.lwjgl.vulkan.VkCommandPoolCreateInfo;
import org.lwjgl.vulkan.VkComputePipelineCreateInfo;
import org.lwjgl.vulkan.VkDescriptorBufferInfo;
import org.lwjgl.vulkan.VkDescriptorPoolCreateInfo;
import org.lwjgl.vulkan.VkDescriptorPoolSize;
import org.lwjgl.vulkan.VkDescriptorSetAllocateInfo;
import org.lwjgl.vulkan.VkDescriptorSetLayoutBinding;
import org.lwjgl.vulkan.VkDescriptorSetLayoutCreateInfo;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkDeviceCreateInfo;
import org.lwjgl.vulkan.VkDeviceQueueCreateInfo;
import org.lwjgl.vulkan.VkFenceCreateInfo;
import org.lwjgl.vulkan.VkInstance;
import org.lwjgl.vulkan.VkInstanceCreateInfo;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryRequirements;
import org.lwjgl.vulkan.VkPhysicalDevice;
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties;
import org.lwjgl.vulkan.VkPhysicalDeviceProperties;
import org.lwjgl.vulkan.VkPipelineLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineShaderStageCreateInfo;
import org.lwjgl.vulkan.VkPushConstantRange;
import org.lwjgl.vulkan.VkQueue;
import org.lwjgl.vulkan.VkQueueFamilyProperties;
import org.lwjgl.vulkan.VkShaderModuleCreateInfo;
import org.lwjgl.vulkan.VkSubmitInfo;
import org.lwjgl.vulkan.VkWriteDescriptorSet;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;

/**
 * Cross-vendor Vulkan Compute backend (supports AMD Radeon, NVIDIA GeForce/RTX, and Intel Arc)
 * via LWJGL {@code org.lwjgl.vulkan}. Runs on a dedicated headless Vulkan compute queue with zero
 * interference with Minecraft's OpenGL rendering context.
 */
public final class VulkanComputeEngine implements ChunkComputeEngine {

    private static final String SHADER_RESOURCE = "/assets/gpu_pregen/shaders/terrain_density.spv";
    private static final int WORKGROUP_SIZE = 64;
    private static final int BINDING_COUNT = 8;

    private final VkInstance instance;
    private final VkPhysicalDevice physicalDevice;
    private final VkDevice device;
    private final VkQueue computeQueue;
    private final int computeQueueFamily;
    private final VkPhysicalDeviceMemoryProperties memoryProperties;
    private final String deviceName;
    private final int vendorId;

    private final long descriptorSetLayout;
    private final long pipelineLayout;
    private final long shaderModule;
    private final long computePipeline;
    private final long descriptorPool;
    private final long commandPool;
    private final long fence;

    static {
        // Modern NVIDIA/AMD drivers expose 200+ Vulkan extensions; 512 KB prevents LWJGL MemoryStack overflow.
        org.lwjgl.system.Configuration.STACK_SIZE.set(512);
    }

    public VulkanComputeEngine() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            this.instance = createInstance(stack);
            DeviceSelection sel = selectPhysicalDevice(stack, this.instance);
            this.physicalDevice = sel.device;
            this.computeQueueFamily = sel.computeQueueFamily;
            this.deviceName = sel.deviceName;
            this.vendorId = sel.vendorId;

            this.memoryProperties = VkPhysicalDeviceMemoryProperties.calloc();
            VK10.vkGetPhysicalDeviceMemoryProperties(this.physicalDevice, this.memoryProperties);

            this.device = createLogicalDevice(stack, this.physicalDevice, this.computeQueueFamily);
            PointerBuffer pQueue = stack.mallocPointer(1);
            VK10.vkGetDeviceQueue(this.device, this.computeQueueFamily, 0, pQueue);
            this.computeQueue = new VkQueue(pQueue.get(0), this.device);

            this.descriptorSetLayout = createDescriptorSetLayout(stack);
            this.pipelineLayout = createPipelineLayout(stack, this.descriptorSetLayout);
            byte[] spvBytes = loadShaderBytes();
            this.shaderModule = createShaderModule(stack, spvBytes);
            this.computePipeline = createComputePipeline(stack, this.shaderModule, this.pipelineLayout);
            this.descriptorPool = createDescriptorPool(stack);
            this.commandPool = createCommandPool(stack);
            this.fence = createFence(stack);
        }
    }

    @Override
    public ComputeBackendType getBackendType() {
        return ComputeBackendType.VULKAN_COMPUTE;
    }

    @Override
    public String getDeviceDescription() {
        String vendorTag = switch (vendorId) {
            case 0x10DE -> "NVIDIA";
            case 0x1002 -> "AMD";
            case 0x8086 -> "Intel";
            default -> String.format("0x%04X", vendorId);
        };
        return "Vulkan Compute (" + vendorTag + " - " + deviceName + ")";
    }

    @Override
    public boolean selfTest() {
        try {
            DensityProgram testProg = new DensityProgram(
                    new int[]{
                            DensityOp.OP_PUSH_Y_GRADIENT,
                            DensityOp.OP_PUSH_CONST,
                            DensityOp.OP_ADD,
                            DensityOp.OP_CLAMP
                    },
                    new int[]{0, 0, 0, 0},
                    new double[]{0.25},
                    new double[]{-1.0, 1.0},
                    new int[]{-64, 320},
                    new double[]{1.5, -1.5},
                    new DensityFunction[0],
                    4,
                    true
            );

            int[] xs = {0};
            int[] zs = {0};
            int minY = -64;
            int cellH = 8;
            int cellCountY = 49;

            float[] gpuOut = evaluateDensityBatch(testProg, xs, zs, minY, cellH, cellCountY);
            double[] stack = new double[testProg.getMaxStackDepth()];
            for (int cy = 0; cy < cellCountY; cy++) {
                float expected = (float) testProg.evaluate(0, minY + cy * cellH, 0, stack);
                if (Math.abs(gpuOut[cy] - expected) > 1e-4f) {
                    GpuPregenMod.LOGGER.warn("Vulkan self-test mismatch at cy={}: gpu={}, cpu={}",
                            cy, gpuOut[cy], expected);
                    return false;
                }
            }
            return true;
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.warn("Vulkan self-test failed, falling back to CPU", t);
            return false;
        }
    }

    @Override
    public synchronized float[] evaluateDensityBatch(
            DensityProgram program,
            int[] chunkXs,
            int[] chunkZs,
            int minY,
            int cellH,
            int cellCountY
    ) {
        int chunkCount = chunkXs.length;
        int totalPoints = chunkCount * 25 * cellCountY;
        if (chunkCount == 0) {
            return new float[0];
        }

        BufferAlloc[] buffers = new BufferAlloc[BINDING_COUNT];
        try (MemoryStack stack = MemoryStack.stackPush()) {
            buffers[0] = createHostBuffer(stack, Math.max(4, program.getOpcodes().length * 4L));
            writeInts(buffers[0], program.getOpcodes());

            buffers[1] = createHostBuffer(stack, Math.max(4, program.getOperands().length * 4L));
            writeInts(buffers[1], program.getOperands());

            buffers[2] = createHostBuffer(stack, Math.max(4, program.getConstants().length * 4L));
            writeDoublesAsFloats(buffers[2], program.getConstants());

            buffers[3] = createHostBuffer(stack, Math.max(4, program.getGradientYBounds().length * 4L));
            writeInts(buffers[3], program.getGradientYBounds());

            buffers[4] = createHostBuffer(stack, Math.max(4, program.getGradientValues().length * 4L));
            writeDoublesAsFloats(buffers[4], program.getGradientValues());

            buffers[5] = createHostBuffer(stack, Math.max(4, program.getClampBounds().length * 4L));
            writeDoublesAsFloats(buffers[5], program.getClampBounds());

            int[] packedCoords = new int[chunkCount * 2];
            for (int i = 0; i < chunkCount; i++) {
                packedCoords[i * 2] = chunkXs[i];
                packedCoords[i * 2 + 1] = chunkZs[i];
            }
            buffers[6] = createHostBuffer(stack, packedCoords.length * 4L);
            writeInts(buffers[6], packedCoords);

            long outBytes = totalPoints * 4L;
            buffers[7] = createHostBuffer(stack, outBytes);

            long descriptorSet = allocateDescriptorSet(stack);
            updateDescriptorSet(stack, descriptorSet, buffers);

            VkCommandBuffer cmd = allocateCommandBuffer(stack);
            VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                    .flags(VK10.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
            checkVk(VK10.vkBeginCommandBuffer(cmd, beginInfo), "vkBeginCommandBuffer");

            VK10.vkCmdBindPipeline(cmd, VK10.VK_PIPELINE_BIND_POINT_COMPUTE, this.computePipeline);
            VK10.vkCmdBindDescriptorSets(cmd, VK10.VK_PIPELINE_BIND_POINT_COMPUTE,
                    this.pipelineLayout, 0, stack.longs(descriptorSet), null);

            ByteBuffer pushData = stack.malloc(20);
            pushData.putInt(chunkCount);
            pushData.putInt(program.getInstructionCount());
            pushData.putInt(minY);
            pushData.putInt(cellH);
            pushData.putInt(cellCountY);
            pushData.flip();
            VK10.vkCmdPushConstants(cmd, this.pipelineLayout, VK10.VK_SHADER_STAGE_COMPUTE_BIT, 0, pushData);

            int groups = (totalPoints + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
            VK10.vkCmdDispatch(cmd, groups, 1, 1);
            checkVk(VK10.vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

            VK10.vkResetFences(this.device, this.fence);
            VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_SUBMIT_INFO)
                    .pCommandBuffers(stack.pointers(cmd));
            checkVk(VK10.vkQueueSubmit(this.computeQueue, submitInfo, this.fence), "vkQueueSubmit");
            checkVk(VK10.vkWaitForFences(this.device, this.fence, true, 10_000_000_000L), "vkWaitForFences");

            float[] result = readFloats(buffers[7], totalPoints);

            VK10.vkFreeCommandBuffers(this.device, this.commandPool, cmd);
            VK10.vkResetDescriptorPool(this.device, this.descriptorPool, 0);
            return result;
        } finally {
            for (BufferAlloc b : buffers) {
                if (b != null) {
                    VK10.vkDestroyBuffer(this.device, b.buffer, null);
                    VK10.vkFreeMemory(this.device, b.memory, null);
                }
            }
        }
    }

    @Override
    public synchronized void close() {
        VK10.vkDeviceWaitIdle(this.device);
        VK10.vkDestroyFence(this.device, this.fence, null);
        VK10.vkDestroyCommandPool(this.device, this.commandPool, null);
        VK10.vkDestroyDescriptorPool(this.device, this.descriptorPool, null);
        VK10.vkDestroyPipeline(this.device, this.computePipeline, null);
        VK10.vkDestroyShaderModule(this.device, this.shaderModule, null);
        VK10.vkDestroyPipelineLayout(this.device, this.pipelineLayout, null);
        VK10.vkDestroyDescriptorSetLayout(this.device, this.descriptorSetLayout, null);
        VK10.vkDestroyDevice(this.device, null);
        this.memoryProperties.free();
        VK10.vkDestroyInstance(this.instance, null);
    }

    private record DeviceSelection(VkPhysicalDevice device, int computeQueueFamily, String deviceName, int vendorId) {
    }

    private record BufferAlloc(long buffer, long memory, long size) {
    }

    private static VkInstance createInstance(MemoryStack stack) {
        VkApplicationInfo appInfo = VkApplicationInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_APPLICATION_INFO)
                .pApplicationName(stack.UTF8("GPU Pregenerator"))
                .applicationVersion(VK10.VK_MAKE_VERSION(1, 0, 0))
                .pEngineName(stack.UTF8("GpuPregenVulkan"))
                .engineVersion(VK10.VK_MAKE_VERSION(1, 0, 0))
                .apiVersion(VK10.VK_API_VERSION_1_0);

        VkInstanceCreateInfo createInfo = VkInstanceCreateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO)
                .pApplicationInfo(appInfo);

        PointerBuffer pInstance = stack.mallocPointer(1);
        checkVk(VK10.vkCreateInstance(createInfo, null, pInstance), "vkCreateInstance");
        return new VkInstance(pInstance.get(0), createInfo);
    }

    private static DeviceSelection selectPhysicalDevice(MemoryStack stack, VkInstance instance) {
        IntBuffer pCount = stack.mallocInt(1);
        checkVk(VK10.vkEnumeratePhysicalDevices(instance, pCount, null), "vkEnumeratePhysicalDevices(count)");
        int count = pCount.get(0);
        if (count == 0) {
            throw new IllegalStateException("No Vulkan physical devices found");
        }

        PointerBuffer pDevices = stack.mallocPointer(count);
        checkVk(VK10.vkEnumeratePhysicalDevices(instance, pCount, pDevices), "vkEnumeratePhysicalDevices");

        DeviceSelection best = null;
        int bestScore = -1;
        for (int i = 0; i < count; i++) {
            VkPhysicalDevice dev = new VkPhysicalDevice(pDevices.get(i), instance);
            int queueIdx = findComputeQueueFamily(stack, dev);
            if (queueIdx < 0) {
                continue;
            }
            VkPhysicalDeviceProperties props = VkPhysicalDeviceProperties.calloc(stack);
            VK10.vkGetPhysicalDeviceProperties(dev, props);
            int score = props.deviceType() == VK10.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 100 : 10;
            if (score > bestScore) {
                bestScore = score;
                best = new DeviceSelection(dev, queueIdx, props.deviceNameString(), props.vendorID());
            }
        }
        if (best == null) {
            throw new IllegalStateException("No Vulkan compute-capable GPU found");
        }
        return best;
    }

    private static int findComputeQueueFamily(MemoryStack stack, VkPhysicalDevice dev) {
        IntBuffer qCount = stack.mallocInt(1);
        VK10.vkGetPhysicalDeviceQueueFamilyProperties(dev, qCount, null);
        VkQueueFamilyProperties.Buffer props = VkQueueFamilyProperties.calloc(qCount.get(0), stack);
        VK10.vkGetPhysicalDeviceQueueFamilyProperties(dev, qCount, props);

        int fallback = -1;
        for (int i = 0; i < props.capacity(); i++) {
            int flags = props.get(i).queueFlags();
            if ((flags & VK10.VK_QUEUE_COMPUTE_BIT) != 0) {
                // Prefer dedicated async compute queue if available
                if ((flags & VK10.VK_QUEUE_GRAPHICS_BIT) == 0) {
                    return i;
                }
                if (fallback < 0) {
                    fallback = i;
                }
            }
        }
        return fallback;
    }

    private static VkDevice createLogicalDevice(MemoryStack stack, VkPhysicalDevice phys, int queueFamily) {
        VkDeviceQueueCreateInfo.Buffer queueInfo = VkDeviceQueueCreateInfo.calloc(1, stack)
                .sType(VK10.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO)
                .queueFamilyIndex(queueFamily)
                .pQueuePriorities(stack.floats(1.0f));

        VkDeviceCreateInfo createInfo = VkDeviceCreateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO)
                .pQueueCreateInfos(queueInfo);

        PointerBuffer pDevice = stack.mallocPointer(1);
        checkVk(VK10.vkCreateDevice(phys, createInfo, null, pDevice), "vkCreateDevice");
        return new VkDevice(pDevice.get(0), phys, createInfo);
    }

    private long createDescriptorSetLayout(MemoryStack stack) {
        VkDescriptorSetLayoutBinding.Buffer bindings = VkDescriptorSetLayoutBinding.calloc(BINDING_COUNT, stack);
        for (int i = 0; i < BINDING_COUNT; i++) {
            bindings.get(i)
                    .binding(i)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .descriptorCount(1)
                    .stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);
        }
        VkDescriptorSetLayoutCreateInfo info = VkDescriptorSetLayoutCreateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
                .pBindings(bindings);
        LongBuffer pLayout = stack.mallocLong(1);
        checkVk(VK10.vkCreateDescriptorSetLayout(this.device, info, null, pLayout), "vkCreateDescriptorSetLayout");
        return pLayout.get(0);
    }

    private long createPipelineLayout(MemoryStack stack, long setLayout) {
        VkPushConstantRange.Buffer pushRange = VkPushConstantRange.calloc(1, stack)
                .stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT)
                .offset(0)
                .size(20);
        VkPipelineLayoutCreateInfo info = VkPipelineLayoutCreateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO)
                .pSetLayouts(stack.longs(setLayout))
                .pPushConstantRanges(pushRange);
        LongBuffer pLayout = stack.mallocLong(1);
        checkVk(VK10.vkCreatePipelineLayout(this.device, info, null, pLayout), "vkCreatePipelineLayout");
        return pLayout.get(0);
    }

    private static byte[] loadShaderBytes() {
        try (InputStream is = VulkanComputeEngine.class.getResourceAsStream(SHADER_RESOURCE)) {
            if (is == null) {
                throw new IllegalStateException("Missing SPIR-V shader resource: " + SHADER_RESOURCE);
            }
            return is.readAllBytes();
        } catch (IOException e) {
            throw new IllegalStateException("Failed to read SPIR-V shader", e);
        }
    }

    private long createShaderModule(MemoryStack stack, byte[] spvBytes) {
        ByteBuffer code = MemoryUtil.memAlloc(spvBytes.length);
        try {
            code.put(spvBytes).flip();
            VkShaderModuleCreateInfo info = VkShaderModuleCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO)
                    .pCode(code);
            LongBuffer pModule = stack.mallocLong(1);
            checkVk(VK10.vkCreateShaderModule(this.device, info, null, pModule), "vkCreateShaderModule");
            return pModule.get(0);
        } finally {
            MemoryUtil.memFree(code);
        }
    }

    private long createComputePipeline(MemoryStack stack, long module, long layout) {
        VkPipelineShaderStageCreateInfo stage = VkPipelineShaderStageCreateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
                .stage(VK10.VK_SHADER_STAGE_COMPUTE_BIT)
                .module(module)
                .pName(stack.UTF8("main"));
        VkComputePipelineCreateInfo.Buffer info = VkComputePipelineCreateInfo.calloc(1, stack)
                .sType(VK10.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO)
                .stage(stage)
                .layout(layout);
        LongBuffer pPipeline = stack.mallocLong(1);
        checkVk(VK10.vkCreateComputePipelines(this.device, VK10.VK_NULL_HANDLE, info, null, pPipeline),
                "vkCreateComputePipelines");
        return pPipeline.get(0);
    }

    private long createDescriptorPool(MemoryStack stack) {
        VkDescriptorPoolSize.Buffer poolSize = VkDescriptorPoolSize.calloc(1, stack)
                .type(VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .descriptorCount(BINDING_COUNT);
        VkDescriptorPoolCreateInfo info = VkDescriptorPoolCreateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO)
                .maxSets(1)
                .pPoolSizes(poolSize);
        LongBuffer pPool = stack.mallocLong(1);
        checkVk(VK10.vkCreateDescriptorPool(this.device, info, null, pPool), "vkCreateDescriptorPool");
        return pPool.get(0);
    }

    private long createCommandPool(MemoryStack stack) {
        VkCommandPoolCreateInfo info = VkCommandPoolCreateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO)
                .queueFamilyIndex(this.computeQueueFamily)
                .flags(VK10.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
        LongBuffer pPool = stack.mallocLong(1);
        checkVk(VK10.vkCreateCommandPool(this.device, info, null, pPool), "vkCreateCommandPool");
        return pPool.get(0);
    }

    private long createFence(MemoryStack stack) {
        VkFenceCreateInfo info = VkFenceCreateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        LongBuffer pFence = stack.mallocLong(1);
        checkVk(VK10.vkCreateFence(this.device, info, null, pFence), "vkCreateFence");
        return pFence.get(0);
    }

    private long allocateDescriptorSet(MemoryStack stack) {
        VkDescriptorSetAllocateInfo info = VkDescriptorSetAllocateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
                .descriptorPool(this.descriptorPool)
                .pSetLayouts(stack.longs(this.descriptorSetLayout));
        LongBuffer pSet = stack.mallocLong(1);
        checkVk(VK10.vkAllocateDescriptorSets(this.device, info, pSet), "vkAllocateDescriptorSets");
        return pSet.get(0);
    }

    private void updateDescriptorSet(MemoryStack stack, long set, BufferAlloc[] buffers) {
        VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(BINDING_COUNT, stack);
        for (int i = 0; i < BINDING_COUNT; i++) {
            VkDescriptorBufferInfo.Buffer bufInfo = VkDescriptorBufferInfo.calloc(1, stack)
                    .buffer(buffers[i].buffer)
                    .offset(0)
                    .range(buffers[i].size);
            writes.get(i)
                    .sType(VK10.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                    .dstSet(set)
                    .dstBinding(i)
                    .descriptorCount(1)
                    .descriptorType(VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .pBufferInfo(bufInfo);
        }
        VK10.vkUpdateDescriptorSets(this.device, writes, null);
    }

    private VkCommandBuffer allocateCommandBuffer(MemoryStack stack) {
        VkCommandBufferAllocateInfo info = VkCommandBufferAllocateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                .commandPool(this.commandPool)
                .level(VK10.VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                .commandBufferCount(1);
        PointerBuffer pCmd = stack.mallocPointer(1);
        checkVk(VK10.vkAllocateCommandBuffers(this.device, info, pCmd), "vkAllocateCommandBuffers");
        return new VkCommandBuffer(pCmd.get(0), this.device);
    }

    private BufferAlloc createHostBuffer(MemoryStack stack, long size) {
        VkBufferCreateInfo bufInfo = VkBufferCreateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                .size(size)
                .usage(VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
                .sharingMode(VK10.VK_SHARING_MODE_EXCLUSIVE);
        LongBuffer pBuf = stack.mallocLong(1);
        checkVk(VK10.vkCreateBuffer(this.device, bufInfo, null, pBuf), "vkCreateBuffer");
        long buffer = pBuf.get(0);

        VkMemoryRequirements req = VkMemoryRequirements.calloc(stack);
        VK10.vkGetBufferMemoryRequirements(this.device, buffer, req);

        int memType = findMemoryType(req.memoryTypeBits(),
                VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK10.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkMemoryAllocateInfo allocInfo = VkMemoryAllocateInfo.calloc(stack)
                .sType(VK10.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                .allocationSize(req.size())
                .memoryTypeIndex(memType);
        LongBuffer pMem = stack.mallocLong(1);
        checkVk(VK10.vkAllocateMemory(this.device, allocInfo, null, pMem), "vkAllocateMemory");
        long memory = pMem.get(0);

        checkVk(VK10.vkBindBufferMemory(this.device, buffer, memory, 0), "vkBindBufferMemory");
        return new BufferAlloc(buffer, memory, size);
    }

    private int findMemoryType(int typeFilter, int properties) {
        for (int i = 0; i < this.memoryProperties.memoryTypeCount(); i++) {
            if ((typeFilter & (1 << i)) != 0
                    && (this.memoryProperties.memoryTypes(i).propertyFlags() & properties) == properties) {
                return i;
            }
        }
        throw new IllegalStateException("Failed to find suitable Vulkan memory type");
    }

    private void writeInts(BufferAlloc alloc, int[] data) {
        if (data.length == 0) {
            return;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer pData = stack.mallocPointer(1);
            checkVk(VK10.vkMapMemory(this.device, alloc.memory, 0, alloc.size, 0, pData), "vkMapMemory");
            IntBuffer buf = MemoryUtil.memIntBuffer(pData.get(0), data.length);
            buf.put(data);
            VK10.vkUnmapMemory(this.device, alloc.memory);
        }
    }

    private void writeDoublesAsFloats(BufferAlloc alloc, double[] data) {
        if (data.length == 0) {
            return;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer pData = stack.mallocPointer(1);
            checkVk(VK10.vkMapMemory(this.device, alloc.memory, 0, alloc.size, 0, pData), "vkMapMemory");
            FloatBuffer buf = MemoryUtil.memFloatBuffer(pData.get(0), data.length);
            for (double d : data) {
                buf.put((float) d);
            }
            VK10.vkUnmapMemory(this.device, alloc.memory);
        }
    }

    private float[] readFloats(BufferAlloc alloc, int count) {
        float[] out = new float[count];
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer pData = stack.mallocPointer(1);
            checkVk(VK10.vkMapMemory(this.device, alloc.memory, 0, alloc.size, 0, pData), "vkMapMemory");
            FloatBuffer buf = MemoryUtil.memFloatBuffer(pData.get(0), count);
            buf.get(out);
            VK10.vkUnmapMemory(this.device, alloc.memory);
        }
        return out;
    }

    private static void checkVk(int result, String op) {
        if (result != VK10.VK_SUCCESS) {
            throw new IllegalStateException("Vulkan error in " + op + ": code " + result);
        }
    }
}

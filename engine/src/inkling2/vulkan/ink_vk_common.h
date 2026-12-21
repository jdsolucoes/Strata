// engine/src/inkling2/vulkan/ink_vk_common.h - Vulkan 1.2 Compute Runtime, BDA Allocator & Command Batching
// 100% MIT clean-room implementation. Zero third-party dependencies beyond Vulkan 1.2 loader.
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink_vk {

constexpr uint32_t kMaxPushBytes = 128;
constexpr size_t kStagingChunkBytes = 32ULL << 20;  // 32 MiB reusable staging buffer

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceAddress bda = 0;
    void* mapped = nullptr;
    size_t bytes = 0;
    size_t alloc_size = 0;
    bool host_visible = false;
    bool device_local = false;

    bool valid() const noexcept { return buf != VK_NULL_HANDLE && bda != 0; }
};

inline std::string vk_err_str(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        default: return "VkResult(" + std::to_string(static_cast<int>(r)) + ")";
    }
}

struct VkContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBuffer cmd_scratch = VK_NULL_HANDLE;
    VkCommandBuffer cmd_decode = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPipelineCache pipe_cache = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;

    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPhysicalDeviceProperties dev_props{};
    uint32_t subgroup_size = 32;
    VkShaderStageFlags subgroup_stages = 0;
    VkSubgroupFeatureFlags subgroup_ops = 0;
    bool has_subgroup_arith = false;
    bool use_subgroup_arith = false;
    uint32_t max_push_bytes = 128;
    bool has_memory_budget = false;
    bool has_fp16_alu = false;
    bool cmd_recording = false;

    std::string device_name;
    int selected_gpu_index = 0;
    uint32_t enumerated_gpu_count = 0;
    size_t vram_total_bytes = 0;
    size_t vram_allocated_bytes = 0;

    VkBuf staging{};
    std::vector<VkPipeline> owned_pipelines;
    std::unordered_map<VkPipeline, std::string> pipe_names;

    // Opt-in GPU hardware timestamp profiler (STRATA_VK_PROFILE=1; zero overhead when unset)
    static constexpr uint32_t kMaxTsQueries = 16384;
    bool profile_enabled = false;
    uint32_t ts_valid_bits = 0;
    VkQueryPool ts_pool = VK_NULL_HANDLE;
    uint32_t ts_next = 0;
    uint64_t ts_dropped = 0;
    struct TsSpan { const char* name; uint32_t q0, q1; };
    std::vector<TsSpan> ts_spans;
    std::vector<uint64_t> ts_readback;
    struct ProfStat { double ms = 0.0; uint64_t calls = 0; };
    int prof_bucket = 0;  // 0 = prefill (B>1), 1 = decode (B==1)
    bool prof_in_batch = false;
    uint64_t prof_tokens[2] = {0, 0};
    uint64_t prof_steps[2] = {0, 0};
    uint64_t prof_submits[2] = {0, 0};
    double prof_wall_ms[2] = {0.0, 0.0};
    double prof_submit_ms[2] = {0.0, 0.0};
    double prof_wait_ms[2] = {0.0, 0.0};
    std::chrono::steady_clock::time_point prof_batch_t0{};
    std::unordered_map<std::string, ProfStat> prof_stats[2];

    ~VkContext() { shutdown(); }

    void prof_begin_batch(int n_tokens) {
        if (!profile_enabled) return;
        prof_bucket = (n_tokens == 1) ? 1 : 0;
        prof_in_batch = true;
        prof_tokens[prof_bucket] += static_cast<uint64_t>(n_tokens);
        prof_steps[prof_bucket] += 1;
        prof_batch_t0 = std::chrono::steady_clock::now();
    }

    void prof_end_batch() {
        if (!profile_enabled) return;
        prof_wall_ms[prof_bucket] += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - prof_batch_t0).count();
        prof_in_batch = false;
    }

    void prof_collect_spans(const std::vector<TsSpan>& spans, uint32_t next_q) {
        if (!profile_enabled || spans.empty() || next_q == 0) return;
        if (ts_readback.size() < next_q) ts_readback.resize(next_q, 0);
        VkResult r = vkGetQueryPoolResults(
            device, ts_pool, 0, next_q, next_q * sizeof(uint64_t), ts_readback.data(), sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (r == VK_SUCCESS) {
            const uint64_t ts_mask = (ts_valid_bits >= 64u) ? ~0ULL : ((1ULL << ts_valid_bits) - 1ULL);
            const double ns_to_ms = static_cast<double>(dev_props.limits.timestampPeriod) * 1e-6;
            auto& tbl = prof_stats[prof_bucket];
            for (const auto& sp : spans) {
                const uint64_t dt = (ts_readback[sp.q1] - ts_readback[sp.q0]) & ts_mask;
                auto& st = tbl[sp.name];
                st.ms += static_cast<double>(dt) * ns_to_ms;
                st.calls += 1;
            }
        }
    }

    void prof_collect() {
        prof_collect_spans(ts_spans, ts_next);
        ts_spans.clear();
        ts_next = 0;
    }

    void prof_dump() const {
        if (!profile_enabled) return;
        const char* bnames[2] = {"PREFILL (B>1)", "DECODE (B==1)"};
        for (int bi = 0; bi < 2; ++bi) {
            if (prof_stats[bi].empty()) continue;
            std::vector<std::pair<std::string, ProfStat>> rows(prof_stats[bi].begin(), prof_stats[bi].end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
            double gpu_ms = 0.0;
            for (const auto& r : rows) gpu_ms += r.second.ms;
            const double toks = std::max<double>(1.0, static_cast<double>(prof_tokens[bi]));
            const double wall = prof_wall_ms[bi];
            const double cpu_other = std::max(0.0, wall - prof_wait_ms[bi] - prof_submit_ms[bi]);
            std::fprintf(stderr,
                         "\n[vk-profile] %s — %s (tsPeriod=%.2f ns, validBits=%u, dropped=%llu)\n"
                         "  steps=%llu | tokens=%llu | submits=%llu\n"
                         "  wall=%.2f ms (%.3f ms/tok) | GPU_kernels=%.2f ms (%.3f ms/tok) | "
                         "fence_wait=%.2f ms (%.3f ms/tok) | vkSubmit=%.2f ms (%.3f ms/tok) | host/CPU=%.2f ms (%.3f ms/tok)\n",
                         bnames[bi], device_name.c_str(),
                         static_cast<double>(dev_props.limits.timestampPeriod), ts_valid_bits,
                         static_cast<unsigned long long>(ts_dropped),
                         static_cast<unsigned long long>(prof_steps[bi]),
                         static_cast<unsigned long long>(prof_tokens[bi]),
                         static_cast<unsigned long long>(prof_submits[bi]),
                         wall, wall / toks,
                         gpu_ms, gpu_ms / toks,
                         prof_wait_ms[bi], prof_wait_ms[bi] / toks,
                         prof_submit_ms[bi], prof_submit_ms[bi] / toks,
                         cpu_other, cpu_other / toks);
            std::fprintf(stderr, "  %-18s %9s %9s %9s %8s %7s\n", "kernel", "total_ms", "ms/tok", "us/call", "calls", "share");
            for (const auto& r : rows) {
                const double pct = gpu_ms > 0.0 ? (100.0 * r.second.ms / gpu_ms) : 0.0;
                const double us_call = r.second.calls > 0 ? (r.second.ms * 1000.0 / static_cast<double>(r.second.calls)) : 0.0;
                std::fprintf(stderr, "  %-18s %9.2f %9.3f %9.1f %8llu %6.1f%%\n",
                             r.first.c_str(), r.second.ms, r.second.ms / toks, us_call,
                             static_cast<unsigned long long>(r.second.calls), pct);
            }
        }
        std::fflush(stderr);
    }

    void shutdown() {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            prof_dump();
            if (ts_pool != VK_NULL_HANDLE) { vkDestroyQueryPool(device, ts_pool, nullptr); ts_pool = VK_NULL_HANDLE; }
            for (VkPipeline p : owned_pipelines) {
                if (p != VK_NULL_HANDLE) vkDestroyPipeline(device, p, nullptr);
            }
            owned_pipelines.clear();
            pipe_names.clear();
            free_buf(staging);
            if (pipe_layout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device, pipe_layout, nullptr); pipe_layout = VK_NULL_HANDLE; }
            if (pipe_cache != VK_NULL_HANDLE) { vkDestroyPipelineCache(device, pipe_cache, nullptr); pipe_cache = VK_NULL_HANDLE; }
            if (fence != VK_NULL_HANDLE) { vkDestroyFence(device, fence, nullptr); fence = VK_NULL_HANDLE; }
            if (cmd_pool != VK_NULL_HANDLE) { vkDestroyCommandPool(device, cmd_pool, nullptr); cmd_pool = VK_NULL_HANDLE; }
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
    }

    static bool has_extension(const std::vector<VkExtensionProperties>& exts, const char* name) {
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    }

    bool init(int gpu_index, std::string& err, bool allow_env_override = true) {
        if (allow_env_override) {
            if (const char* env = std::getenv("STRATA_VK_GPU"); env && env[0]) {
                gpu_index = std::atoi(env);
            }
        }

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "strata-inkling";
        app.applicationVersion = VK_MAKE_VERSION(0, 1, 85);
        app.pEngineName = "Strata";
        app.engineVersion = VK_MAKE_VERSION(0, 1, 85);
        app.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;

        VkResult r = vkCreateInstance(&ici, nullptr, &instance);
        if (r != VK_SUCCESS) {
            err = "vkCreateInstance failed: " + vk_err_str(r);
            return false;
        }

        uint32_t dev_count = 0;
        r = vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
        if (r != VK_SUCCESS || dev_count == 0) {
            err = "No Vulkan physical devices found";
            return false;
        }
        std::vector<VkPhysicalDevice> devs(dev_count);
        vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());

        enumerated_gpu_count = dev_count;
        if (gpu_index < 0 || gpu_index >= static_cast<int>(dev_count)) {
            err = "Vulkan GPU index " + std::to_string(gpu_index) + " out of range (found " + std::to_string(dev_count) + " devices)";
            return false;
        }
        selected_gpu_index = gpu_index;
        phys = devs[static_cast<size_t>(gpu_index)];

        // Query device properties & subgroup size
        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &sg_props;
        vkGetPhysicalDeviceProperties2(phys, &props2);
        dev_props = props2.properties;
        device_name = dev_props.deviceName;
        subgroup_size = sg_props.subgroupSize ? sg_props.subgroupSize : 32;
        subgroup_stages = sg_props.supportedStages;
        subgroup_ops = sg_props.supportedOperations;
        has_subgroup_arith =
            ((subgroup_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) &&
            ((subgroup_ops & VK_SUBGROUP_FEATURE_BASIC_BIT) != 0) &&
            ((subgroup_ops & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0);
        use_subgroup_arith = has_subgroup_arith;
        if (const char* ns = std::getenv("STRATA_VK_NO_SUBGROUP"); ns && ns[0] == '1') {
            use_subgroup_arith = false;
        }
        max_push_bytes = dev_props.limits.maxPushConstantsSize;

        if (dev_props.apiVersion < VK_API_VERSION_1_2) {
            err = "Vulkan GPU " + device_name + " does not support Vulkan 1.2";
            return false;
        }

        // Check required Vulkan 1.1 + 1.2 + core features
        VkPhysicalDeviceVulkan11Features feat11_avail{};
        feat11_avail.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceVulkan12Features feat12_avail{};
        feat12_avail.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        feat12_avail.pNext = &feat11_avail;
        VkPhysicalDeviceFeatures2 feat2_avail{};
        feat2_avail.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2_avail.pNext = &feat12_avail;
        vkGetPhysicalDeviceFeatures2(phys, &feat2_avail);

        if (!feat2_avail.features.shaderInt64) {
            err = "Vulkan GPU " + device_name + " lacks shaderInt64";
            return false;
        }
        if (!feat12_avail.bufferDeviceAddress || !feat12_avail.shaderInt8 ||
            !feat12_avail.storageBuffer8BitAccess || !feat12_avail.scalarBlockLayout) {
            err = "Vulkan GPU " + device_name + " lacks required Vulkan 1.2 features (BDA / shaderInt8 / 8bitStorage / scalarBlockLayout)";
            return false;
        }
        if (!feat11_avail.storageBuffer16BitAccess) {
            err = "Vulkan GPU " + device_name + " lacks storageBuffer16BitAccess";
            return false;
        }
        has_fp16_alu = (feat12_avail.shaderFloat16 == VK_TRUE);

        // Query extensions
        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> avail_exts(ext_count);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, avail_exts.data());

        std::vector<const char*> enable_exts;
        if (has_extension(avail_exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
            enable_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
            has_memory_budget = true;
        }

        // Find compute queue family
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
        bool found_q = false;
        // Prefer dedicated compute queue if available, else first compute-capable queue
        for (uint32_t i = 0; i < qf_count; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                queue_family = i;
                found_q = true;
                break;
            }
        }
        if (!found_q) {
            for (uint32_t i = 0; i < qf_count; ++i) {
                if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    queue_family = i;
                    found_q = true;
                    break;
                }
            }
        }
        if (!found_q) {
            err = "Vulkan GPU " + device_name + " has no compute queue family";
            return false;
        }
        ts_valid_bits = qfs[queue_family].timestampValidBits;

        float q_prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &q_prio;

        VkPhysicalDeviceVulkan11Features feat11{};
        feat11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        feat11.storageBuffer16BitAccess = VK_TRUE;

        VkPhysicalDeviceVulkan12Features feat12{};
        feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        feat12.pNext = &feat11;
        feat12.bufferDeviceAddress = VK_TRUE;
        feat12.shaderInt8 = VK_TRUE;
        feat12.storageBuffer8BitAccess = VK_TRUE;
        feat12.scalarBlockLayout = VK_TRUE;
        if (feat12_avail.uniformAndStorageBuffer8BitAccess) feat12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
        if (feat12_avail.shaderSubgroupExtendedTypes) feat12.shaderSubgroupExtendedTypes = VK_TRUE;

        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.pNext = &feat12;
        feat2.features.shaderInt64 = VK_TRUE;
        if (feat2_avail.features.shaderInt16) feat2.features.shaderInt16 = VK_TRUE;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &feat2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(enable_exts.size());
        dci.ppEnabledExtensionNames = enable_exts.empty() ? nullptr : enable_exts.data();

        r = vkCreateDevice(phys, &dci, nullptr, &device);
        if (r != VK_SUCCESS) {
            err = "vkCreateDevice failed on " + device_name + ": " + vk_err_str(r);
            return false;
        }
        vkGetDeviceQueue(device, queue_family, 0, &queue);
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        // Compute total device-local VRAM
        vram_total_bytes = 0;
        for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
            if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                vram_total_bytes = std::max<size_t>(vram_total_bytes, mem_props.memoryHeaps[i].size);
            }
        }

        // Command pool + command buffer + fence
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family;
        r = vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool);
        if (r != VK_SUCCESS) { err = "vkCreateCommandPool failed: " + vk_err_str(r); return false; }

        VkCommandBuffer bufs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 2;
        r = vkAllocateCommandBuffers(device, &cbai, bufs);
        if (r != VK_SUCCESS) { err = "vkAllocateCommandBuffers failed: " + vk_err_str(r); return false; }
        cmd_scratch = bufs[0];
        cmd_decode = bufs[1];
        cmd = cmd_scratch;

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        r = vkCreateFence(device, &fci, nullptr, &fence);
        if (r != VK_SUCCESS) { err = "vkCreateFence failed: " + vk_err_str(r); return false; }

        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        r = vkCreatePipelineCache(device, &pcci, nullptr, &pipe_cache);
        if (r != VK_SUCCESS) { err = "vkCreatePipelineCache failed: " + vk_err_str(r); return false; }

        // Single shared pipeline layout: 128-byte push constant range, zero descriptor sets (all BDA pointers!)
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = kMaxPushBytes;

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        r = vkCreatePipelineLayout(device, &plci, nullptr, &pipe_layout);
        if (r != VK_SUCCESS) { err = "vkCreatePipelineLayout failed: " + vk_err_str(r); return false; }

        // Allocate reusable 32 MiB host staging buffer
        if (!alloc_host(kStagingChunkBytes, staging, err)) return false;

        // Optional GPU hardware timestamp profiler (STRATA_VK_PROFILE=1)
        if (const char* pe = std::getenv("STRATA_VK_PROFILE"); pe && pe[0] == '1') {
            if (dev_props.limits.timestampPeriod > 0.0f && ts_valid_bits > 0u) {
                VkQueryPoolCreateInfo qpci{};
                qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qpci.queryCount = kMaxTsQueries;
                if (vkCreateQueryPool(device, &qpci, nullptr, &ts_pool) == VK_SUCCESS) {
                    profile_enabled = true;
                }
            }
        }
        return true;
    }

    void query_vram_budget(size_t& free_bytes, size_t& total_bytes) const {
        total_bytes = vram_total_bytes;
        if (has_memory_budget && phys != VK_NULL_HANDLE) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{};
            bud.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            VkPhysicalDeviceMemoryProperties2 mp2{};
            mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
            mp2.pNext = &bud;
            vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
            size_t best_free = 0;
            size_t best_tot = 0;
            for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; ++i) {
                if (mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    const size_t heap_sz = mp2.memoryProperties.memoryHeaps[i].size;
                    const size_t avail = bud.heapBudget[i] > bud.heapUsage[i] ? (bud.heapBudget[i] - bud.heapUsage[i]) : 0;
                    if (heap_sz > best_tot) {
                        best_tot = heap_sz;
                        best_free = avail;
                    }
                }
            }
            if (best_tot > 0) {
                total_bytes = best_tot;
                free_bytes = best_free;
                return;
            }
        }
        free_bytes = (vram_total_bytes > vram_allocated_bytes) ? (vram_total_bytes - vram_allocated_bytes) : 0;
    }

    int find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags prefer = 0) const {
        int fallback = -1;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) == 0) continue;
            const VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
            if ((f & req) == req) {
                if (prefer == 0 || (f & prefer) == prefer) return static_cast<int>(i);
                if (fallback < 0) fallback = static_cast<int>(i);
            }
        }
        return fallback;
    }

    bool alloc_buf_impl(size_t raw_bytes, VkMemoryPropertyFlags req, VkMemoryPropertyFlags prefer, bool map_it, VkBuf& out, std::string& err) {
        free_buf(out);
        const size_t bytes = std::max<size_t>(256, (raw_bytes + 255u) & ~size_t(255u));

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkResult r = vkCreateBuffer(device, &bci, nullptr, &out.buf);
        if (r != VK_SUCCESS) { err = "vkCreateBuffer(" + std::to_string(bytes) + ") failed: " + vk_err_str(r); return false; }

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, out.buf, &mr);
        int mt = find_memory_type(mr.memoryTypeBits, req, prefer);
        if (mt < 0) {
            vkDestroyBuffer(device, out.buf, nullptr);
            out.buf = VK_NULL_HANDLE;
            err = "No suitable Vulkan memory type for " + std::to_string(bytes) + " bytes";
            return false;
        }

        VkMemoryAllocateFlagsInfo mafi{};
        mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &mafi;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(mt);

        r = vkAllocateMemory(device, &mai, nullptr, &out.mem);
        if (r != VK_SUCCESS) {
            vkDestroyBuffer(device, out.buf, nullptr);
            out.buf = VK_NULL_HANDLE;
            err = "vkAllocateMemory(" + std::to_string(mr.size) + ") failed: " + vk_err_str(r);
            return false;
        }

        r = vkBindBufferMemory(device, out.buf, out.mem, 0);
        if (r != VK_SUCCESS) {
            free_buf(out);
            err = "vkBindBufferMemory failed: " + vk_err_str(r);
            return false;
        }

        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = out.buf;
        out.bda = vkGetBufferDeviceAddress(device, &bdai);
        out.bytes = bytes;
        out.alloc_size = mr.size;
        out.host_visible = (mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        out.device_local = (mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

        if (map_it) {
            r = vkMapMemory(device, out.mem, 0, bytes, 0, &out.mapped);
            if (r != VK_SUCCESS) {
                free_buf(out);
                err = "vkMapMemory failed: " + vk_err_str(r);
                return false;
            }
        }
        if (out.device_local) {
            vram_allocated_bytes += out.alloc_size;
        }
        return true;
    }

    bool alloc_device(size_t bytes, VkBuf& out, std::string& err) {
        return alloc_buf_impl(bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, out, err);
    }

    bool alloc_host(size_t bytes, VkBuf& out, std::string& err) {
        return alloc_buf_impl(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, out, err);
    }

    void free_buf(VkBuf& b) {
        if (device == VK_NULL_HANDLE) return;
        if (b.mapped && b.mem != VK_NULL_HANDLE) {
            vkUnmapMemory(device, b.mem);
            b.mapped = nullptr;
        }
        if (b.buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, b.buf, nullptr);
            b.buf = VK_NULL_HANDLE;
        }
        if (b.mem != VK_NULL_HANDLE) {
            vkFreeMemory(device, b.mem, nullptr);
            b.mem = VK_NULL_HANDLE;
        }
        if (b.device_local && b.alloc_size > 0) {
            vram_allocated_bytes = (vram_allocated_bytes >= b.alloc_size) ? (vram_allocated_bytes - b.alloc_size) : 0;
        }
        b.bda = 0;
        b.bytes = 0;
        b.alloc_size = 0;
        b.host_visible = false;
        b.device_local = false;
    }

    VkPipeline create_pipeline(const uint32_t* spv, size_t spv_bytes, std::string& err,
                               const char* name = nullptr, uint32_t spec_u32 = 0, bool use_spec = false) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv_bytes;
        smci.pCode = spv;

        VkShaderModule sm = VK_NULL_HANDLE;
        VkResult r = vkCreateShaderModule(device, &smci, nullptr, &sm);
        if (r != VK_SUCCESS) {
            err = "vkCreateShaderModule failed: " + vk_err_str(r);
            return VK_NULL_HANDLE;
        }

        VkSpecializationMapEntry sme{0, 0, sizeof(uint32_t)};
        VkSpecializationInfo si{1, &sme, sizeof(uint32_t), &spec_u32};

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        if (use_spec) cpci.stage.pSpecializationInfo = &si;
        cpci.layout = pipe_layout;

        VkPipeline pipe = VK_NULL_HANDLE;
        r = vkCreateComputePipelines(device, pipe_cache, 1, &cpci, nullptr, &pipe);
        vkDestroyShaderModule(device, sm, nullptr);
        if (r != VK_SUCCESS) {
            err = "vkCreateComputePipelines failed: " + vk_err_str(r);
            return VK_NULL_HANDLE;
        }
        owned_pipelines.push_back(pipe);
        if (name) pipe_names[pipe] = name;
        return pipe;
    }

    bool begin_cmd(std::string& err) {
        if (cmd_recording) return true;
        cmd = cmd_scratch;
        VkResult r = vkResetCommandBuffer(cmd, 0);
        if (r != VK_SUCCESS) { err = "vkResetCommandBuffer failed: " + vk_err_str(r); return false; }
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        r = vkBeginCommandBuffer(cmd, &bi);
        if (r != VK_SUCCESS) { err = "vkBeginCommandBuffer failed: " + vk_err_str(r); return false; }
        if (profile_enabled) {
            vkCmdResetQueryPool(cmd, ts_pool, 0, kMaxTsQueries);
            ts_next = 0;
            ts_spans.clear();
        }
        cmd_recording = true;
        return true;
    }

    bool begin_reusable_cmd(VkCommandBuffer target, std::string& err) {
        if (cmd_recording && !submit_and_wait(err)) return false;
        cmd = target;
        VkResult r = vkResetCommandBuffer(cmd, 0);
        if (r != VK_SUCCESS) { cmd = cmd_scratch; err = "vkResetCommandBuffer failed: " + vk_err_str(r); return false; }
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = 0;  // Reusable across sequential submissions after fence completion
        r = vkBeginCommandBuffer(cmd, &bi);
        if (r != VK_SUCCESS) { cmd = cmd_scratch; err = "vkBeginCommandBuffer failed: " + vk_err_str(r); return false; }
        if (profile_enabled) {
            vkCmdResetQueryPool(cmd, ts_pool, 0, kMaxTsQueries);
            ts_next = 0;
            ts_spans.clear();
        }
        cmd_recording = true;
        return true;
    }

    bool end_reusable_cmd(std::vector<TsSpan>& saved_spans, uint32_t& saved_next, std::string& err) {
        VkResult r = vkEndCommandBuffer(cmd);
        cmd_recording = false;
        cmd = cmd_scratch;
        if (r != VK_SUCCESS) { err = "vkEndCommandBuffer failed: " + vk_err_str(r); return false; }
        saved_spans = std::move(ts_spans);
        saved_next = ts_next;
        ts_spans.clear();
        ts_next = 0;
        return true;
    }

    bool submit_and_wait_cmd(VkCommandBuffer target, const std::vector<TsSpan>& spans, uint32_t next_q, std::string& err) {
        VkResult r = vkResetFences(device, 1, &fence);
        if (r != VK_SUCCESS) { err = "vkResetFences failed: " + vk_err_str(r); return false; }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &target;
        const auto ts0 = (profile_enabled && prof_in_batch) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        r = vkQueueSubmit(queue, 1, &si, fence);
        if (profile_enabled && prof_in_batch) {
            prof_submit_ms[prof_bucket] += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ts0).count();
            prof_submits[prof_bucket] += 1;
        }
        if (r != VK_SUCCESS) { err = "vkQueueSubmit failed: " + vk_err_str(r); return false; }
        const auto tw0 = (profile_enabled && prof_in_batch) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        r = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        if (profile_enabled && prof_in_batch) {
            prof_wait_ms[prof_bucket] += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tw0).count();
        }
        if (r != VK_SUCCESS) { err = "vkWaitForFences failed: " + vk_err_str(r); return false; }
        prof_collect_spans(spans, next_q);
        return true;
    }

    void barrier() {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_host_read() {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void dispatch(VkPipeline pipe, uint32_t gx, uint32_t gy, uint32_t gz, const void* pc, uint32_t pc_size) {
        if (gx == 0 || gy == 0 || gz == 0) return;
        bool record_ts = false;
        uint32_t q0 = 0, q1 = 0;
        if (profile_enabled && prof_in_batch) {
            if (ts_next + 2 <= kMaxTsQueries) {
                record_ts = true;
                q0 = ts_next++;
                q1 = ts_next++;
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts_pool, q0);
            } else {
                ++ts_dropped;
            }
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        if (pc && pc_size > 0) {
            vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc);
        }
        vkCmdDispatch(cmd, gx, gy, gz);
        if (record_ts) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts_pool, q1);
            auto it = pipe_names.find(pipe);
            ts_spans.push_back({it != pipe_names.end() ? it->second.c_str() : "unknown", q0, q1});
        }
    }

    void copy_buf(VkBuffer src, VkDeviceSize src_off, VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize bytes) {
        if (bytes == 0) return;
        VkBufferCopy region{};
        region.srcOffset = src_off;
        region.dstOffset = dst_off;
        region.size = bytes;
        vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    }

    void fill_buf(VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize bytes, uint32_t val = 0) {
        if (bytes == 0) return;
        vkCmdFillBuffer(cmd, dst, dst_off, bytes, val);
    }

    bool submit_async(std::string& err) {
        if (!cmd_recording) return true;
        VkResult r = vkEndCommandBuffer(cmd);
        cmd_recording = false;
        if (r != VK_SUCCESS) { err = "vkEndCommandBuffer failed: " + vk_err_str(r); return false; }

        r = vkResetFences(device, 1, &fence);
        if (r != VK_SUCCESS) { err = "vkResetFences failed: " + vk_err_str(r); return false; }

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        const auto ts0 = (profile_enabled && prof_in_batch) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        r = vkQueueSubmit(queue, 1, &si, fence);
        if (profile_enabled && prof_in_batch) {
            prof_submit_ms[prof_bucket] += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ts0).count();
            prof_submits[prof_bucket] += 1;
        }
        if (r != VK_SUCCESS) { err = "vkQueueSubmit failed: " + vk_err_str(r); return false; }
        return true;
    }

    bool wait_fence(std::string& err) {
        const auto tw0 = (profile_enabled && prof_in_batch) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        VkResult r = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        if (profile_enabled && prof_in_batch) {
            prof_wait_ms[prof_bucket] += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tw0).count();
        }
        if (r != VK_SUCCESS) { err = "vkWaitForFences failed: " + vk_err_str(r); return false; }
        prof_collect();
        return true;
    }

    bool submit_and_wait(std::string& err) {
        if (!cmd_recording) return true;
        if (!submit_async(err)) return false;
        return wait_fence(err);
    }

    bool upload(const VkBuf& dst, const void* src, size_t bytes, std::string& err, size_t dst_off = 0) {
        if (bytes == 0) return true;
        if (dst.mapped) {
            std::memcpy(static_cast<uint8_t*>(dst.mapped) + dst_off, src, bytes);
            return true;
        }
        if (cmd_recording && !submit_and_wait(err)) return false;
        const uint8_t* p = static_cast<const uint8_t*>(src);
        size_t done = 0;
        while (done < bytes) {
            const size_t chunk = std::min(bytes - done, staging.bytes);
            std::memcpy(staging.mapped, p + done, chunk);
            if (!begin_cmd(err)) return false;
            copy_buf(staging.buf, 0, dst.buf, dst_off + done, chunk);
            if (!submit_and_wait(err)) return false;
            done += chunk;
        }
        return true;
    }

    bool download(void* dst, const VkBuf& src, size_t bytes, std::string& err, size_t src_off = 0) {
        if (bytes == 0) return true;
        if (src.mapped) {
            std::memcpy(dst, static_cast<const uint8_t*>(src.mapped) + src_off, bytes);
            return true;
        }
        if (cmd_recording && !submit_and_wait(err)) return false;
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < bytes) {
            const size_t chunk = std::min(bytes - done, staging.bytes);
            if (!begin_cmd(err)) return false;
            copy_buf(src.buf, src_off + done, staging.buf, 0, chunk);
            if (!submit_and_wait(err)) return false;
            std::memcpy(p + done, staging.mapped, chunk);
            done += chunk;
        }
        return true;
    }

    bool zero_buf(const VkBuf& dst, std::string& err) {
        if (dst.bytes == 0) return true;
        if (!begin_cmd(err)) return false;
        fill_buf(dst.buf, 0, dst.bytes, 0);
        return submit_and_wait(err);
    }
};

}  // namespace ink_vk

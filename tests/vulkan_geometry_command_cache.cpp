#include "src/Layers/xrRenderVK/GeometryCommandCache.h"
#include "src/Layers/xrRenderVK/OpaqueSecondary.h"
#include "src/Layers/xrRenderVK/OpaquePolicy.h"
#include "xrCommon/xr_vector.h"
#include <thread>
#include <cassert>
#include <chrono>
#include <iostream>
#include <type_traits>
using namespace xray::render::vulkan;

namespace
{
template <class T>
T h(uintptr_t n)
{
    if constexpr (std::is_pointer_v<T>)
        return reinterpret_cast<T>(n);
    else
        return T(n);
}

struct State
{
    VkPipeline pipeline{};
    VkBuffer vertices{}, indices{};
    VkDescriptorSet material{};
    VkExtent2D viewport{}, scissor{};
    VkOffset2D viewport_offset{}, scissor_offset{};
    std::array<std::array<uint8_t, 256>, 5> constants{};

    bool operator==(const State& b) const
    {
        return pipeline == b.pipeline &&
            vertices == b.vertices &&
            indices == b.indices &&
            material == b.material &&
            viewport.width == b.viewport.width &&
            viewport.height == b.viewport.height &&
            scissor.width == b.scissor.width &&
            scissor.height == b.scissor.height &&
            viewport_offset.x == b.viewport_offset.x &&
            viewport_offset.y == b.viewport_offset.y &&
            scissor_offset.x == b.scissor_offset.x &&
            scissor_offset.y == b.scissor_offset.y &&
            constants == b.constants;
    }
} current;

unsigned commands{};
unsigned vertex_binds{};
unsigned level_table_binds{};
VkBuffer previous_vertex{};
VkIndexType index_type{};
std::array<VkDrawIndexedIndirectCommand, 3> indirect_memory{};
xr_vector<std::pair<uint32_t, uint8_t>> recorded_indices;
xr_vector<uint32_t> recorded_instances;
unsigned indirect_calls{};

void VKAPI_PTR direct_draw(VkCommandBuffer, uint32_t, uint32_t, uint32_t first_index, int32_t, uint32_t first_instance)
{
    recorded_indices.emplace_back(first_index, current.constants[0][0]);
    recorded_instances.push_back(first_instance);
}

void VKAPI_PTR indirect_draw(VkCommandBuffer command, VkBuffer, VkDeviceSize offset, uint32_t count, uint32_t stride)
{
    assert(stride == sizeof(VkDrawIndexedIndirectCommand));
    ++indirect_calls;
    for (uint32_t i = 0; i < count; ++i)
    {
        const auto& draw = indirect_memory.at(offset / stride + i);
        direct_draw(command, draw.indexCount, draw.instanceCount, draw.firstIndex, draw.vertexOffset, draw.firstInstance);
    }
}

void VKAPI_PTR pipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline p)
{
    current.pipeline = p;
    ++commands;
}

void VKAPI_PTR viewport(VkCommandBuffer, uint32_t, uint32_t, const VkViewport* p)
{
    current.viewport = { uint32_t(p->width), uint32_t(p->height) };
    current.viewport_offset = { int32_t(p->x), int32_t(p->y) };
    ++commands;
}

void VKAPI_PTR scissor(VkCommandBuffer, uint32_t, uint32_t, const VkRect2D* p)
{
    current.scissor = p->extent;
    current.scissor_offset = p->offset;
    ++commands;
}

void VKAPI_PTR vertices(VkCommandBuffer, uint32_t, uint32_t count, const VkBuffer* p, const VkDeviceSize* offsets)
{
    current.vertices = p[0];
    previous_vertex = count == 2 ? p[1] : VK_NULL_HANDLE;
    assert(offsets[0] == 0 && (count == 1 || offsets[1] == 0));
    ++vertex_binds;
    ++commands;
}

void VKAPI_PTR indices(VkCommandBuffer, VkBuffer p, VkDeviceSize, VkIndexType type)
{
    current.indices = p;
    index_type = type;
    ++commands;
}

void VKAPI_PTR descriptor(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t first, uint32_t count, const VkDescriptorSet* sets, uint32_t,
    const uint32_t*)
{
    if (first == 0)
        current.material = sets[0];
    else
    {
        assert(first == 1 && (count == 1 || count == 2) && sets[0] && (count == 1 || sets[1]));
        ++level_table_binds;
    }
    ++commands;
}

void VKAPI_PTR push(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags flags, uint32_t offset, uint32_t size, const void* data)
{
    for (unsigned stage = 0; stage < current.constants.size(); ++stage)
        if (flags & (1u << stage))
            std::memcpy(current.constants[stage].data() + offset, data, size);
    ++commands;
}
} // namespace

int main()
{
    ScenePassDispatch vk{};
    vk.cmd_bind_pipeline = pipeline;
    vk.cmd_set_viewport = viewport;
    vk.cmd_set_scissor = scissor;
    vk.cmd_bind_vertex_buffers = vertices;
    vk.cmd_bind_index_buffer = indices;
    vk.cmd_bind_descriptor_sets = descriptor;
    vk.cmd_push_constants = push;
    FrameRecordingContext frame{
        h<VkCommandBuffer>(1), h<VkRenderPass>(2), h<VkFramebuffer>(3), { 640, 480 }
    };
    xr_vector<State> reference;
    unsigned baseline{};
    for (bool cached : { false, true })
    {
        GeometryCommandCache cache;
        // Keep the same state across thousands of draws, then vary every input,
        // overlap stage-specific constants and restart a batch/command buffer.
        current = {};
        commands = 0;
        auto run = [&]
        {
            for (unsigned i = 0; i < 5000; ++i)
            {
                auto f = frame;
                if (i >= 4850)
                    f.viewport_offset = { 8, 16 };
                if (i >= 4900)
                    f.extent = { 320, 240 };
                if (i >= 4950)
                    f.command_buffer = h<VkCommandBuffer>(9);
                if (i >= 4810 && i < 4840)
                    f.geometry_scissor = VkRect2D{
                        {   4, static_cast<int32_t>(i / 10) },
                        { 256,                          128 }
                    };
                cache.bind(vk, f, h<VkPipeline>(i / 1250 + 10), h<VkPipelineLayout>(20 + i / 4800), h<VkBuffer>(30 + i / 2000), h<VkBuffer>(40 + i / 3000),
                    h<VkDescriptorSet>(50 + i / 100));
                float mvp[16]{};
                mvp[0] = float(i / 500);
                float surface[12]{};
                surface[0] = float(i / 100);
                float matrices[28]{};
                matrices[0] = 1.f;
                cache.push(vk, f.command_buffer, h<VkPipelineLayout>(20 + i / 4800), VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(mvp), mvp);
                cache.push(vk, f.command_buffer, h<VkPipelineLayout>(20 + i / 4800), VK_SHADER_STAGE_FRAGMENT_BIT, 80, sizeof(surface), surface);
                cache.push(vk, f.command_buffer, h<VkPipelineLayout>(20 + i / 4800), VK_SHADER_STAGE_ALL_GRAPHICS, 128, sizeof(matrices), matrices);
                if (cached)
                    assert(current == reference[i]);
                else
                    reference.push_back(current);
            }
        };
        if (cached)
        {
            GeometryCommandCache::Batch scope(cache);
            run();
        }
        else
            run();
        if (cached)
        {
            std::cout << "5000 draws: state commands " << baseline << " -> " << commands << " (identical draw states)\n";
            assert(commands < baseline / 20);
            // Outside the scope state may have been changed by another renderer.
            const auto count = commands;
            cache.bind(vk, frame, h<VkPipeline>(10), h<VkPipelineLayout>(20), h<VkBuffer>(30), h<VkBuffer>(40), h<VkDescriptorSet>(50));
            assert(commands == count + 6);
            GeometryCommandCache::Batch scope(cache);
            float value = 1, other = 2;
            cache.bind(vk, frame, h<VkPipeline>(10), h<VkPipelineLayout>(20), h<VkBuffer>(30), h<VkBuffer>(40), h<VkDescriptorSet>(50));
            cache.push(vk, frame.command_buffer, h<VkPipelineLayout>(20), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 80, 4, &value);
            cache.push(vk, frame.command_buffer, h<VkPipelineLayout>(20), VK_SHADER_STAGE_FRAGMENT_BIT, 80, 4, &other);
            cache.push(vk, frame.command_buffer, h<VkPipelineLayout>(20), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 80, 4, &value);
            assert(std::memcmp(current.constants[0].data() + 80, &value, 4) == 0 && std::memcmp(current.constants[4].data() + 80, &value, 4) == 0);
            const std::array<uint8_t, 256> complete{};
            const auto layout = h<VkPipelineLayout>(20);
            cache.push(vk, frame.command_buffer, layout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(complete), complete.data());
            cache.push(vk, frame.command_buffer, layout, VK_SHADER_STAGE_GEOMETRY_BIT, 252, 4, &other);
            const auto before_restore = commands;
            cache.push(vk, frame.command_buffer, layout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(complete), complete.data());
            assert(commands == before_restore + 1);
            cache.push(vk, frame.command_buffer, layout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(complete), complete.data());
            assert(commands == before_restore + 1);
            for (const auto& stage : current.constants)
                assert(stage == complete);
        }
        else
            baseline = commands;
    }
    {
        GeometryCommandCache cache;
        const auto layout = h<VkPipelineLayout>(20);
        vk.cmd_draw_indexed = direct_draw;
        vk.cmd_draw_indexed_indirect = indirect_draw;
        vk.multi_draw_indirect = true;
        vk.draw_indirect_first_instance = true;
        vk.max_draw_indirect_count = 2;
        GeometryCommandCache::Batch scope(cache, { h<VkBuffer>(60), indirect_memory.data(), indirect_memory.size() });
        const auto bind = [&](uintptr_t material)
        {
            cache.bind(vk, frame, h<VkPipeline>(10), layout, h<VkBuffer>(30), h<VkBuffer>(40), h<VkDescriptorSet>(material));
        };
        const auto set_constant = [&](uint32_t value)
        {
            cache.push(vk, frame.command_buffer, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(value), &value);
        };
        const auto draw = [&](uint32_t first_index, uint32_t first_instance, bool batchable = true)
        {
            cache.draw_indexed(vk, frame.command_buffer, 3, 1, first_index, 0, batchable, first_instance);
        };
        bind(50);
        set_constant(1);
        draw(3, 14);
        bind(50);
        set_constant(1);
        draw(6, 8);
        set_constant(2);
        draw(9, 6);
        draw(12, 3);
        bind(51);
        draw(15, 2);
        vk.draw_indirect_first_instance = false;
        draw(18, 19);
        draw(21, 0, false);
        const auto saved = scope.finish_indirect();
        const xr_vector<std::pair<uint32_t, uint8_t>> expected{
            {  3, 1 },
            {  6, 1 },
            {  9, 2 },
            { 12, 2 },
            { 15, 2 },
            { 18, 2 },
            { 21, 2 }
        };
        assert(indirect_calls == 1 && saved == 1 && recorded_indices == expected);
        assert((recorded_instances == xr_vector<uint32_t>{ 14, 8, 6, 3, 2, 19, 0 }));
    }
    GeometryCommandCache cache;
    GeometryCommandCache::Batch scope(cache);
    const auto layout = h<VkPipelineLayout>(20);
    const auto vertex = h<VkBuffer>(30);
    const auto index = h<VkBuffer>(40);
    const auto material = h<VkDescriptorSet>(50);
    const auto first_previous = h<VkBuffer>(60);
    const auto new_previous = h<VkBuffer>(61);
    const auto bind_motion = [&](VkBuffer previous)
    {
        cache.bind_buffers(vk, frame, h<VkPipeline>(10), layout, vertex, index, material, previous);
    };
    vertex_binds = 0;
    bind_motion(first_previous);
    const auto first = commands;
    bind_motion(first_previous);
    assert(commands == first && vertex_binds == 1 && previous_vertex == first_previous);
    bind_motion(new_previous);
    assert(commands == first + 1 && vertex_binds == 2 && previous_vertex == new_previous);
    bind_motion(VK_NULL_HANDLE);
    bind_motion(new_previous);
    assert(commands == first + 3 && vertex_binds == 4 && previous_vertex == new_previous);
    cache.bind_buffers(vk, frame, h<VkPipeline>(10), layout, vertex, { index, VK_INDEX_TYPE_UINT16 }, material, new_previous);
    assert(commands == first + 4 && index_type == VK_INDEX_TYPE_UINT16 && vertex_binds == 4);
    bind_motion(new_previous);
    assert(commands == first + 5 && index_type == VK_INDEX_TYPE_UINT32 && vertex_binds == 4);

    cache.invalidate();
    const auto rain = h<VkPipeline>(11);
    cache.bind(vk, frame, rain, layout, vertex, index, material, first_previous);
    assert(vertex_binds == 5 && previous_vertex == first_previous);
    cache.bind(vk, frame, rain, layout, vertex, index, material, first_previous);
    assert(vertex_binds == 5);
    cache.bind(vk, frame, rain, layout, vertex, index, material, new_previous);
    assert(vertex_binds == 6 && previous_vertex == new_previous);
    cache.bind_buffers(vk, frame, rain, layout, vertex, index, material, new_previous);
    assert(vertex_binds == 6);
    cache.invalidate();
    cache.bind_buffers(vk, frame, rain, layout, vertex, index, material, new_previous);
    assert(vertex_binds == 7);

    const auto bindless_layout = h<VkPipelineLayout>(21);
    const auto incompatible_layout = h<VkPipelineLayout>(22);
    const auto records = h<VkDescriptorSet>(70);
    const auto textures = h<VkDescriptorSet>(71);
    const auto bindless = [&](const auto& recording)
    {
        cache.bind(vk, recording, rain, bindless_layout, vertex, index, VK_NULL_HANDLE);
        return cache.bind_auxiliary_sets(vk, recording.command_buffer, bindless_layout, layout, records, textures);
    };
    assert(bindless(frame) && level_table_binds == 1);
    cache.bind(vk, frame, rain, layout, vertex, index, material);
    assert(!bindless(frame) && level_table_binds == 1);
    auto clipped = frame;
    clipped.geometry_scissor = VkRect2D{
        {   2,   4 },
        { 320, 240 }
    };
    assert(!bindless(clipped) && level_table_binds == 1);
    cache.bind(vk, clipped, rain, incompatible_layout, vertex, index, material);
    assert(bindless(clipped) && level_table_binds == 2);
    cache.invalidate();
    assert(bindless(clipped) && level_table_binds == 3);
    clipped.command_buffer = h<VkCommandBuffer>(9);
    assert(bindless(clipped) && level_table_binds == 4);
    cache.bind(vk, clipped, rain, layout, vertex, index, material);
    DrawUniformBinding stream{};
    stream.bind = [](const auto&, auto, auto set, const void*)
    {
        return set == 1;
    };
    assert(cache.bind_draw(&stream, clipped, layout, 1));
    assert(bindless(clipped) && level_table_binds == 5);
    assert(!bindless(clipped) && level_table_binds == 5);

    const auto lighting = [&](VkDescriptorSet sky)
    {
        return cache.bind_auxiliary_sets(vk, clipped.command_buffer, layout, layout, records, sky);
    };
    cache.bind(vk, clipped, rain, layout, vertex, index, material);
    assert(lighting(textures));
    cache.bind(vk, clipped, rain, layout, vertex, index, h<VkDescriptorSet>(99));
    assert(!lighting(textures));
    assert(lighting(h<VkDescriptorSet>(98)));
    assert(lighting(VK_NULL_HANDLE) && !lighting(VK_NULL_HANDLE));
    assert(bindless(clipped) && level_table_binds == 9);

    // A draw uniform at set 3 preserves the pose pair at sets 1 and 2.
    const auto poses = [&](VkDescriptorSet previous)
    {
        return cache.bind_auxiliary_sets(vk, clipped.command_buffer, layout, VK_NULL_HANDLE, records, previous);
    };
    cache.bind_buffers(vk, clipped, rain, layout, vertex, index, material);
    assert(poses(textures));
    stream.bind = [](const auto&, auto, auto set, const void*)
    {
        return set == 3;
    };
    assert(cache.bind_draw(&stream, clipped, layout, 3));
    assert(!poses(textures));
    assert(poses(records));
    assert(poses(textures));
    cache.invalidate();
    assert(poses(textures));

    // Destroy the producer's stack and change its dispatch before replay.
    // The consumer gets only a const packet and a different command buffer.
    ScenePassDispatch source = vk;
    source.cmd_draw_indexed = direct_draw;
    source.cmd_draw_indexed_indirect = indirect_draw;
    const auto produce = [&]
    {
        GeometryCommandCache local;
        OpaqueCapture capture(source, 7);
        {
            GeometryCommandCache::Batch batch(local);
            auto view = frame;
            view.geometry_scissor = VkRect2D{
                {  5,  6 },
                { 70, 80 }
            };
            local.bind(source, view, rain, layout, vertex, index, material);
            uint32_t constant = 17;
            local.push(source, view.command_buffer, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &constant);
            local.draw_indexed(source, view.command_buffer, 6, 2, 45, -2, false, 9);
            constant = 23;
            local.push(source, view.command_buffer, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &constant);
            local.draw_indexed(source, view.command_buffer, 12, 1, 51, 0, false, 11);
        }
        return capture.finish();
    };
    recorded_indices.clear();
    recorded_instances.clear();
    const auto packet = produce();
    assert(recorded_indices.empty() && packet.order() == 7 && packet.draws() == 2);
    assert(source.cmd_draw_indexed == direct_draw);
    source = {};
    current = {};
    std::thread worker(
        [&]
        {
            packet.replay(h<VkCommandBuffer>(88));
        });
    worker.join();
    assert(current.pipeline == rain && current.material == material && current.vertices == vertex);
    assert(current.scissor_offset.x == 5 && current.scissor.height == 80);
    assert((recorded_indices ==
        xr_vector<std::pair<uint32_t, uint8_t>>{
            { 45, 17 },
            { 51, 23 }
    }));
    assert((recorded_instances == xr_vector<uint32_t>{ 9, 11 }));
    ScenePassDispatch extended = vk;
    extended.cmd_bind_descriptor_sets = [](VkCommandBuffer command, VkPipelineBindPoint, VkPipelineLayout, uint32_t first, uint32_t count,
                                            const VkDescriptorSet* values, uint32_t dynamic_count, const uint32_t* offsets)
    {
        assert(command == h<VkCommandBuffer>(89) && first == 1 && count == 2);
        assert(values[0] == h<VkDescriptorSet>(70) && values[1] == h<VkDescriptorSet>(71));
        assert(dynamic_count == 1 && offsets[0] == 256);
        ++commands;
    };
    extended.cmd_draw_indexed_indirect_count =
        [](VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset, VkBuffer counter, VkDeviceSize counter_offset, uint32_t count, uint32_t stride)
    {
        assert(command == h<VkCommandBuffer>(89) && buffer == h<VkBuffer>(60) && offset == 24);
        assert(counter == h<VkBuffer>(61) && counter_offset == 48 && count == 3 && stride == 20);
        ++commands;
    };
    const auto before_extended = commands;
    OpaqueCapture capture(extended, 8);
    VkDescriptorSet sets[]{ h<VkDescriptorSet>(70), h<VkDescriptorSet>(71) };
    uint32_t dynamic = 256;
    extended.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 2, sets, 1, &dynamic);
    extended.cmd_draw_indexed_indirect_count(frame.command_buffer, h<VkBuffer>(60), 24, h<VkBuffer>(61), 48, 3, 20);
    const auto counted = capture.finish();
    sets[0] = sets[1] = VK_NULL_HANDLE;
    dynamic = 0;
    assert(commands == before_extended);
    counted.replay(h<VkCommandBuffer>(89));
    assert(commands == before_extended + 2);
    const auto before_empty = commands;
    OpaqueCapture empty(vk, 8);
    vk.cmd_bind_pipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, rain);
    const auto no_draws = empty.finish();
    no_draws.replay(frame.command_buffer);
    assert(!no_draws.draws() && commands == before_empty);

    // Finish recording in reverse order. The primary must still execute the
    // original draw order, skipping empty leading and trailing packets.
    OpaquePoolDispatch api{};
    api.create = [](VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool* out)
    {
        static uintptr_t next = 100;
        *out = h<VkCommandPool>(++next);
        return VK_SUCCESS;
    };
    api.destroy = [](VkDevice, VkCommandPool, const VkAllocationCallbacks*) {};
    api.reset = [](VkDevice, VkCommandPool, VkCommandPoolResetFlags)
    {
        return VK_SUCCESS;
    };
    api.allocate = [](VkDevice, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* out)
    {
        assert(info->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY);
        *out = info->commandPool == h<VkCommandPool>(101) ? h<VkCommandBuffer>(201) : h<VkCommandBuffer>(202);
        return VK_SUCCESS;
    };
    api.begin = [](VkCommandBuffer, const VkCommandBufferBeginInfo* begin)
    {
        assert(begin->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT);
        const auto& parent = *begin->pInheritanceInfo;
        assert(parent.renderPass == h<VkRenderPass>(301) && parent.subpass == 0 && parent.framebuffer == h<VkFramebuffer>(302));
        return VK_SUCCESS;
    };
    static bool fail_end{};
    api.end = [](VkCommandBuffer)
    {
        return fail_end ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS;
    };
    static unsigned executions{};
    api.execute = [](VkCommandBuffer, uint32_t count, const VkCommandBuffer* cmds)
    {
        assert(count == 2 && cmds[0] == h<VkCommandBuffer>(201) && cmds[1] == h<VkCommandBuffer>(202));
        ++executions;
    };
    OpaqueFramePools pools;
    FrameRecordingContext geometry{};
    geometry.render_pass = h<VkRenderPass>(301);
    geometry.framebuffer = h<VkFramebuffer>(302);
    geometry.opaque_pools = &pools;
    ScenePassDispatch draws_api{};
    draws_api.cmd_draw = [](VkCommandBuffer cmd, uint32_t, uint32_t, uint32_t first, uint32_t)
    {
        assert(cmd == h<VkCommandBuffer>(201 + first));
    };
    xr_vector<OpaquePacket> packets;
    OpaqueCapture group(draws_api, 0);
    group.collect(geometry, packets);
    for (unsigned i = 0; i < 2; ++i)
    {
        geometry.opaque_boundary();
        draws_api.cmd_draw(frame.command_buffer, 3, 1, i, 0);
        geometry.opaque_boundary();
    }
    packets.push_back(group.finish());
    geometry.opaque_boundary = nullptr;
    geometry.opaque_marker = nullptr;
    for (bool fail : { false, true })
    {
        pools.retire(h<VkDevice>(1), 0, api);
        OpaqueSecondary batch(packets, geometry);
        assert(batch.prepare() == 2);
        fail_end = fail;
        batch.record(1);
        assert(!batch.ready());
        batch.record(0);
        assert(batch.ready() == !fail);
        if (batch.ready())
            batch.execute(frame.command_buffer);
        pools.seal();
    }
    assert(executions == 1);

    // Inputs are relative CPU costs, independent of clock frequency.
    const auto select = [](OpaqueCost parallel, bool executed)
    {
        OpaquePolicy policy;
        for (unsigned i = 0; i < 5; ++i)
        {
            assert(!policy.choose(42, 4));
            policy.observe(100, false, false, { 100. });
            assert(policy.split() == 50 && policy.choose(42, 4));
            auto sample = parallel;
            if (i == 1)
                sample.total *= 10.; // one scheduling outlier
            policy.observe(101, true, executed, sample);
        }
        assert(policy.calibrated());
        return policy;
    };
    OpaqueCost balanced{ 70., 30., 10. };
    balanced.packet(0);
    balanced.packet(150);
    balanced.packet(150);
    assert(balanced.jobs == 2 && balanced.commands == 300 && balanced.largest == 150);
    auto policy = select(balanced, true);
    assert(policy.choose(42, 4) && !policy.choose(42, 1));
    policy.observe(3, false, false, { 1. });
    assert(!policy.choose(42, 4));
    policy.observe(100, false, false, { 100. });
    assert(policy.choose(42, 4));
    assert(!policy.choose(43, 4) && !policy.calibrated());
    assert(!select(balanced, false).choose(42, 4));
    auto skewed = balanced;
    skewed.largest = 295;
    assert(!select(skewed, true).choose(42, 4));
    auto expensive = balanced;
    expensive.total = 120.;
    assert(!select(expensive, true).choose(42, 4));
    // A cold-start win must not force slow secondary recording throughout
    // the level. Roll the initial comparisons out with fresh paired samples.
    auto stale = select(balanced, true);
    auto stable = select(balanced, true);
    unsigned direct = 0;
    for (unsigned i = 0; i < 200; ++i)
    {
        const bool attempt = stale.choose(42, 4);
        stale.observe(100, attempt, attempt, attempt ? expensive : OpaqueCost{ 100. });
        const bool keep = stable.choose(42, 4);
        direct += !keep;
        stable.observe(100, keep, keep, keep ? balanced : OpaqueCost{ 100. });
    }
    assert(direct && direct < 20);
    for (unsigned i = 0; i < 10; ++i)
    {
        assert(!stale.choose(42, 4));
        stale.observe(100, false, false, { 100. });
    }
    assert(stable.choose(42, 4));
    stable.observe(100, true, false, balanced);
    assert(!stable.choose(42, 4));
    OpaquePolicy changing;
    assert(!changing.choose(42, 4));
    changing.observe(100, false, false, { 100. });
    assert(changing.choose(42, 4));
    changing.observe(400, true, true, balanced);
    assert(!changing.choose(42, 4) && !changing.calibrated());
}

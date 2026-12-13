#include "src/Layers/xrRenderVK/GeometryCommandCache.h"
#include <cassert>
#include <chrono>
#include <iostream>
#include <type_traits>
#include <vector>
using namespace xray::render::vulkan;
namespace {
template<class T> T h(uintptr_t n) { if constexpr(std::is_pointer_v<T>) return reinterpret_cast<T>(n); else return T(n); }
struct State {
    VkPipeline pipeline{}; VkBuffer vertices{}, indices{}; VkDescriptorSet material{};
    VkExtent2D viewport{}, scissor{};
    VkOffset2D viewport_offset{}, scissor_offset{};
    std::array<std::array<uint8_t,256>,5> constants{};
    bool operator==(const State& b) const { return pipeline==b.pipeline && vertices==b.vertices &&
        indices==b.indices && material==b.material && viewport.width==b.viewport.width &&
        viewport.height==b.viewport.height && scissor.width==b.scissor.width &&
        scissor.height==b.scissor.height && viewport_offset.x==b.viewport_offset.x &&
        viewport_offset.y==b.viewport_offset.y && scissor_offset.x==b.scissor_offset.x &&
        scissor_offset.y==b.scissor_offset.y && constants==b.constants; }
} current;
unsigned commands{};
unsigned vertex_binds{};
unsigned level_table_binds{};
VkBuffer previous_vertex{};
VkIndexType index_type{};
std::array<VkDrawIndexedIndirectCommand, 3> indirect_memory{};
std::vector<std::pair<uint32_t, uint8_t>> recorded_indices;
std::vector<uint32_t> recorded_instances;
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
void VKAPI_PTR pipeline(VkCommandBuffer,VkPipelineBindPoint,VkPipeline p) { current.pipeline=p; ++commands; }
void VKAPI_PTR viewport(VkCommandBuffer,uint32_t,uint32_t,const VkViewport* p) { current.viewport={uint32_t(p->width),uint32_t(p->height)}; current.viewport_offset={int32_t(p->x),int32_t(p->y)}; ++commands; }
void VKAPI_PTR scissor(VkCommandBuffer,uint32_t,uint32_t,const VkRect2D* p) { current.scissor=p->extent; current.scissor_offset=p->offset; ++commands; }
void VKAPI_PTR vertices(VkCommandBuffer,uint32_t,uint32_t count,const VkBuffer* p,const VkDeviceSize*)
{
    current.vertices = p[0];
    previous_vertex = count == 2 ? p[1] : VK_NULL_HANDLE;
    ++vertex_binds;
    ++commands;
}
void VKAPI_PTR indices(VkCommandBuffer,VkBuffer p,VkDeviceSize,VkIndexType type) {current.indices=p;index_type=type;++commands;}
void VKAPI_PTR descriptor(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t first,
    uint32_t count, const VkDescriptorSet* sets, uint32_t, const uint32_t*)
{
    if (first == 0)
        current.material = sets[0];
    else
    {
        assert(first == 1 && count == 2);
        ++level_table_binds;
    }
    ++commands;
}
void VKAPI_PTR push(VkCommandBuffer,VkPipelineLayout,VkShaderStageFlags flags,uint32_t offset,uint32_t size,const void* data) {
    for(unsigned stage=0;stage<current.constants.size();++stage) if(flags & (1u << stage))
        std::memcpy(current.constants[stage].data()+offset,data,size);
    ++commands;
}
}
int main() {
    ScenePassDispatch vk{}; vk.cmd_bind_pipeline=pipeline;vk.cmd_set_viewport=viewport;
    vk.cmd_set_scissor=scissor;vk.cmd_bind_vertex_buffers=vertices;vk.cmd_bind_index_buffer=indices;
    vk.cmd_bind_descriptor_sets=descriptor;vk.cmd_push_constants=push;
    FrameRecordingContext frame{h<VkCommandBuffer>(1),h<VkRenderPass>(2),h<VkFramebuffer>(3),{640,480}};
    std::vector<State> reference;
    unsigned baseline{};
    for(bool cached:{false,true}) {
        GeometryCommandCache cache;
        // Keep the same state across thousands of draws, then vary every input,
        // overlap stage-specific constants and restart a batch/command buffer.
        current={};commands=0;
        auto run=[&] {
            for(unsigned i=0;i<5000;++i) {
                auto f=frame;if(i>=4850)f.viewport_offset={8,16};if(i>=4900)f.extent={320,240};if(i>=4950)f.command_buffer=h<VkCommandBuffer>(9);
                if (i >= 4810 && i < 4840)
                    f.geometry_scissor = VkRect2D{{4, static_cast<int32_t>(i / 10)}, {256, 128}};
                cache.bind(vk,f,h<VkPipeline>(i/1250+10),h<VkPipelineLayout>(20+i/4800),
                    h<VkBuffer>(30+i/2000),h<VkBuffer>(40+i/3000),h<VkDescriptorSet>(50+i/100));
                float mvp[16]{};mvp[0]=float(i/500);
                float surface[12]{};surface[0]=float(i/100);
                float matrices[28]{};matrices[0]=1.f;
                cache.push(vk,f.command_buffer,h<VkPipelineLayout>(20+i/4800),VK_SHADER_STAGE_VERTEX_BIT,0,sizeof(mvp),mvp);
                cache.push(vk,f.command_buffer,h<VkPipelineLayout>(20+i/4800),VK_SHADER_STAGE_FRAGMENT_BIT,80,sizeof(surface),surface);
                cache.push(vk,f.command_buffer,h<VkPipelineLayout>(20+i/4800),VK_SHADER_STAGE_ALL_GRAPHICS,128,sizeof(matrices),matrices);
                if(cached) assert(current==reference[i]); else reference.push_back(current);
            }
        };
        if(cached) { GeometryCommandCache::Batch scope(cache);run(); } else run();
        if(cached) {
            std::cout<<"5000 draws: state commands "<<baseline<<" -> "<<commands<<" (identical draw states)\n";
            assert(commands<baseline/20);
            // Outside the scope state may have been changed by another renderer.
            const auto count=commands;
            cache.bind(vk,frame,h<VkPipeline>(10),h<VkPipelineLayout>(20),h<VkBuffer>(30),h<VkBuffer>(40),h<VkDescriptorSet>(50));
            assert(commands==count+6);
            GeometryCommandCache::Batch scope(cache);
            float value=1,other=2;
            cache.bind(vk,frame,h<VkPipeline>(10),h<VkPipelineLayout>(20),h<VkBuffer>(30),h<VkBuffer>(40),h<VkDescriptorSet>(50));
            cache.push(vk,frame.command_buffer,h<VkPipelineLayout>(20),VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,80,4,&value);
            cache.push(vk,frame.command_buffer,h<VkPipelineLayout>(20),VK_SHADER_STAGE_FRAGMENT_BIT,80,4,&other);
            cache.push(vk,frame.command_buffer,h<VkPipelineLayout>(20),VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,80,4,&value);
            assert(std::memcmp(current.constants[0].data()+80,&value,4)==0 &&
                std::memcmp(current.constants[4].data()+80,&value,4)==0);
            const std::array<uint8_t, 256> complete{};
            const auto layout = h<VkPipelineLayout>(20);
            cache.push(vk, frame.command_buffer, layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                0, sizeof(complete), complete.data());
            cache.push(vk, frame.command_buffer, layout, VK_SHADER_STAGE_GEOMETRY_BIT, 252, 4, &other);
            const auto before_restore = commands;
            cache.push(vk, frame.command_buffer, layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                0, sizeof(complete), complete.data());
            assert(commands == before_restore + 1);
            cache.push(vk, frame.command_buffer, layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                0, sizeof(complete), complete.data());
            assert(commands == before_restore + 1);
            for (const auto& stage : current.constants)
                assert(stage == complete);
        } else baseline=commands;
    }
    {
        GeometryCommandCache cache;
        const auto layout = h<VkPipelineLayout>(20);
        vk.cmd_draw_indexed = direct_draw;
        vk.cmd_draw_indexed_indirect = indirect_draw;
        vk.multi_draw_indirect = true;
        vk.draw_indirect_first_instance = true;
        vk.max_draw_indirect_count = 2;
        GeometryCommandCache::Batch scope(cache, {h<VkBuffer>(60), indirect_memory.data(), indirect_memory.size()});
        const auto bind = [&](uintptr_t material) {
            cache.bind(vk, frame, h<VkPipeline>(10), layout, h<VkBuffer>(30), h<VkBuffer>(40),
                h<VkDescriptorSet>(material));
        };
        const auto set_constant = [&](uint32_t value) {
            cache.push(vk, frame.command_buffer, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(value), &value);
        };
        const auto draw = [&](uint32_t first_index, uint32_t first_instance, bool batchable = true) {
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
        const std::vector<std::pair<uint32_t, uint8_t>> expected{
            {3, 1}, {6, 1}, {9, 2}, {12, 2}, {15, 2}, {18, 2}, {21, 2}};
        assert(indirect_calls == 1 && saved == 1 && recorded_indices == expected);
        assert((recorded_instances == std::vector<uint32_t>{14, 8, 6, 3, 2, 19, 0}));
    }
    GeometryCommandCache cache;
    GeometryCommandCache::Batch scope(cache);
    const auto layout = h<VkPipelineLayout>(20);
    const auto vertex = h<VkBuffer>(30);
    const auto index = h<VkBuffer>(40);
    const auto material = h<VkDescriptorSet>(50);
    const auto first_previous = h<VkBuffer>(60);
    const auto new_previous = h<VkBuffer>(61);
    const auto bind_motion = [&](VkBuffer previous) {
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
    cache.bind_buffers(vk, frame, h<VkPipeline>(10), layout, vertex,
        {index, VK_INDEX_TYPE_UINT16}, material, new_previous);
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

    const auto bindless_layout = h<VkPipelineLayout>(21);
    const auto incompatible_layout = h<VkPipelineLayout>(22);
    const auto records = h<VkDescriptorSet>(70);
    const auto textures = h<VkDescriptorSet>(71);
    const auto bindless = [&](const auto& recording) {
        cache.bind(vk, recording, rain, bindless_layout, vertex, index, VK_NULL_HANDLE);
        return cache.bind_level_materials(vk, recording.command_buffer, bindless_layout, layout, records, textures);
    };
    assert(bindless(frame) && level_table_binds == 1);
    cache.bind(vk, frame, rain, layout, vertex, index, material);
    assert(!bindless(frame) && level_table_binds == 1);
    auto clipped = frame;
    clipped.geometry_scissor = VkRect2D{{2, 4}, {320, 240}};
    assert(!bindless(clipped) && level_table_binds == 1);
    cache.bind(vk, clipped, rain, incompatible_layout, vertex, index, material);
    assert(bindless(clipped) && level_table_binds == 2);
    cache.invalidate();
    assert(bindless(clipped) && level_table_binds == 3);
    clipped.command_buffer = h<VkCommandBuffer>(9);
    assert(bindless(clipped) && level_table_binds == 4);
    cache.bind(vk, clipped, rain, layout, vertex, index, material);
    DrawUniformBinding stream{};
    stream.bind = [](const auto&, auto, auto set, const void*) { return set == 1; };
    assert(cache.bind_draw(&stream, clipped, layout, 1));
    assert(bindless(clipped) && level_table_binds == 5);
    assert(!bindless(clipped) && level_table_binds == 5);
}

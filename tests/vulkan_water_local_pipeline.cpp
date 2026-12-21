#include "src/Layers/xrRenderVK/VulkanSettings.h"
#include "xrCommon/xr_string.h"
#include "src/Layers/xrRenderVK/DeferredPass.h"
#include "src/Layers/xrRenderVK/WaterTargets.h"
#include "vulkan_mock_device.h"

#include <cassert>

using namespace xray::render::vulkan;

namespace
{
void VKAPI_PTR update_sets(VkDevice device, uint32_t write_count, const VkWriteDescriptorSet* writes, uint32_t copy_count, const VkCopyDescriptorSet* copies)
{
    for (uint32_t i = 0; i < write_count; ++i)
        if (writes[i].dstBinding == 3 && writes[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
        {
            assert(write_count == 4);
            // std140 scene, count, then two grid headers and 450 uvec4s per layer.
            static_assert(WATER_UNIFORM_RANGE == 112 + 16 + 2 * (16 + 450 * 16));
            assert(writes[i].pBufferInfo->range == WATER_UNIFORM_RANGE);
        }
    vk_mock::update(device, write_count, writes, copy_count, copies);
}
} // namespace

int main()
{
    DeferredPass pass;
    xr_string error;
    const auto shader = [](uintptr_t n)
    {
        return vk_mock::handle<VkShaderModule>(n);
    };
    auto dispatch = vk_mock::scene_dispatch();
    dispatch.update_descriptor_sets = update_sets;
    assert(pass.initialize(vk_mock::handle<VkDevice>(1), vk_mock::handle<VkRenderPass>(2), vk_mock::handle<VkRenderPass>(3), shader(4), shader(5), shader(6),
        shader(7), shader(8), shader(9), shader(10), dispatch, error, vk_mock::handle<VkRenderPass>(11), shader(12), shader(13), shader(14),
        vk_mock::handle<VkRenderPass>(15), shader(16), shader(17)));
    VkDescriptorSet material{}, local{};
    const VkImageView image = vk_mock::handle<VkImageView>(18);
    const VkSampler sampler = vk_mock::handle<VkSampler>(19);
    assert(pass.material(image, sampler, material, error));
    assert(pass.local_light_set(image, image, sampler, vk_mock::handle<VkBuffer>(20), 1024, 512, local, error, image));
    assert(pass.water_set(0, image, image, image, sampler, sampler, vk_mock::handle<VkBuffer>(20), error));
    VkDescriptorSet gbuffer{};
    assert(pass.gbuffer(image, image, image, image, sampler, gbuffer, error));
    const VkBuffer vertices = vk_mock::handle<VkBuffer>(21);
    const VkBuffer indices = vk_mock::handle<VkBuffer>(22);
    vk_mock::buffers[vertices] = 1024;
    vk_mock::buffers[indices] = 1024;
    float mvp[16]{};
    mvp[0] = mvp[5] = mvp[10] = mvp[15] = 1.f;
    FrameRecordingContext shadow{
        vk_mock::handle<VkCommandBuffer>(23), vk_mock::handle<VkRenderPass>(15), VK_NULL_HANDLE, { 512, 512 },
           0, 0
    };
    assert(pass.record_sun_shadow(shadow, vertices, indices, 6, mvp, material, true));
    FrameRecordingContext frame{
        shadow.command_buffer, vk_mock::handle<VkRenderPass>(3), VK_NULL_HANDLE, { 640, 480 },
           0, 0
    };
    assert(pass.record_local_light(frame, gbuffer, local,
        {
            {   0,   0 },
            { 640, 480 }
    }));
    FsrMaskSources masks;
    masks.begin(true, true);
    frame.fsr_mask_sources = &masks;
    assert(pass.record_water(frame, vertices, indices, 6, mvp, material, 0, 2.f));
    assert(vk_mock::draws == 2);
    assert(masks.surfaces().size() == 1 && masks.surfaces().back().constants[18] == 1.f);
    g_soft_water = 0;
    assert(pass.record_water(frame, vertices, indices, 6, mvp, material, 0, 2.f));
    assert(masks.surfaces().size() == 2 && masks.surfaces().back().constants[18] == 0.f);
    pass.release_water_sets();
    pass.release_gbuffer(gbuffer);
    pass.release_gbuffer(local);
    pass.release_gbuffer(material);
    pass.destroy();
    vk_mock::buffers.clear();
}

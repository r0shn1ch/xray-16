#pragma once

#include "xrEngine/Render.h"
#include "xrCommon/xr_string.h"
#include "Include/xrRender/UIShader.h"
#include "GameTextureFactory.h"
#include "VulkanVideoTexture.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <optional>

namespace xray::render::vulkan
{
class ScenePass;

// Game UI shader identity and its Vulkan sampled-image descriptor. The pass
// owns descriptor allocations; the texture factory owns the image.
class VulkanUIShader final : public IUIShader
{
public:
    VulkanUIShader(GameTextureFactory& textures, ScenePass& pass) : m_textures(&textures), m_pass(&pass) {}

    ~VulkanUIShader() override
    {
        destroy();
    }

    void Copy(IUIShader& source) override;
    void create(LPCSTR shader, LPCSTR texture = nullptr) override;

    bool inited() override
    {
        return m_descriptor != VK_NULL_HANDLE;
    }

    void destroy() override;
    bool operator==(const IUIShader& other) const override;
    bool GetBaseTextureResolution(Fvector2& size) override;
    xrImTextureData GetImGuiTextureId() override;

    VkDescriptorSet descriptor() const
    {
        return m_descriptor;
    }

    int blend_mode() const
    {
        return m_blend_mode;
    }

    int alpha_ref() const
    {
        return m_alpha_ref;
    }

    bool world_depth() const
    {
        return m_world_depth;
    }

    const xr_string& texture_name() const
    {
        return m_texture;
    }

    VkDescriptorSet current_descriptor(u32 time);

    xr_shared_ptr<VulkanVideoTexture> video() const
    {
        return m_video;
    }

private:
    void use_transparent_fallback();
    GameTextureFactory* m_textures{};
    ScenePass* m_pass{};
    xr_string m_shader, m_texture;
    xr_string m_fallback_error;
    std::optional<u64> m_static_asset_generation;
    VkDescriptorSet m_descriptor{};
    VkExtent2D m_extent{};
    int m_blend_mode{ 1 };
    int m_alpha_ref{};
    bool m_clamp{ true };
    bool m_world_depth{};
    xr_shared_ptr<VulkanVideoTexture> m_video;

    struct SequenceFrame
    {
        VkDescriptorSet descriptor;
        VkExtent2D extent;
    };

    xr_vector<SequenceFrame> m_sequence;
    u32 m_sequence_ms_per_frame{};
    bool m_sequence_cycled{};
};
} // namespace xray::render::vulkan

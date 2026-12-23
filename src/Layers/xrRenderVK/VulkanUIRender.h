#pragma once

#include "Include/xrRender/UIRender.h"
#include "xrCommon/xr_string.h"
#include "BufferResource.h"
#include "ScenePass.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <array>
#include <memory>
#include <functional>
struct ImDrawData;

namespace xray::render::vulkan
{
class VulkanUIShader;
class VulkanVideoTexture;

struct UiDescriptorLeases
{
    std::function<bool(VkDescriptorSet)> retain;
    std::function<void(VkDescriptorSet)> release;
};

// Accumulates engine UI primitives on the CPU and records Vulkan indexed
// draws when FrameContext reaches the swapchain render pass.
class VulkanUIRender final : public IUIRender
{
public:
    void configure(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch, const ScenePass& pass,
        UiDescriptorLeases leases = {});
    void setup_states();
    void reset_frame();
    bool record(const FrameRecordingContext& frame, xr_string& error, bool distortion = false, VkDescriptorSet scene = VK_NULL_HANDLE,
        VkDescriptorSet world_depth = VK_NULL_HANDLE, bool world_only = false);

    void set_distortion(bool enabled)
    {
        m_distortion = enabled;
    }

    bool has_distortion() const;
    void append_imgui(ImDrawData* data);

    VulkanUIShader* current_shader() const
    {
        return m_shader;
    }

    u32 draw_calls() const
    {
        return static_cast<u32>(m_batches.size());
    }

    u32 triangles() const
    {
        return static_cast<u32>(m_indices.size() / 3);
    }

    void CreateUIGeom() override;
    void DestroyUIGeom() override;
    void SetShader(IUIShader& shader) override;
    void SetTextureDescriptor(VkDescriptorSet descriptor);
    void SetGlow(VkDescriptorSet descriptor, bool world_depth);
    // Temporarily use a HUD projection for queued world-space UI such as
    // detector screens. The transform is consumed when FlushPrimitive runs.
    void set_world_view_projection(const Fmatrix* projection);
    void SetAlphaRef(int aref) override;
    void SetScissor(Irect* rect = nullptr) override;
    void PushPoint(float x, float y, float z, u32 color, float u, float v) override;
    void StartPrimitive(u32 max_vertices, ePrimitiveType type, ePointType point_type) override;
    void FlushPrimitive() override;
    LPCSTR UpdateShaderName(LPCSTR texture, LPCSTR shader) override;
    void CacheSetXformWorld(const Fmatrix& matrix) override;
    void CacheSetCullMode(CullMode mode) override;

private:
    struct Batch
    {
        u32 first_index{}, count{};
        VkDescriptorSet texture{};
        xr_shared_ptr<VulkanVideoTexture> video;
        VkRect2D scissor{};
        bool has_scissor{};
        float alpha_ref{};
        int blend_mode{ 1 };
        bool distortion{};
        bool world_depth{};
    };

    struct FrameBuffers
    {
        BufferResource vertices, indices;
        u64 revision{};
    };

    bool ensure(BufferResource& buffer, VkDeviceSize bytes, VkBufferUsageFlags usage, xr_string& error);
    void add_line(u32 a, u32 b);
    void add_triangle(u32 a, u32 b, u32 c);

    VkDevice m_device{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    BufferResourceDispatch m_dispatch{};
    const ScenePass* m_pass{};
    UiDescriptorLeases m_leases;
    std::array<FrameBuffers, FrameContext::FRAMES_IN_FLIGHT> m_frames{};
    xr_vector<UiVertex> m_vertices;
    xr_vector<Fvector> m_world_positions;
    xr_vector<u8> m_visible;
    xr_vector<u32> m_indices;
    xr_vector<Batch> m_batches;
    u64 m_revision{};
    VkDescriptorSet m_texture{};
    VulkanUIShader* m_shader{};
    VkRect2D m_scissor{};
    bool m_has_scissor{};
    ePrimitiveType m_primitive{ ptNone };
    ePointType m_point_type{ pttNone };
    u32 m_first_vertex{}, m_limit{};
    int m_alpha_ref{};
    int m_blend_mode{ 1 };
    bool m_world_depth_override{};
    bool m_distortion{};
    int m_material_alpha_ref{};
    CullMode m_cull{ cmNONE };
    Fmatrix m_world{};
    Fmatrix m_world_view_projection{};
    bool m_has_world_view_projection{};
};
} // namespace xray::render::vulkan

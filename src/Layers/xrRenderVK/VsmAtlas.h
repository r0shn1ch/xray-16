#pragma once
#include "FrameContext.h"
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// One persistent physical depth atlas. Caller owns queue/fence synchronization:
// atlas sampling and page writes must not overlap. initialize_layout() must be
// submitted and completed before mark_initialized() and the first page pass.
class VsmAtlas
{
public:
    ~VsmAtlas()
    {
        destroy();
    }

    VsmAtlas() = default;
    VsmAtlas(const VsmAtlas&) = delete;
    VsmAtlas& operator=(const VsmAtlas&) = delete;
    bool initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, VkFormat format, uint32_t page_size, uint32_t columns,
        uint32_t rows, const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch, xr_string& error,
        bool allow_readback = false, FrameImagePool* image_pool = nullptr);
    bool initialize_layout(VkCommandBuffer command, xr_string& error) const;

    void mark_initialized()
    {
        m_initialized = true;
    }

    void sync_compute_reads(VkCommandBuffer command, bool before_pages) const;
    bool begin_page(const FrameRecordingContext& frame, uint32_t slot, FrameRecordingContext& page_frame, xr_string& error) const;
    void end_page(VkCommandBuffer command) const;
    void destroy();

    VkImage image() const
    {
        return m_image;
    }

    VkImageView view() const
    {
        return m_view;
    }

    VkSampler sampler() const
    {
        return m_sampler;
    }

    VkRenderPass render_pass() const
    {
        return m_pass;
    }

    VkExtent2D extent() const
    {
        return m_extent;
    }

    uint32_t page_size() const
    {
        return m_page_size;
    }

    uint32_t columns() const
    {
        return m_columns;
    }

    uint32_t rows() const
    {
        return m_rows;
    }

    uint64_t page_count() const
    {
        return uint64_t(m_columns) * m_rows;
    }

private:
    VkDevice m_device{};
    FrameDispatch m_vk{};
    VkImage m_image{};
    VkDeviceMemory m_memory{};
    FrameImagePool* m_image_pool{};
    VkImageView m_view{};
    VkFramebuffer m_framebuffer{};
    VkRenderPass m_pass{};
    VkSampler m_sampler{};
    VkExtent2D m_extent{};
    uint32_t m_page_size{}, m_columns{}, m_rows{};
    bool m_initialized{};
    PFN_vkDestroySampler m_destroy_sampler{};
    PFN_vkCmdClearDepthStencilImage m_clear_depth{};
};
} // namespace xray::render::vulkan

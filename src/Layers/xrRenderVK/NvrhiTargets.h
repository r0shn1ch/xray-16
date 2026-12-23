#pragma once
#include "xrCommon/xr_smart_pointers.h"
#include <memory>
#include <nvrhi/nvrhi.h>
#include <vulkan/vulkan.h>

namespace xray::render::vulkan::rhi_commands
{
class TargetStore;

// Frame dispatch copies share the same device-local resources. The frame
// graph retires framebuffers before recycling their borrowed attachment views.
class Targets
{
public:
    void initialize(nvrhi::IDevice*);
    VkResult create(PFN_vkCreateRenderPass, VkDevice, const VkRenderPassCreateInfo&, VkRenderPass*) const;
    VkResult create(PFN_vkCreateRenderPass2, VkDevice, const VkRenderPassCreateInfo2&, VkRenderPass*) const;
    VkResult create(PFN_vkCreateFramebuffer, VkDevice, const VkFramebufferCreateInfo&, VkFramebuffer*) const;
    void destroy(PFN_vkDestroyRenderPass, VkDevice, VkRenderPass) const;
    void destroyFramebuffer(PFN_vkDestroyFramebuffer, VkDevice, VkFramebuffer) const;
    nvrhi::IFramebuffer* framebuffer(VkFramebuffer) const;
    nvrhi::IResource* pass(VkRenderPass) const;
    size_t framebufferCount() const;
    size_t passCount() const;

private:
    xr_shared_ptr<TargetStore> m_store;
};
} // namespace xray::render::vulkan::rhi_commands

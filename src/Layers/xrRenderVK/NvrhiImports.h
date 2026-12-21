#pragma once
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <memory>
#include <vulkan-backend.h>
#include "NvrhiSubpass.h"

namespace xray::render::vulkan::rhi_commands
{
namespace nv = nvrhi::vulkan;

nvrhi::Format attachmentFormat(VkFormat format);

// Native subpasses, descriptor arrays and shared allocation pools are
// owned by the frame graph. Retain the import context until NVRHI retires
// each submitted reference, including those from discarded swapchains.
struct Imports
{
    explicit Imports(nvrhi::IDevice& d)
        : context(VkInstance(d.getNativeObject(nvrhi::ObjectTypes::VK_Instance).pointer),
              VkPhysicalDevice(d.getNativeObject(nvrhi::ObjectTypes::VK_PhysicalDevice).pointer),
              VkDevice(d.getNativeObject(nvrhi::ObjectTypes::VK_Device).pointer)),
          allocator(context)
    {}

    nv::VulkanContext context;
    nv::VulkanAllocator allocator;
};

// Build an NVRHI layout while preserving Vulkan's per-binding stage masks,
// sparse descriptor arrays, subpass inputs and combined samplers.
nvrhi::BindingLayoutHandle createShaderLayout(nvrhi::IDevice& device, const xr_shared_ptr<Imports>& imports, const VkDescriptorSetLayoutCreateInfo& info,
    uint32_t pushBytes, bool readOnlyBuffers);

bool allocateBindingPage(const xr_shared_ptr<Imports>& imports, nvrhi::IBindingLayout* layout, xr_vector<VkDescriptorSet>& slots,
    xr_vector<nvrhi::BindingSetHandle>& handles, bool recyclable);

struct Lifetime
{
    xr_shared_ptr<Imports> owner;
};
} // namespace xray::render::vulkan::rhi_commands

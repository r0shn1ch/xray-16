#include "NvrhiTargets.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_allocator.h"
#if defined(XRAY_HAS_NVRHI_VULKAN)
#    include "NvrhiImports.h"
#endif

namespace xray::render::vulkan::rhi_commands
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
nvrhi::Format attachmentFormat(VkFormat format)
{
    for (uint32_t i = 1; i < uint32_t(nvrhi::Format::COUNT); ++i)
        if (nv::convertFormat(nvrhi::Format(i)) == format)
            return nvrhi::Format(i);
    return nvrhi::Format::UNKNOWN;
}

namespace
{
struct Pass final : nvrhi::RefCounter<nvrhi::IResource>
{
    vk::Device device;
    VkRenderPass handle{};
    nvrhi::FramebufferInfo first;

    ~Pass() override
    {
        if (handle)
            device.destroyRenderPass(handle);
    }

    nvrhi::Object getNativeObject(nvrhi::ObjectType type) override
    {
        return type == nvrhi::ObjectTypes::VK_RenderPass ? nvrhi::Object(uint64_t(handle)) : nvrhi::Object(nullptr);
    }

    template <class Info>
    void describe(const Info& info)
    {
        // Pipeline creation for later subpasses uses its own attachment list.
        const auto& subpass = info.pSubpasses[0];
        const auto format = [&](uint32_t index)
        {
            if (index == VK_ATTACHMENT_UNUSED)
                return nvrhi::Format::UNKNOWN;
            const auto& attachment = info.pAttachments[index];
            first.sampleCount = uint32_t(attachment.samples);
            return attachmentFormat(attachment.format);
        };
        for (uint32_t i = 0; i < subpass.colorAttachmentCount; ++i)
            first.addColorFormat(format(subpass.pColorAttachments[i].attachment));
        if (subpass.pDepthStencilAttachment)
            first.setDepthFormat(format(subpass.pDepthStencilAttachment->attachment));
    }
};

struct Target final : nv::Framebuffer
{
    vk::Device device;
    vk::Framebuffer handle;
    VkRenderPass pass{};

    ~Target() override
    {
        if (handle)
            device.destroyFramebuffer(handle);
    }

    nvrhi::Object getNativeObject(nvrhi::ObjectType type) override
    {
        if (type == nvrhi::ObjectTypes::VK_Framebuffer)
            return nvrhi::Object(uint64_t(VkFramebuffer(handle)));
        if (type == nvrhi::ObjectTypes::VK_RenderPass)
            return nvrhi::Object(uint64_t(pass));
        return nullptr;
    }
};
} // namespace

class TargetStore
{
public:
    explicit TargetStore(nvrhi::IDevice& owner) : device(VkDevice(owner.getNativeObject(nvrhi::ObjectTypes::VK_Device).pointer)) {}

    vk::Device device;
    xr_unordered_map<VkRenderPass, nvrhi::ResourceHandle> passes;
    xr_unordered_map<VkFramebuffer, nvrhi::FramebufferHandle> frames;

    template <class Info, class Create>
    VkResult makePass(VkDevice native, const Info& info, VkRenderPass* out, Create create)
    {
        if (native != VkDevice(device) || !info.subpassCount || !info.pSubpasses || info.pSubpasses[0].colorAttachmentCount > nvrhi::c_MaxRenderTargets)
            return VK_ERROR_INITIALIZATION_FAILED;
        auto* pass = new Pass;
        auto owner = nvrhi::ResourceHandle::Create(pass);
        pass->device = device;
        VkRenderPass handle{};
        const auto result = create(&handle);
        if (result != VK_SUCCESS)
            return result;
        pass->handle = handle;
        pass->describe(info);
        passes.emplace(handle, std::move(owner));
        *out = handle;
        return VK_SUCCESS;
    }
};
#endif

void Targets::initialize(nvrhi::IDevice* device)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    store_ = device ? std::allocate_shared<TargetStore>(xr_allocator<TargetStore>{}, *device) : nullptr;
#endif
}

VkResult Targets::create(PFN_vkCreateRenderPass fallback, VkDevice device, const VkRenderPassCreateInfo& info, VkRenderPass* out) const
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (store_)
        return store_->makePass(device, info, out,
            [&](VkRenderPass* result)
            {
                const vk::RenderPassCreateInfo desc(info);
                vk::RenderPass pass;
                auto status = store_->device.createRenderPass(&desc, nullptr, &pass);
                if (status == vk::Result::eSuccess)
                    *result = pass;
                return VkResult(status);
            });
#endif
    return fallback(device, &info, nullptr, out);
}

VkResult Targets::create(PFN_vkCreateRenderPass2 createPass2, VkDevice device, const VkRenderPassCreateInfo2& info, VkRenderPass* out) const
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    // The device negotiation chooses the core or KHR entry point.
    if (store_)
        return store_->makePass(device, info, out,
            [&](VkRenderPass* result)
            {
                return createPass2(device, &info, nullptr, result);
            });
#endif
    return createPass2(device, &info, nullptr, out);
}

VkResult Targets::create(PFN_vkCreateFramebuffer fallback, VkDevice device, const VkFramebufferCreateInfo& info, VkFramebuffer* out) const
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (store_)
    {
        if (device != VkDevice(store_->device))
            return VK_ERROR_INITIALIZATION_FAILED;
        auto* target = new Target;
        auto owner = nvrhi::FramebufferHandle::Create(target);
        target->device = store_->device;
        target->pass = info.renderPass;
        if (auto* parent = pass(info.renderPass))
        {
            target->resources.push_back(parent);
            static_cast<nvrhi::FramebufferInfo&>(target->framebufferInfo) = static_cast<Pass*>(parent)->first;
        }
        target->framebufferInfo.setWidth(info.width).setHeight(info.height).setArraySize(info.layers);
        const vk::FramebufferCreateInfo desc(info);
        vk::Framebuffer handle;
        const auto status = store_->device.createFramebuffer(&desc, nullptr, &handle);
        if (status != vk::Result::eSuccess)
            return VkResult(status);
        target->handle = handle;
        store_->frames.emplace(VkFramebuffer(handle), std::move(owner));
        *out = handle;
        return VK_SUCCESS;
    }
#endif
    return fallback(device, &info, nullptr, out);
}

void Targets::destroy(PFN_vkDestroyRenderPass fallback, VkDevice device, VkRenderPass handle) const
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (store_ && store_->passes.erase(handle))
        return;
#endif
    fallback(device, handle, nullptr);
}

void Targets::destroyFramebuffer(PFN_vkDestroyFramebuffer fallback, VkDevice device, VkFramebuffer handle) const
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (store_ && store_->frames.erase(handle))
        return;
#endif
    fallback(device, handle, nullptr);
}

nvrhi::IFramebuffer* Targets::framebuffer(VkFramebuffer handle) const
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (store_)
    {
        const auto it = store_->frames.find(handle);
        if (it != store_->frames.end())
            return it->second.Get();
    }
#endif
    return nullptr;
}

nvrhi::IResource* Targets::pass(VkRenderPass handle) const
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (store_)
    {
        const auto it = store_->passes.find(handle);
        if (it != store_->passes.end())
            return it->second.Get();
    }
#endif
    return nullptr;
}

size_t Targets::framebufferCount() const
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (store_)
        return store_->frames.size();
#endif
    return 0;
}

size_t Targets::passCount() const
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (store_)
        return store_->passes.size();
#endif
    return 0;
}
} // namespace xray::render::vulkan::rhi_commands

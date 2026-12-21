// Included at the start of the pinned Vulkan Device::createTexture.
// The backend owns both handles. The pool supplies its checked allocation
// policy and can reclaim idle allocations before retrying under pressure.
const auto* request = FrameTextureRequest::s_current;
if (request && &request->desc == &desc)
{
    struct FrameTexture final : Texture
    {
        using Texture::Texture;
        std::vector<uint32_t> families;
    };
    auto* frame = new FrameTexture(m_Context, m_Allocator);
    auto owner = TextureHandle::Create(frame);
    fillTextureInfo(frame, desc);
    const auto& info = request->info;
    frame->imageInfo.usage = vk::ImageUsageFlags(info.usage);
    if (info.sharingMode == VK_SHARING_MODE_CONCURRENT)
    {
        frame->families.assign(info.pQueueFamilyIndices, info.pQueueFamilyIndices + info.queueFamilyIndexCount);
        frame->imageInfo.setSharingMode(vk::SharingMode::eConcurrent).setQueueFamilyIndices(frame->families);
    }
    vk::Image image;
    const auto result = m_Context.device.createImage(&frame->imageInfo, m_Context.allocationCallbacks, &image);
    if (result != vk::Result::eSuccess) return nullptr;

    frame->image = image;
    VkDeviceMemory memory{};
    if (!request->allocate(frame->image, reinterpret_cast<const VkAllocationCallbacks*>(m_Context.allocationCallbacks), memory))
        return nullptr;
    frame->memory = memory;
    m_Context.nameVKObject(frame->image, vk::ObjectType::eImage, vk::DebugReportObjectTypeEXT::eImage, desc.debugName.c_str());
    return owner;
}

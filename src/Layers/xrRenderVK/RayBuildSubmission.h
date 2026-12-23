#pragma once
#include "BufferUpload.h"
#include "xrCommon/xr_to_string.h"
#include "UploadCommands.h"

namespace xray::render::vulkan
{
// Each build has to retire before its scratch allocation can be reused.
template <class Record>
bool submit_ray_build(VkDevice device, VkQueue queue, VkCommandPool pool, const BufferUploadDispatch& upload, Record&& record, xr_string& error)
{
    UploadCommands commands;
    VkCommandBuffer command{};

    struct Build
    {
        VkDevice device;
        VkCommandPool pool;
        const BufferUploadDispatch& upload;
        VkCommandBuffer owned{};
        VkFence fence{};
        uint64_t serial{};

        ~Build()
        {
            if (fence)
                upload.destroy_fence(device, fence, nullptr);
            if (owned)
                upload.free_command_buffers(device, pool, 1, &owned);
        }
    } build{ device, pool, upload };

    if (!commands.begin(device, queue, pool, upload, build.owned, command))
    {
        error = "ray build command begin failed";
        return false;
    }
    if (!record(command))
    {
        if (error.empty())
            error = "ray build recording failed";
        return false;
    }
    if (commands.end(upload, command) != VK_SUCCESS)
    {
        error = "ray build command end failed";
        return false;
    }
    VkFenceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (!commands.list() && upload.create_fence(device, &info, nullptr, &build.fence) != VK_SUCCESS)
    {
        error = "ray build fence creation failed";
        return false;
    }
    const auto submitted = commands.submit(queue, upload, command, build.fence, build.serial);
    if (submitted != VK_SUCCESS)
    {
        error = "ray build submission failed: " + xr_to_string(submitted);
        return false;
    }
    const auto result = wait_upload(device, upload, build);
    if (result != VK_SUCCESS)
    {
        if (result != VK_ERROR_DEVICE_LOST)
            wait_upload(device, upload, build);
        error = "ray build did not complete: " + xr_to_string(result);
        return false;
    }
    error.clear();
    return true;
}
} // namespace xray::render::vulkan

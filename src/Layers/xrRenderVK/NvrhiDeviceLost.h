#pragma once
#include <stdexcept>

namespace xray::render::vulkan
{
// Transport the NVRHI Vulkan submission failure through IMessageCallback.
// A failed submission cannot be waited on by its timeline serial.
class NvrhiDeviceLost final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
} // namespace xray::render::vulkan

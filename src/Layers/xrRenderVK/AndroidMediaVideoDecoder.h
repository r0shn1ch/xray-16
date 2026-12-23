#pragma once

#if defined(ANDROID)

#    include "xrCommon/xr_smart_pointers.h"
#include "xrCommon/xr_string.h"
#    include "xrCommon/xr_vector.h"
#    include <cstdint>
#    include <memory>
#    include <string>

namespace xray::render::vulkan
{
class AndroidMediaVideoDecoder
{
public:
    AndroidMediaVideoDecoder();
    ~AndroidMediaVideoDecoder();

    AndroidMediaVideoDecoder(const AndroidMediaVideoDecoder&) = delete;
    AndroidMediaVideoDecoder& operator=(const AndroidMediaVideoDecoder&) = delete;

    bool load(pcstr path, uint32_t& width, uint32_t& height, xr_string& error);
    void play(bool looped, uint32_t time);
    void stop();
    bool playing() const;
    bool update(uint32_t time, xr_vector<uint32_t>& pixels);

private:
    struct Impl;
    xr_unique_ptr<Impl> m_impl;
};
} // namespace xray::render::vulkan

#endif // ANDROID

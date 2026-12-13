#pragma once

#include <cstdint>

namespace xray::render::vulkan
{
// Coverage belongs to the final scene view, never to the reflection camera
// or presentation UI. The source list is a per-frame filter, not coverage.
enum class FsrMaskSource : uint8_t
{
    Opaque, Particle, Distortion, Water, Glass, Presentation
};

class FsrMaskSources
{
public:
    void begin(bool enabled)
    {
        collecting_ = enabled;
        sources_ = 0;
    }

    void include(FsrMaskSource source)
    {
        if (collecting_ && source != FsrMaskSource::Opaque && source != FsrMaskSource::Presentation)
            sources_ |= bit(source);
    }

    void seal() { collecting_ = false; }
    bool contains(FsrMaskSource source) const { return (sources_ & bit(source)) != 0; }
    bool reactive() const { return contains(FsrMaskSource::Particle) || contains(FsrMaskSource::Distortion); }
    bool composition() const { return contains(FsrMaskSource::Water) || contains(FsrMaskSource::Glass); }

private:
    static constexpr uint32_t bit(FsrMaskSource source) { return 1u << static_cast<unsigned>(source); }
    uint32_t sources_{};
    bool collecting_{};
};
}

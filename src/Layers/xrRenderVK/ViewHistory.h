#pragma once

#include <array>
#include <cstdint>
#include <vulkan/vulkan.h>

namespace xray::render::vulkan
{
struct ViewHistoryKey
{
    const void* view{};
    uint64_t surface{};
    VkExtent2D scene{}, output{};
    VkFormat color{}, depth{}, motion{};
    // Engine projection before temporal sampling offsets. View transforms
    // change on every camera move and are handled by motion reprojection.
    std::array<float, 16> projection{};

    bool operator==(const ViewHistoryKey& other) const
    {
        return view == other.view &&
            surface == other.surface &&
            scene.width == other.scene.width &&
            scene.height == other.scene.height &&
            output.width == other.output.width &&
            output.height == other.output.height &&
            color == other.color &&
            depth == other.depth &&
            motion == other.motion &&
            projection == other.projection;
    }
};

enum class HistorySource : uint8_t
{
    Camera,
    Objects,
    HiZ,
    MotionMask,
    Taa,
    Fsr,
    Exposure,
    Indirect,
    Reservoir,
    Count
};

class ViewHistory
{
public:
    bool begin(const ViewHistoryKey& key, bool camera_cut)
    {
        if (generation_ && key_ == key && !camera_cut)
            return false;
        key_ = key;
        ++generation_;
        writes_ = {};
        return true;
    }

    // A paused overlay may keep the last submitted transforms, never the
    // temporal color of the overlay. Loading and surface changes end the view.
    bool retain_scene(const ViewHistoryKey& key, bool paused, bool cleared) const
    {
        return paused && !cleared && key_.view == key.view && key_.surface == key.surface && written(HistorySource::Camera) != 0;
    }

    bool begin_indirect(uint64_t revision, VkDeviceAddress scene, uint64_t previous, bool temporal)
    {
        const bool reuse = previous &&
            scene &&
            scene == ray_scene_ &&
            revision == geometry_ &&
            written(HistorySource::Reservoir) == previous &&
            (!temporal || written(HistorySource::Indirect) == previous);
        ray_scene_ = scene;
        geometry_ = revision;
        if (!reuse)
        {
            publish(HistorySource::Indirect, 0);
            publish(HistorySource::Reservoir, 0);
        }
        return reuse;
    }

    bool hiz_matches(uint64_t previous) const
    {
        return previous && written(HistorySource::Camera) == previous && written(HistorySource::MotionMask) == previous && written(HistorySource::HiZ) == previous;
    }

    void invalidate()
    {
        writes_ = {};
    }

    uint64_t generation() const
    {
        return generation_;
    }

    uint64_t written(HistorySource source) const
    {
        return writes_[static_cast<unsigned>(source)];
    }

    void publish(HistorySource source, uint64_t submission)
    {
        writes_[static_cast<unsigned>(source)] = submission;
    }

private:
    ViewHistoryKey key_{};
    uint64_t generation_{};
    uint64_t geometry_{};
    VkDeviceAddress ray_scene_{};
    std::array<uint64_t, static_cast<unsigned>(HistorySource::Count)> writes_{};
};
} // namespace xray::render::vulkan

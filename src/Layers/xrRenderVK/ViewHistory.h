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
        if (m_generation && m_key == key && !camera_cut)
            return false;
        m_key = key;
        ++m_generation;
        m_writes = {};
        return true;
    }

    // A paused overlay may keep the last submitted transforms, never the
    // temporal color of the overlay. Loading and surface changes end the view.
    bool retain_scene(const ViewHistoryKey& key, bool paused, bool cleared) const
    {
        return paused && !cleared && m_key.view == key.view && m_key.surface == key.surface && written(HistorySource::Camera) != 0;
    }

    bool begin_indirect(uint64_t revision, VkDeviceAddress scene, uint64_t previous, bool temporal)
    {
        const bool reuse = previous &&
            scene &&
            scene == m_ray_scene &&
            revision == m_geometry &&
            written(HistorySource::Reservoir) == previous &&
            (!temporal || written(HistorySource::Indirect) == previous);
        m_ray_scene = scene;
        m_geometry = revision;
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
        m_writes = {};
    }

    uint64_t generation() const
    {
        return m_generation;
    }

    uint64_t written(HistorySource source) const
    {
        return m_writes[static_cast<unsigned>(source)];
    }

    void publish(HistorySource source, uint64_t submission)
    {
        m_writes[static_cast<unsigned>(source)] = submission;
    }

private:
    ViewHistoryKey m_key{};
    uint64_t m_generation{};
    uint64_t m_geometry{};
    VkDeviceAddress m_ray_scene{};
    std::array<uint64_t, static_cast<unsigned>(HistorySource::Count)> m_writes{};
};
} // namespace xray::render::vulkan

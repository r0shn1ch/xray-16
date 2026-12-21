#include "src/Layers/xrRenderVK/ObjectMotionHistory.h"
#include "src/Layers/xrRenderVK/ModelRayKey.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include <cassert>
#include <limits>

using xray::render::vulkan::ObjectMotionHistory;

int main()
{
    {
        using xray::render::vulkan::ModelRayKey;
        int model{}, skeleton{}, geometry{}, other{};
        ModelRayKey key{ &model, &skeleton, &geometry, 1, 0, xr_vector<float>(16, 0.f) };
        xr_unordered_map<ModelRayKey, unsigned, ModelRayKey::Hash> prepared;
        prepared.emplace(key, 1);
        auto copy = key;
        assert(prepared.at(copy) == 1);
        copy.pose[12] = .25f;
        assert(!prepared.count(copy));
        copy = key;
        copy.slot = 1;
        assert(!prepared.count(copy));
        copy = key;
        copy.geometry = &other;
        assert(!prepared.count(copy));
        copy = key;
        copy.skeleton = &other;
        assert(!prepared.count(copy));
        copy = key;
        copy.model = &other;
        assert(!prepared.count(copy));

        struct Batch
        {
            int transform{};
            xr_vector<int> geometries;
        };

        xray::render::vulkan::ModelRayRecording recording;
        xr_vector<Batch> batches;
        xr_vector<int> matrices;
        bool refit = false;
        unsigned calls = 0;
        const auto build = [&](Batch& batch, xr_vector<int>& material, bool& updated)
        {
            batch.geometries.push_back(++calls);
            material = { 3, 5 };
            updated = true;
            return true;
        };
        for (int world : { 10, 20, 30 })
        {
            copy = key;
            assert(recording.append(copy, world, batches, matrices, refit, build));
            assert(batches.back().transform == world && batches.back().geometries[0] == 1);
        }
        assert(calls == 1 && refit && batches.size() == 3 && matrices == xr_vector<int>({ 3, 5, 3, 5, 3, 5 }));
        copy = key;
        copy.pose[0] = 2.f;
        assert(recording.append(copy, 40, batches, matrices, refit, build));
        assert(calls == 2 && batches.back().geometries[0] == 2);
        copy = key;
        copy.slot = 1;
        assert(recording.append(copy, 50, batches, matrices, refit, build));
        assert(calls == 3 && batches.back().geometries[0] == 3);
    }
    ObjectMotionHistory history;
    using Kind = ObjectMotionHistory::Kind;
    using Matrix = ObjectMotionHistory::Matrix;
    const auto* instance = reinterpret_cast<const void*>(uintptr_t{ 0x100 });
    const auto* other_instance = reinterpret_cast<const void*>(uintptr_t{ 0x200 });
    const auto* model = reinterpret_cast<const void*>(uintptr_t{ 0x300 });
    const ObjectMotionHistory::Key first{ Kind::Model, instance, model, 0 };
    const ObjectMotionHistory::Key second{ Kind::Model, other_instance, model, 0 };
    const ObjectMotionHistory::Key level{ Kind::LevelVisual, instance, nullptr, 7 };
    Matrix a{}, b{}, c{}, previous{};
    a[0] = 1.f;
    b[0] = 2.f;
    c[0] = 3.f;

    bool moved = true;
    history.begin_frame();
    assert(!history.stage(first, a, previous, &a, &moved) && !moved);
    assert(!history.stage(second, b, previous));
    history.commit_frame();

    history.begin_frame();
    assert(history.stage(first, b, previous, &a, &moved) && previous == a && !moved);
    assert(history.stage(first, c, previous, &b, &moved) && previous == a && moved);
    assert(history.stage(second, c, previous) && previous == b);
    assert(!history.stage(level, a, previous));
    history.discard_frame();
    // A rejected submission must not become temporal history.
    history.begin_frame();
    assert(history.stage(first, b, previous, &b, &moved) && previous == a && moved);
    history.commit_frame();

    history.begin_frame();
    assert(history.stage(first, c, previous, &b, &moved) && previous == b && !moved);
    assert(!history.stage(second, c, previous));
    assert(!history.stage({ Kind::Model, nullptr, model, 0 }, c, previous));
    Matrix invalid = c;
    invalid[4] = std::numeric_limits<float>::quiet_NaN();
    assert(!history.stage(level, invalid, previous));
    history.forget_instance(instance);
    assert(!history.stage(first, c, previous));
    history.commit_frame();

    history.reset();
    history.begin_frame();
    assert(!history.stage(first, a, previous));
}

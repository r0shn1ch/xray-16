#include "src/Layers/xrRenderVK/MotionPlayback.h"
#include "xrCommon/xr_vector.h"

#include <cassert>
#include <cmath>

using namespace xray::render::vulkan;

int main()
{
    auto slots = std::make_shared<xr_vector<MotionSlot>>();
    auto& slot = slots->emplace_back();
    slot.partition_names = { "all" };
    slot.partitions = {
        { 0, 1 }
    };
    MotionDefinition def;
    def.name = "idle";
    def.bone_or_part = 0;
    def.motion = 0;
    def.parameters = { 1.f, 1.f, 10.f, 10.f };
    slot.definitions.push_back(def);
    auto& clip = slot.clips.emplace_back();
    clip.name = "idle";
    clip.frames = 2;
    clip.bones.resize(2);
    for (auto& bone : clip.bones)
    {
        bone.flags = 3;
        bone.rotations.push_back({ 0, 0, 0, 32767 });
        bone.translation_size = { 0.01f, 0.f, 0.f };
        bone.translations8 = { { { 0, 0, 0 } }, { { 100, 0, 0 } } };
    }
    MotionPlayback first(slots), second(slots);
    MotionPlayback::Handle id;
    assert(first.find("idle", false, id) && id.slot == 0 && id.definition == 0);
    assert(first.play(id, false) && second.play(id, false));
    first.advance(1.f / 30.f);
    second.advance(0.01f);
    MotionKey a, b;
    assert(first.sample(0, a) && second.sample(0, b));
    assert(a.translation[0] > b.translation[0]);
    assert(std::abs(a.rotation[3] - 1.f) < 0.001f);
    assert(!first.sample(2, a));
    first.stop_cycles();
    first.advance(0.2f);
    assert(first.active_count() == 0 && second.active_count() == 1);
    def.name = "hit";
    def.flags = 1;
    def.bone_or_part = 1;
    def.parameters = { 1.f, 1.f, 10.f, 10.f };
    slot.definitions.push_back(def);
    assert(second.find("hit", true, id));
    int finished = 0;
    assert(second.play(id, true, true, 1.f,
        [&]
        {
            ++finished;
        }));
    second.advance(1.f);
    assert(finished == 1);
    second.advance(1.f);
    assert(finished == 1);
    assert(!sample_motion_key(clip, 3, 0.f, a));
    slot.partitions = { { 0 }, { 1 } };
    MotionPlayback overridden(slots);
    MotionPlayback::Handle cycle{ 0, 0 };
    MotionPlayback one_shot(slots);
    int cycle_completed = 0;
    assert(one_shot.play(
        cycle, false, false, 1.f,
        [&]
        {
            ++cycle_completed;
        },
        -1.f, -1.f, -1.f, true));
    one_shot.advance(0.1f);
    for (int step = 0; step < 20; ++step)
        one_shot.advance(0.005f);
    assert(cycle_completed == 1 && one_shot.active_count() == 1);
    assert(one_shot.sample(0, a) && std::abs(a.translation[0] - 1.f) < 0.001f);
    one_shot.stop_cycles();
    one_shot.advance(0.2f);
    assert(one_shot.active_count() == 0);
    assert(overridden.play(cycle, false, false, 1.f, {}, -1.f, -1.f, -1.f, false, 0, 1));
    overridden.advance(1.f / 30.f);
    assert(!overridden.sample(0, a) && overridden.sample(1, b));
    overridden.stop_cycles(1);
    overridden.advance(0.2f);
    assert(overridden.active_count() == 0);
    // Replacing a mixed cycle must retire the old one. This previously kept
    // every cycle alive until the animation pool was full in long sessions.
    MotionPlayback controlled(slots);
    int track{}, copied_track{};
    assert(controlled.play(cycle, false, false, 1.f, {}, -1.f, -1.f, -1.f, true, 0, 0, &track));
    controlled.sync_track(&track, 1.f / 30.f, 1.f);
    controlled.advance(0.5f);
    assert(controlled.sample(0, a) && std::abs(a.translation[0] - 1.f) < 0.001f);
    auto copied = controlled;
    copied.rebind_track(&track, &copied_track);
    copied.sync_track(&copied_track, 0.f, 1.f);
    assert(copied.sample(0, a) && std::abs(a.translation[0]) < 0.001f);
    assert(controlled.sample(0, a) && std::abs(a.translation[0] - 1.f) < 0.001f);
    controlled.sync_track(&track, 0.5f / 30.f, 1.f);
    controlled.advance(0.5f);
    assert(controlled.sample(0, a) && std::abs(a.translation[0] - 0.5f) < 0.001f);
    controlled.remove_track(&track);
    assert(controlled.active_count() == 0);

    // The stalker hit controller layers several directional clips over locomotion.
    // Their reference pose must never replace the base pose, even for one frame.
    MotionPlayback hits(slots);
    auto hitClip = slot.clips[0];
    hitClip.bones[0].translation_init[0] = 50.f;
    hitClip.bones[0].rotations = { { { 0, 0, 23170, 23170 } }, { { 0, 0, 32767, 0 } } };
    slot.clips.push_back(hitClip);
    auto directional = slot.definitions[0];
    directional.motion = 1;
    slot.definitions.push_back(directional);
    int baseTrack, left, right, down;
    auto attach = [&](uint8_t channel, int* cursor)
    {
        assert(hits.play({ 0, static_cast<uint16_t>(channel ? 2 : 0) }, false, false, 1.f, {}, -1.f, -1.f, -1.f, true, channel, 0, cursor));
    };
    attach(0, &baseTrack);
    attach(2, &left);
    attach(2, &right);
    attach(3, &down);
    hits.sync_track(&baseTrack, 1.f / 30.f, 1.f);
    assert(hits.sample(0, a) && std::abs(a.translation[0] - 1.f) < 0.001f);
    assert(std::abs(a.rotation[3] - 1.f) < 0.001f);
    hits.sync_track(&left, 1.f / 30.f, 1.f);
    hits.sync_track(&right, 1.f / 30.f, 1.f);
    hits.set_channel_factor(2, 0.5f);
    assert(hits.sample(0, a) && std::abs(a.translation[0] - 1.5f) < 0.001f);
    assert(std::abs(a.rotation[2] - 0.382683f) < 0.001f);
    hits.sync_track(&down, 1.f / 30.f, 1.f);
    assert(hits.sample(0, a) && std::abs(a.translation[0] - 2.5f) < 0.001f);
    hits.remove_track(&down);
    hits.remove_track(&right);
    hits.remove_track(&left);
    assert(hits.sample(0, a) && std::abs(a.translation[0] - 1.f) < 0.001f);

    MotionPlayback cycling(slots);
    for (int i = 0; i < 400; ++i)
    {
        assert(cycling.play(cycle, false, true));
        cycling.advance(0.2f);
        assert(cycling.active_count() <= 2);
    }
}

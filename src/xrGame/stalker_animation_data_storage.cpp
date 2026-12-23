////////////////////////////////////////////////////////////////////////////
//	Module 		: stalker_animation_data_storage.cpp
//	Created 	: 13.10.2005
//  Modified 	: 13.10.2005
//	Author		: Dmitriy Iassenev
//	Description : Stalker animation data storage
////////////////////////////////////////////////////////////////////////////

#include "StdAfx.h"
#include "stalker_animation_data_storage.h"
#include "stalker_animation_data.h"
#include "Common/object_broker.h"
#include "Include/xrRender/Kinematics.h"

CStalkerAnimationDataStorage* g_stalker_animation_data_storage = 0;

CStalkerAnimationDataStorage::~CStalkerAnimationDataStorage() { clear(); }
void CStalkerAnimationDataStorage::clear()
{
    while (!m_objects.empty())
    {
        xr_delete(m_objects.back().second);
        m_objects.pop_back();
    }
}

const CStalkerAnimationData* CStalkerAnimationDataStorage::object(IKinematicsAnimated* skeleton_animated)
{
    VERIFY(skeleton_animated);
    // A cached animation table can outlive both the spawning visual and its
    // motion container. Only the ordered source names are needed for lookup.
    MotionSources sources;
    const u16 count = skeleton_animated->LL_MotionsSlotCount();
    sources.reserve(count);
    for (u16 i = 0; i < count; ++i)
    {
        const auto& slot = skeleton_animated->LL_MotionsSlot(i);
        sources.push_back(slot == shared_motions{} ? shared_str{} : slot.id());
    }

    for (const auto& [key, data] : m_objects)
        if (key == sources)
            return data;

    m_objects.emplace_back(std::move(sources), xr_new<CStalkerAnimationData>(skeleton_animated));
    return m_objects.back().second;
}

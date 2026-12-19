#include "StdAfx.h"
#include "ai/monsters/control_path_builder_base.h"
#include "cover_point.h"
#include "cover_manager.h"
#include "cover_evaluators.h"
#include "ai/monsters/basemonster/base_monster.h"
#include "detail_path_manager.h"
#include "level_location_selector.h"
#include "level_path_manager.h"
#include "xrAICore/Navigation/ai_object_location.h"

const float pmt_find_point_dist = 30.f;
const u32 pmt_find_random_pos_attempts = 5;

//////////////////////////////////////////////////////////////////////////
bool CControlPathBuilderBase::target_point_need_update()
{
    if ((m_state & eStatePathFailed) == eStatePathFailed)
        return true;
    else if (m_state == eStatePathValid)
    {
        // If the road is not yet complete
        if (!m_man->path_builder().is_path_end(m_distance_to_path_end))
        {
            if (m_target_actual && !global_failed())
                return false; // If global_failed - ignore relevance

            // If we build for the first time
            if (m_last_time_target_set == 0)
                return true;

            // If you don't have the time on the way, don't rebuild.
            return (m_last_time_target_set + m_time < time());
        }

        // return (!m_target_actual); // Return (!m_target_actual); / / logical end of the path
        return (true);
        //} else if ((m_state & eStateWaitParamsApplied) == eStateWaitParamsApplied) {
        //	return false;
    }
    else if ((m_state & eStateWaitNewPath) == eStateWaitNewPath)
    {
        return false;
    }
    else if ((m_state & eStateNoPath) == eStateNoPath)
    {
        return true;
    }
    else if ((m_state & eStatePathEnd) == eStatePathEnd)
    {
        if (m_target_set.node() != m_object->ai_location().level_vertex_id())
            return true; // Physical end of journey
    }

    return false;
}

//////////////////////////////////////////////////////////////////////////
// Location m_target_fund
// At the entrance there's a set of buttons and a position m_target_set
void CControlPathBuilderBase::find_target_point_set()
{
    m_target_found.set(m_target_set.position(), m_target_set.node());

    //---------------------------------------------------
    // Quick tests

    if (m_target_type == eMoveToTarget)
    {
        // 1. Rapid target feasibility test
        Fvector new_position = m_target_found.position();
        if (m_man->path_builder().valid_and_accessible(new_position, m_target_found.node()))
        {
            m_target_found.set_position(new_position);
            return;
        }
        m_target_found.set_position(new_position);
        // 2. Rapid target incapability test (choice random position)
        if (!m_man->path_builder().accessible(m_target_found.position()))
        {
            Fvector new_position = m_target_found.position();
            m_target_found.set_node(
                m_man->path_builder().restrictions().accessible_nearest(m_target_found.position(), new_position));
            m_target_found.set_position(new_position);
            Fvector pos_random;
            Fvector dir;
            dir.random_dir();

            pos_random.mad(m_object->Position(), dir, pmt_find_point_dist);
            set_target_accessible(m_target_found, pos_random);

            if (m_target_found.node() != u32(-1))
                return;
        }
    }

    m_target_found.set_node(u32(-1));

    //---------------------------------------------------
    // I. Select position

    if (m_target_type == eRetreatFromTarget)
    {
        Fvector dir;

        dir.sub(m_object->Position(), m_target_found.position());
        dir.normalize_safe();
        m_target_found.set_position(
            Fvector(m_target_found.position()).mad(m_object->Position(), dir, pmt_find_point_dist));
    }

    // Check position on accessible
    if (!m_man->path_builder().accessible(m_target_found.position()))
    {
        Fvector new_position = m_target_found.position();
        m_target_found.set_node(m_man->path_builder().restrictions().accessible_nearest(
            Fvector().set(m_target_found.position()), new_position));
        m_target_found.set_position(new_position);
    }

    // If new position = position of the monster - select a random valid position
    for (u32 i = 0; i < pmt_find_random_pos_attempts; i++)
    {
        if (m_target_found.position().similar(m_object->Position(), 0.5f))
        {
            Fvector pos_random;
            Fvector dir;
            dir.random_dir();

            pos_random.mad(m_object->Position(), dir, pmt_find_point_dist);
            set_target_accessible(m_target_found, pos_random);
        }
        else
            break;
    }

    if (m_target_found.node() != u32(-1))
        return;

    if (!ai().level_graph().valid_vertex_position(m_target_found.position()))
    {
        find_target_point_failed();
        return;
    }
    //---------------------------------------------------
    // II. Picked position seeking a node

    find_node();
}

//////////////////////////////////////////////////////////////////////////
// if path FAILED
void CControlPathBuilderBase::find_target_point_failed()
{
    // If new position = position of the monster - select a random valid position
    for (u32 i = 0; i < pmt_find_random_pos_attempts; i++)
    {
        Fvector pos_random;
        Fvector dir;
        dir.random_dir();

        pos_random.mad(m_object->Position(), dir, pmt_find_point_dist);
        set_target_accessible(m_target_found, pos_random);

        if (!m_target_found.position().similar(m_object->Position(), 0.5f))
            break;
    }

    if (m_target_found.node() != u32(-1))
        return;

    //---------------------------------------------------
    // II. Picked position seeking a node
    find_node();
}

void CControlPathBuilderBase::find_node()
{
    // A straight-up node?
    m_man->path_builder().restrictions().add_border(m_object->Position(), m_target_found.position());
    m_target_found.set_node(ai().level_graph().check_position_in_direction(
        m_object->ai_location().level_vertex_id(), m_object->Position(), m_target_found.position()));
    m_man->path_builder().restrictions().remove_border();

    if (ai().level_graph().valid_vertex_id(m_target_found.node()) &&
        m_man->path_builder().accessible(m_target_found.node()))
    {
        // adjustment of entry
        Fvector new_position = m_target_found.position();
        m_man->path_builder().fix_position(
            Fvector().set(m_target_found.position()), m_target_found.node(), new_position);
        m_target_found.set_position(new_position);
        return;
    }

    // Search for a straight-up node
    if (ai().level_graph().valid_vertex_position(m_target_found.position()))
    {
        m_target_found.set_node(ai().level_graph().vertex_id(m_target_found.position()));
        if (ai().level_graph().valid_vertex_id(m_target_found.node()) &&
            m_man->path_builder().accessible(m_target_found.node()))
        {
            // adjustment of entry
            Fvector new_position = m_target_found.position();
            m_man->path_builder().fix_position(
                Fvector().set(m_target_found.position()), m_target_found.node(), new_position);
            m_target_found.set_position(new_position);
            return;
        }
    }

    // We find it with the carpets.
    if (m_cover_info.use_covers)
    {
        m_cover_approach->setup(
            m_target_found.position(), m_cover_info.min_dist, m_cover_info.max_dist, m_cover_info.deviation);
        const CCoverPoint* point =
            ai().cover_manager().best_cover(m_object->Position(), m_cover_info.radius, *m_cover_approach);
        // Have you found the cover?
        if (point)
        {
            m_target_found.set_node(point->m_level_vertex_id);
            m_target_found.set_position(point->m_position);
            return;
        }
    }

    // No node found. The next step will be to use a selector.
    m_target_found.set_node(m_man->path_builder().find_nearest_vertex(
        m_object->ai_location().level_vertex_id(), m_target_found.position(), 30.f));
    m_target_found.set_position(ai().level_graph().vertex_position(m_target_found.node()));
}

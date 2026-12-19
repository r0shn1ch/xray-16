#include "StdAfx.h"
#include "poltergeist_movement.h"
#include "poltergeist.h"
#include "detail_path_manager.h"

void CPoltergeisMovementManager::move_along_path(
    CPHMovementControl* movement_control, Fvector& dest_position, float time_delta)
{
    if (!m_monster->is_hidden())
    {
        inherited::move_along_path(movement_control, dest_position, time_delta);
        return;
    }

    dest_position = m_monster->m_current_position;

    // If there's no movement on the way
    if (!enabled() || path_completed() || detail().path().empty() ||
        detail().completed(m_monster->m_current_position, true) ||
        (detail().curr_travel_point_index() >= detail().path().size() - 1) || fis_zero(old_desirable_speed()))
    {
        m_speed = 0.f;
        dest_position = CalculateRealPosition();
        return;
    }

    if (time_delta < EPS)
    {
        dest_position = CalculateRealPosition();
        return;
    }

    // Compute the distance travelled, determine the target position on the route,
    //			 Amend detail().curr_travel_point_index()

    float desirable_speed = old_desirable_speed(); // The desired speed of the object
    float dist = desirable_speed * time_delta; // distance travelled at desired speed
    float desirable_dist = dist;

    // identify target point
    Fvector target;

    u32 prev_cur_point_index = detail().curr_travel_point_index();

    // Update detail().curr_travel_point_index() in line with current position
    while (detail().curr_travel_point_index() < detail().path().size() - 2)
    {
        float pos_dist_to_cur_point =
            dest_position.distance_to(detail().path()[detail().curr_travel_point_index()].position);
        float pos_dist_to_next_point =
            dest_position.distance_to(detail().path()[detail().curr_travel_point_index() + 1].position);
        float cur_point_dist_to_next_point = detail().path()[detail().curr_travel_point_index()].position.distance_to(
            detail().path()[detail().curr_travel_point_index() + 1].position);

        if ((pos_dist_to_cur_point > cur_point_dist_to_next_point) && (pos_dist_to_cur_point > pos_dist_to_next_point))
        {
            ++detail().m_current_travel_point;
        }
        else
            break;
    }

    target.set(detail().path()[detail().curr_travel_point_index() + 1].position);
    // identify the direction to the target point
    Fvector dir_to_target;
    dir_to_target.sub(target, dest_position);

    // distance to target point
    float dist_to_target = dir_to_target.magnitude();

    while (dist > dist_to_target)
    {
        dest_position.set(target);

        if (detail().curr_travel_point_index() + 1 >= detail().path().size())
            break;
        else
        {
            dist -= dist_to_target;
            ++detail().m_current_travel_point;
            if ((detail().curr_travel_point_index() + 1) >= detail().path().size())
                break;
            target.set(detail().path()[detail().curr_travel_point_index() + 1].position);
            dir_to_target.sub(target, dest_position);
            dist_to_target = dir_to_target.magnitude();
        }
    }

    if (prev_cur_point_index != detail().curr_travel_point_index())
        on_travel_point_change(prev_cur_point_index);

    if (dist_to_target < EPS_L)
    {
        detail().m_current_travel_point = detail().path().size() - 1;
        m_speed = 0.f;
        dest_position = CalculateRealPosition();
        return;
    }

    // Set Position
    Fvector motion;
    motion.mul(dir_to_target, dist / dist_to_target);
    dest_position.add(motion);

    // set speed
    float real_motion = motion.magnitude() + desirable_dist - dist;
    float real_speed = real_motion / time_delta;

    m_speed = 0.5f * desirable_speed + 0.5f * real_speed;

    // Update Position
    m_monster->m_current_position = dest_position;
    m_monster->Position() = CalculateRealPosition();
    dest_position = m_monster->Position();
}

Fvector CPoltergeisMovementManager::CalculateRealPosition()
{
    Fvector ret_val = m_monster->m_current_position;
    ret_val.y += m_monster->m_height;
    return (ret_val);
}

#include "StdAfx.h"
#include "step_manager.h"
#include "entity_alive.h"
#include "Include/xrRender/Kinematics.h"
#include "Include/xrRender/WaterContactEffect.h"
#include "Level.h"
#include "GamePersistent.h"
#include "material_manager.h"
#include "xrEngine/profiler.h"
#include "IKLimbsController.h"

#ifdef DEBUG
BOOL debug_step_info = FALSE;
BOOL debug_step_info_load = FALSE;
#endif

namespace
{
void submit_water_step(CEntityAlive* actor, const Fvector& foot, u16 material, float power)
{
    // The animation bone is at the ankle. Search up to wading depth above
    // it, allowing only the sole thickness below it. Reject intervening decks.
    constexpr float depth = 1.f, sole = 0.15f;
    Fvector start = foot;
    start.y += depth;
    const Fvector down{ 0.f, -1.f, 0.f };
    collide::rq_results hits;
    const collide::ray_defs ray(start, down, depth + sole, 0, collide::rqtBoth);
    auto& space = Level().ObjectSpace;
    if (!space.RayQuery(hits, ray, nullptr, nullptr, nullptr, actor))
        return;
    const auto surface = water_step_surface(*hits.r_get(), depth, sole,
        [&](const auto& hit)
        {
            if (hit.O || hit.element < 0)
                return WaterStepHit::Solid;
            const auto id = space.GetStaticTris()[hit.element].material;
            if (id == material)
                return WaterStepHit::Liquid;
            return id < GMLib.CountMaterial() && GMLib.GetMaterialByIdx(id)->Flags.test(SGameMtl::flPassable) ? WaterStepHit::Ignore : WaterStepHit::Solid;
        });
    if (surface < 0.f)
        return;
    start.y -= surface;
    GEnv.Render->WaterContact(start, power);
}

void snap_water_step_to_surface(Fvector& position, u16 material)
{
    const auto* water = GMLib.GetMaterialByIdx(material);
    if (!water || !water->Flags.test(SGameMtl::flLiquid))
        return;
    Fvector start = position;
    start.y += 1.f;
    const Fvector down{0.f, -1.f, 0.f};
    collide::rq_results hits;
    const collide::ray_defs ray(start, down, 2.f, 0, collide::rqtStatic);
    auto& space = Level().ObjectSpace;
    if (!space.RayQuery(hits, ray, nullptr, nullptr, nullptr, nullptr))
        return;
    float nearest = 1.01f;
    for (const auto& hit : *hits.r_get())
    {
        if (space.GetStaticTris()[hit.element].material != material)
            continue;
        const float distance = std::abs(1.f - hit.range);
        if (distance < nearest)
        {
            nearest = distance;
            position.y = start.y - hit.range;
        }
    }
}
}

extern float psHUDStepSoundVolume;

CStepManager::CStepManager() {}
CStepManager::~CStepManager() {}
IFactoryObject* CStepManager::_construct()
{
    m_object = smart_cast<CEntityAlive*>(this);
    VERIFY(m_object);
    return (m_object);
}

void CStepManager::reload(LPCSTR section)
{
    m_legs_count = pSettings->r_u8(section, "LegsCount");
    LPCSTR anim_section = pSettings->r_string(section, "step_params");

    if (!pSettings->section_exist(anim_section))
    {
#ifdef DEBUG
        Msg("! no step_params section for :%s section :s", m_object->cName().c_str(), section);
#endif
        return;
    }
    VERIFY((m_legs_count >= MIN_LEGS_COUNT) && (m_legs_count <= MAX_LEGS_COUNT));

    SStepParam param;
    param.step[0].time = 0.1f; // avoid warning

    LPCSTR anim_name, val;
    string16 cur_elem;

    IKinematicsAnimated* skeleton_animated = smart_cast<IKinematicsAnimated*>(m_object->Visual());

    VERIFY3(skeleton_animated, "object is not animated", m_object->cNameVisual().c_str());
#ifdef DEBUG
    if (debug_step_info_load)
        Msg("loading step_params for object :%s, visual: %s, section: %s, step_params section: %s  ",
            m_object->cName().c_str(), m_object->cNameVisual().c_str(), section, anim_section);
#endif

    for (u32 i = 0; pSettings->r_line(anim_section, i, &anim_name, &val); ++i)
    {
        _GetItem(val, 0, cur_elem);

        param.cycles = u8(atoi(cur_elem));
        R_ASSERT(param.cycles >= 1);

        for (u32 j = 0; j < m_legs_count; j++)
        {
            _GetItem(val, 1 + j * 2, cur_elem);
            param.step[j].time = float(atof(cur_elem));
            _GetItem(val, 1 + j * 2 + 1, cur_elem);
            param.step[j].power = float(atof(cur_elem));
            VERIFY(_valid(param.step[j].power));
        }

        MotionID motion_id = skeleton_animated->ID_Cycle_Safe(anim_name);
        if (!motion_id)
        {
#ifdef DEBUG

            IKinematicsAnimated* KA = smart_cast<IKinematicsAnimated*>(m_object->Visual());
            VERIFY(KA);

            Msg("! (CStepManager::reload) no anim :%s object:%s, visual: %s, step_params section: %s ", anim_name,
                m_object->cName().c_str(), m_object->cNameVisual().c_str(), anim_section);

#endif
            continue;
        }
#ifdef DEBUG
        if (debug_step_info_load)
        {
            IKinematicsAnimated* KA = smart_cast<IKinematicsAnimated*>(m_object->Visual());
            VERIFY(KA);
            std::pair<LPCSTR, LPCSTR> anim_name = KA->LL_MotionDefName_dbg(motion_id);
            Msg("step_params loaded for object :%s, visual: %s, motion: %s, anim set: %s  ", m_object->cName().c_str(),
                m_object->cNameVisual().c_str(), anim_name.first, anim_name.second);
        }
#endif
        m_steps_map.emplace(motion_id, param);
    }

#ifdef DEBUG
    if (m_steps_map.empty())
        Msg("! no steps info loaded for :%s, section :s, step_params section: %s ", m_object->cName().c_str(), section,
            anim_section);
#endif
    // reload foot bones
    for (u32 i = 0; i < MAX_LEGS_COUNT; i++)
        m_foot_bones[i] = BI_NONE;
    reload_foot_bones();

    m_time_anim_started = 0;
    m_blend = 0;
}

void CStepManager::on_animation_start(MotionID motion_id, CBlend* blend)
{
    m_blend = blend;
    if (!m_blend)
        return;

    if (m_object->character_ik_controller())
        m_object->character_ik_controller()->PlayLegs(blend);

    m_time_anim_started = Device.dwTimeGlobal;

    // Look for current animation in STEPS_MAP
    STEPS_MAP_IT it = m_steps_map.find(motion_id);
    if (it == m_steps_map.end())
    {
#ifdef DEBUG
        if (debug_step_info)
        {
            IKinematicsAnimated* KA = smart_cast<IKinematicsAnimated*>(m_object->Visual());
            VERIFY(KA);
            std::pair<LPCSTR, LPCSTR> anim_name = KA->LL_MotionDefName_dbg(motion_id);
            Msg("! no step_params found for object :%s, visual: %s, motion: %s, anim set: %s  ",
                m_object->cName().c_str(), m_object->cNameVisual().c_str(), anim_name.first, anim_name.second);
        }
#endif
        m_step_info.disable = true;
        return;
    }

    m_step_info.disable = false;
    m_step_info.params = it->second;
    m_step_info.cur_cycle = 1; // all cycles are 1-based

    for (u32 i = 0; i < m_legs_count; i++)
    {
        m_step_info.activity[i].handled = false;
        m_step_info.activity[i].cycle = m_step_info.cur_cycle;
    }

    VERIFY(m_blend);
}

void CStepManager::update(bool b_hud_view)
{
    START_PROFILE("Step Manager")

    if (m_step_info.disable)
        return;
    if (!m_blend)
        return;

    float dist_sqr = m_object->Position().distance_to_sqr(Device.vCameraPosition);
    bool b_play = dist_sqr < 400.0f; // 20m

    // get step parameters
    SStepParam& step = m_step_info.params;
    u32 cur_time = Device.dwTimeGlobal;

    // time of one animation cycle
    float cycle_anim_time = get_blend_time() / step.cycles;

    // Walk all the legs and check out the time.
    SGameMtlPair* mtl_pair = 0;
    bool material_picked = false;

    for (u32 i = 0; i < m_legs_count; i++)
    {
        // If the event is already processed for this leg, skip
        if (m_step_info.activity[i].handled && (m_step_info.activity[i].cycle == m_step_info.cur_cycle))
            continue;

        // compute the displaced step time according to the walking animation parameters
        u32 offset_time = m_time_anim_started +
            u32(1000 * (cycle_anim_time * (m_step_info.cur_cycle - 1) + cycle_anim_time * step.step[i].time));
        if (offset_time <= cur_time)
        {
            if (!material_picked)
            {
                mtl_pair = m_object->material().get_current_pair();

                material_picked = true;
            }

            if (!mtl_pair)
                break;

            // Play sound
            const bool grounded = b_play && is_on_ground();
            if (grounded && GEnv.Render->WantsWaterContacts() && m_foot_bones[i] != BI_NONE)
            {
                const u16 material = m_object->material().last_material_idx();
                if (material < GMLib.CountMaterial() && GMLib.GetMaterialByIdx(material)->Flags.test(SGameMtl::flLiquid))
                    submit_water_step(m_object, get_foot_position(ELegType(i)), material, m_step_info.params.step[i].power);
            }
            if (grounded)
                m_step_sound.play_next(mtl_pair, m_object, m_step_info.params.step[i].power, b_hud_view);

            // Playing Pockets
            if (b_play && !mtl_pair->CollideParticles.empty())
            {
                LPCSTR ps_name = mtl_pair->CollideParticles[::Random.randI(0, mtl_pair->CollideParticles.size())].c_str();

                //Activate the impact parts of the materials
                CParticlesObject* ps = CParticlesObject::Create(ps_name, TRUE);

                // compute the position and orientation of the particle
                Fmatrix pos;

                // Set direction
                pos.k.set(Fvector().set(0.0f, 1.0f, 0.0f));
                Fvector::generate_orthonormal_basis(pos.k, pos.j, pos.i);

                // Set Position
                pos.c.set(get_foot_position(ELegType(i)));
                if (is_water_contact_emitter(ps_name) && xr_strcmp(GEnv.Render->getShaderPath(), "vk\\") == 0)
                    snap_water_step_to_surface(pos.c, m_object->material().last_material_idx());

                ps->UpdateParent(pos, Fvector().set(0.f, 0.f, 0.f));
                GamePersistent().ps_needtoplay.push_back(ps);
            }

            // Play Camera FXs
            event_on_step();

            // Update Handle Field
            m_step_info.activity[i].handled = true;
            m_step_info.activity[i].cycle = m_step_info.cur_cycle;
        }
    }

    // define the current cycle
    if (m_step_info.cur_cycle < step.cycles)
        m_step_info.cur_cycle = 1 + u8(float(cur_time - m_time_anim_started) / (1000.f * cycle_anim_time));

    // If the animation is cyclical...
    u32 time_anim_end = m_time_anim_started + u32(get_blend_time() * 1000); // Animation completion time
    if (!m_blend->stop_at_end && (time_anim_end < cur_time))
    {
        m_time_anim_started = time_anim_end;
        m_step_info.cur_cycle = 1;

        for (u32 i = 0; i < m_legs_count; i++)
        {
            m_step_info.activity[i].handled = false;
            m_step_info.activity[i].cycle = m_step_info.cur_cycle;
        }
    }
    STOP_PROFILE
}

//////////////////////////////////////////////////////////////////////////
// Function for foot processing
//////////////////////////////////////////////////////////////////////////
Fvector CStepManager::get_foot_position(ELegType leg_type)
{
    R_ASSERT2(m_foot_bones[leg_type] != BI_NONE, "foot bone had not been set");

    IKinematics* pK = smart_cast<IKinematics*>(m_object->Visual());
    const Fmatrix& bone_transform = pK->LL_GetBoneInstance(m_foot_bones[leg_type]).mTransform;

    Fmatrix global_transform;
    global_transform.mul_43(m_object->XFORM(), bone_transform);

    return global_transform.c;
}

void CStepManager::load_foot_bones(CInifile::Sect& data)
{
    for (auto I = data.Data.cbegin(); I != data.Data.cend(); ++I)
    {
        const CInifile::Item& item = *I;

        u16 index = smart_cast<IKinematics*>(m_object->Visual())->LL_BoneID(item.second.c_str());
        VERIFY3(index != BI_NONE, "foot bone not found", item.second.c_str());

        if (xr_strcmp(item.first.c_str(), "front_left") == 0)
            m_foot_bones[eFrontLeft] = index;
        else if (xr_strcmp(item.first.c_str(), "front_right") == 0)
            m_foot_bones[eFrontRight] = index;
        else if (xr_strcmp(item.first.c_str(), "back_right") == 0)
            m_foot_bones[eBackRight] = index;
        else if (xr_strcmp(item.first.c_str(), "back_left") == 0)
            m_foot_bones[eBackLeft] = index;
    }
}

void CStepManager::reload_foot_bones()
{
    CInifile* ini = smart_cast<IKinematics*>(m_object->Visual())->LL_UserData();
    if (ini && ini->section_exist("foot_bones"))
    {
        load_foot_bones(ini->r_section("foot_bones"));
    }
    else
    {
        if (!pSettings->line_exist(m_object->cNameSect().c_str(), "foot_bones"))
            R_ASSERT2(false, "section [foot_bones] not found in monster user_data");
        load_foot_bones(pSettings->r_section(pSettings->r_string(m_object->cNameSect().c_str(), "foot_bones")));
    }

    // Conformity check
    int count = 0;
    for (u32 i = 0; i < MAX_LEGS_COUNT; i++)
        if (m_foot_bones[i] != BI_NONE)
            count++;

    VERIFY(count == m_legs_count);
}

float CStepManager::get_blend_time() { return (m_blend->timeTotal / m_blend->speed); }
void CStepManager::material_sound::play_next(
    SGameMtlPair* mtl_pair, CEntityAlive* object, float volume, bool b_hud_mode)
{
    if (mtl_pair->StepSounds.empty())
        return;

    Fvector sound_pos = object->Position();
    sound_pos.y += 0.5;

    if (last_mtl_pair != mtl_pair || m_last_step_sound_played == u8(-1))
    {
        m_last_step_sound_played = u8(Random.randI(mtl_pair->StepSounds.size()));
        last_mtl_pair = mtl_pair;
    }
    else
    {
        u8 new_played = u8((m_last_step_sound_played + 1 + Random.randI(mtl_pair->StepSounds.size() - 1)) %
            mtl_pair->StepSounds.size());

        m_last_step_sound_played = new_played;
    }

    float vol = (b_hud_mode) ? volume * psHUDStepSoundVolume : volume;
    if (b_hud_mode)
        sound_pos.set(0, 0, 0);

    mtl_pair->StepSounds[m_last_step_sound_played].play_no_feedback(
        object, b_hud_mode ? sm_2D : 0, 0, &sound_pos, &vol);
}

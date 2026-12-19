#include "StdAfx.h"
#include "telekinesis.h"
#include "entity_alive.h"
#include "xrPhysics/PhysicsShell.h"

CTelekinesis::CTelekinesis() { active = false; }
CTelekinesis::~CTelekinesis()
{
    for (auto it = objects.begin(); it != objects.end(); ++it)
    {
        (*it)->release();
        xr_delete(*it);
    }
}

CTelekineticObject* CTelekinesis::activate(
    CPhysicsShellHolder* obj, float strength, float height, u32 max_time_keep, bool rot)
{
    active = true;

    CTelekineticObject* tele_object = alloc_tele_object();
    if (!tele_object->init(this, obj, strength, height, max_time_keep, rot))
    {
        xr_delete(tele_object);
        return 0;
    }

    // add object
    objects.push_back(tele_object);

    if (!objects.empty())
        CPHUpdateObject::Activate();
    return tele_object;
}

void CTelekinesis::clear() { objects.clear(); }
void CTelekinesis::deactivate()
{
    active = false;

    // release all objects
    //
    for (auto it = objects.begin(); it != objects.end(); ++it)
    {
        (*it)->release();
        xr_delete(*it);
    }

    clear();
    CPHUpdateObject::Deactivate();
}

void CTelekinesis::clear_deactivate()
{
    active = false;

    // release all objects
    //
    for (u32 i = 0; i < objects.size(); i++)
    {
        objects[i]->switch_state(TS_None);
        xr_delete(objects[i]);
    }
    clear();
    CPHUpdateObject::Deactivate();
}

struct SFindPred
{
    CPhysicsShellHolder* obj;
    SFindPred(CPhysicsShellHolder* aobj) { obj = aobj; }
    bool operator()(CTelekineticObject* tele_obj) { return tele_obj->get_object() == obj; }
};
void CTelekinesis::deactivate(CPhysicsShellHolder* obj)
{
    // Find Object

    auto it = std::find_if(objects.begin(), objects.end(), SFindPred(obj));
    if (it == objects.end())
        return;

    // release object
    (*it)->release();

    // remove from list, delete...
    remove_object(it);
}

void CTelekinesis::remove_object(CPhysicsShellHolder* obj)
{
    // Find Object
    auto it = std::find_if(objects.begin(), objects.end(), SFindPred(obj));
    if (it == objects.end())
        return;
    // remove from list, delete...
    remove_object(it);
}

void CTelekinesis::remove_object(TELE_OBJECTS_IT it)
{
    // release memory
    xr_delete(*it);

    // Delete
    objects.erase(it);

    // Check for total deactivation
    if (objects.empty())
    {
        clear();
        CPHUpdateObject::Deactivate();
        active = false;
    }
}
void CTelekinesis::fire_all(const Fvector& target)
{
    if (!active)
        return;

    for (u32 i = 0; i < objects.size(); i++)
        objects[i]->fire(target, 1.f);

    deactivate();
}

// Throw the object 'obj' in the 'barget' position, taking into account the force coffer
void CTelekinesis::fire(CPhysicsShellHolder* obj, const Fvector& target, float power)
{
    // Find Object

    auto it = std::find_if(objects.begin(), objects.end(), SFindPred(obj));
    if (it == objects.end())
        return;

    // Drop Object
    (*it)->fire(target, power);
}

void CTelekinesis::fire_t(CPhysicsShellHolder* obj, const Fvector& target, float time)
{
    auto it = std::find_if(objects.begin(), objects.end(), SFindPred(obj));
    if (it == objects.end())
        return;

    // Drop Object
    (*it)->fire_t(target, time);
}

bool CTelekinesis::is_active_object(CPhysicsShellHolder* obj)
{
    // Find Object
    auto it = std::find_if(objects.begin(), objects.end(), SFindPred(obj));
    if (it == objects.end())
        return false;

    return true;
}

void CTelekinesis::schedule_update()
{
    if (!active)
        return;

    // Update the status of facilities
    for (u32 i = 0; i < objects.size(); i++)
    {
        CTelekineticObject* cur_obj = objects[i];
        cur_obj->update_state();
        if (cur_obj->is_released())
            remove_object(objects.begin() + i);
    }
}

void CTelekinesis::PhDataUpdate(float step)
{
    if (!active)
        return;

    for (u32 i = 0; i < objects.size(); i++)
    {
        switch (objects[i]->get_state())
        {
        case TS_Raise: objects[i]->raise(step); break;
        case TS_Keep: objects[i]->keep(); break;
        case TS_Fire: break;
        case TS_None: break;
        }
    }
}

void CTelekinesis::clear_notrelevant()
{
    //Remove all eatings with old parameters.
    const auto it = std::remove_if(objects.begin(), objects.end(), [](CTelekineticObject* tele_object)
    {
        return (!tele_object->get_object() || tele_object->get_object()->getDestroy() ||
            !tele_object->get_object()->PPhysicsShell() || !tele_object->get_object()->PPhysicsShell()->isActive());
    });
    objects.erase(it, objects.end());
}

void CTelekinesis::PhTune(float step)
{
    if (!active)
        return;
    clear_notrelevant();
    for (u32 i = 0; i < objects.size(); i++)
    {
        switch (objects[i]->get_state())
        {
        case TS_Raise:
        case TS_Keep:
            objects[i]->enable();
            break;
        case TS_Fire: break;
        case TS_None: break;
        }
    }
}

u32 CTelekinesis::get_objects_count()
{
    u32 count = 0;
    for (u32 i = 0; i < objects.size(); i++)
    {
        ETelekineticState state = objects[i]->get_state();
        if ((state == TS_Raise) || (state == TS_Keep))
            count++;
    }

    return count;
}

// The object was removed - delete all links to the site
void CTelekinesis::remove_links(IGameObject* O) { remove_object(smart_cast<CPhysicsShellHolder*>(O)); }

#pragma once
#include "telekinetic_object.h"
#include "xrPhysics/PHUpdateObject.h"

class CTelekinesis : public CPHUpdateObject
{
protected:
    using TELE_OBJECTS = xr_vector<CTelekineticObject*>;
    using TELE_OBJECTS_IT = TELE_OBJECTS::iterator;
    TELE_OBJECTS objects;
    xr_vector<IGameObject*> m_nearest;
    bool active;

public:
    CTelekinesis();
    virtual ~CTelekinesis();

    // allocates relevant TelekineticObject

    // Activate Object
    virtual CTelekineticObject* activate(
        CPhysicsShellHolder* obj, float strength, float height, u32 max_time_keep, bool rot = true);

    // deactivate all objects
    void deactivate();

    // clear objects (does not call release, but call switch to TS_None)
    void clear_deactivate();
    // clear
    virtual void clear();
    virtual void clear_notrelevant();
    // Deactivate Object
    void deactivate(CPhysicsShellHolder* obj);
    void remove_object(TELE_OBJECTS_IT it);
    void remove_object(CPhysicsShellHolder* obj);
    // Throw all objects in the 'barget' position.
    void fire_all(const Fvector& target);

    // Throw the object 'obj' in the 'barget' position, taking into account the force coffer
    void fire(CPhysicsShellHolder* obj, const Fvector& target, float power);

    // Throw the object 'obj' in the 'barget' position, taking into account the force coffer
    void fire_t(CPhysicsShellHolder* obj, const Fvector& target, float time);

    // return the activity of telekinesis
    bool is_active() const { return active; }
    // Return activity of the object
    bool is_active_object(CPhysicsShellHolder* obj);

    // return the number of controlled objects (in state TS_Raise & TS_Keep)
    u32 get_objects_count();

    // Return the number of controlled sites (all)
    u32 get_objects_total_count() { return objects.size(); }
    // Return object by index in array
    // a	copy of the object!
    CTelekineticObject get_object_by_index(u32 index)
    {
        VERIFY(objects.size() > index);
        return *objects[index];
    }

    // Update state in shedule_Update
    void schedule_update();

    // The object was removed - delete all links to the site
    void remove_links(IGameObject* O);

protected:
    virtual CTelekineticObject* alloc_tele_object() { return xr_new<CTelekineticObject>(); }
private:
    // Update on steps of physics
    virtual void PhDataUpdate(float step);
    virtual void PhTune(float step);
};

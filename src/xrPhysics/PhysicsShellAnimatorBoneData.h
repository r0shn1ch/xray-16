#pragma once

#include "PHShell.h"

class CPhysicsShellAnimatorBoneData //Provides information on the target animation matrix
{
    friend class CPhysicsShellAnimator;
    dJointID m_anim_fixed_dJointID;
    CPHElement* m_element;
};

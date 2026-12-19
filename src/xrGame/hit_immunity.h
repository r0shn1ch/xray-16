// hit_immunity.h: class for those objects that support
//				   Immunity factors for different types of hits
//////////////////////////////////////////////////////////////////////

#pragma once

#include "alife_space.h"
#include "hit_immunity_space.h"

class CInifile;

class CHitImmunity
{
    //The coefficients on which the hit is reported
    //with the relevant type of exposure
    //(for protective suits and specific animals)
private:
    HitImmunity::HitTypeSVec m_HitImmunityKoefs;

public:
    CHitImmunity();
    virtual ~CHitImmunity() = default;

    void LoadImmunities(const char* section, const CInifile* ini, bool invert = false);
    void AddImmunities(const char* section, const CInifile* ini, bool invert = false);
    float GetHitImmunity(ALife::EHitType hit_type) const { return m_HitImmunityKoefs[hit_type]; }
    float AffectHit(float power, ALife::EHitType hit_type) const { return power * GetHitImmunity(hit_type); }
};

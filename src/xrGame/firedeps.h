#pragma once

struct firedeps
{
    Fmatrix m_FireParticlesXForm; //direction for fire and smoke parts
    Fvector vLastFP; // fire point
    Fvector vLastFP2; // fire point2
    Fvector vLastFD; // fire direction
    Fvector vLastSP; // shell point

    firedeps()
    {
        m_FireParticlesXForm.identity();
        vLastFP.set(0, 0, 0);
        vLastFP2.set(0, 0, 0);
        vLastFD.set(0, 0, 0);
        vLastSP.set(0, 0, 0);
    }
};

#pragma once

// A vault of external chader parameters that are read in Blender_Recorder_StandartBinding.cpp
class ShadersExternalData //--#SM+#--
{
public:
    Fmatrix m_script_params; // A matrix whose values are available from Lua
    Fvector4 hud_params;     // [zoom_rotate_factor, secondVP_zoom_factor; NULL, NULL]
    Fvector4 m_blender_mode; // x\y = [0 - default, 1 - night view, 2 - thermo view, ... see common.h] - Rendering modes
                             // x is the main vuport, y is the second vueport, z = ?, w = [0 = conventional object under way, 1 = detailed object range under way (stitch, garbage)]

    ShadersExternalData()
    {
        m_script_params = Fmatrix();
        hud_params.set(0.f, 0.f, 0.f, 0.f);
        m_blender_mode.set(0.f, 0.f, 0.f, 0.f);
    }
};

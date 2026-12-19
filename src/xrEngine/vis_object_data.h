#pragma once

// Structure that stores unique data for a particular visual --#SM+#--
// PS: Not optimally store this data for each model (and its composites), but for convenience you have to sacrifice a little LSA.
struct vis_object_data
{
    // == Weapons == //
    int m_max_bullet_bones; // Maximum number of bones in the model with reference to the number of cartridges (0 default)

    // == HUD == //
    float m_hud_custom_fov; // FOV Castle FOV for this model rendezvous in hud mode (-1.f default)

    // == Generic == //
    Fmatrix sh_camo_data;    // Data for camouflage (transferred to sheifers)
    Fvector4 sh_custom_data; // Castle data, which depend on the sheders and the code used (transferred to sheders)
    Fvector4 sh_entity_data; // Living object parameters (transferred to sheders)
    /*
        (1) health is the health of an object (2 if no such parameter exists in an object)
        (2) radiation is the radiation of an object (2 if the object does not have such a parameter)
        (3) condition is the condition of the object (2 if no such parameter exists in the object)
        (4) irnv value is the "heat radiation" coefficient of the model (0.0 - 1.0)
    */

    // Initiating Initial Data
    vis_object_data()
    {
        m_max_bullet_bones = 0;
        m_hud_custom_fov = -1.f;

        sh_camo_data = Fmatrix();
        sh_custom_data.set(0.f, 0.f, 0.f, 0.f);
        sh_entity_data.set(-2.f, -2.f, -2.f, 0.f);
    }
};

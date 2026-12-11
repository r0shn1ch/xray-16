layout(set = 0, binding = 4, std140) uniform ShadowConstants {
    mat4 inverse_view_projection;
    mat4 sun_view_projection;
    vec4 options;
    vec4 ambient_color;
    vec4 hemi_color;
    mat4 rain_view_projection;
    vec4 rain_params;
    vec4 fog_plane;
    vec3 fog_color;
    float rain_receiver_offset;
    vec4 ao_settings;
} shadow;

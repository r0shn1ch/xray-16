layout(set = WEATHER_SKY_SET, binding = 0) uniform samplerCube sky_a;
layout(set = WEATHER_SKY_SET, binding = 1) uniform samplerCube sky_b;
layout(set = WEATHER_SKY_SET, binding = 2) uniform sampler2D clouds_a;
layout(set = WEATHER_SKY_SET, binding = 3) uniform sampler2D clouds_b;
layout(push_constant) uniform Weather {
    vec4 ray_base;
    vec4 ray_dx;
    vec4 ray_dy;
    vec4 sun_direction;
    vec4 sun_color_blend;
    uint shared_textures;
    float cloud_params;
    vec4 sky_color;
    vec4 clouds_color;
} weather;

const uint shared_sky = 1u;
const uint shared_clouds = 2u;

vec4 shade_weather_sky(vec2 screen_uv)
{
    vec3 direction = normalize(weather.ray_base.xyz + screen_uv.x * weather.ray_dx.xyz +
        screen_uv.y * weather.ray_dy.xyz);
    float angle = weather.sky_color.a;
    direction.xz = mat2(cos(angle), -sin(angle), sin(angle), cos(angle)) * direction.xz;
    float blend = clamp(weather.sun_color_blend.a, 0.0, 1.0);
    vec3 sky = texture(sky_a, direction).rgb;
    if ((weather.shared_textures & shared_sky) == 0u)
        sky = mix(sky, texture(sky_b, direction).rgb, blend);
    sky *= weather.sky_color.rgb;
    // CoP projects both cloud layers from the XZ plane of a flattened
    // hemisphere. Longitude/latitude coordinates introduce a polar pinwheel
    // and a vertical wrap seam, especially in fully overcast weather.
    vec2 cloud_params = unpackHalf2x16(floatBitsToUint(weather.cloud_params));
    float rotation = cloud_params.y;
    vec3 dome = normalize(vec3(direction.x, direction.y * 25.0, direction.z));
    vec2 planar = mat2(cos(rotation), -sin(rotation),
        sin(rotation), cos(rotation)) * dome.xz;
    float clock = cloud_params.x * 0.1;
    vec2 uv0 = planar * 0.7 + vec2(0.70710678, 0.70710678) * clock * 0.1;
    vec2 uv1 = planar * 2.8 + vec2(0.92387953, 0.38268343) * clock * 0.05;
    vec4 cloud = texture(clouds_a, uv0) + texture(clouds_a, uv1);
    if ((weather.shared_textures & shared_clouds) == 0u)
        cloud = mix(cloud, texture(clouds_b, uv0) + texture(clouds_b, uv1), blend);
    float alpha = clamp(cloud.a * weather.clouds_color.a *
        pow(max(dome.y, 0.0), 25.0), 0.0, 1.0);
    vec3 lit = mix(sky, cloud.rgb * weather.clouds_color.rgb, alpha);
    return vec4(max(lit, 0.0), 1.0);
}

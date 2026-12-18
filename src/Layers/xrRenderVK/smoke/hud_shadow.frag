#version 450
layout(binding=0) uniform sampler2D depthMap;
layout(location=0) in vec4 lightClip;
layout(location=0) out vec4 attenuation;
void main()
{
    if (lightClip.w <= 0.0) discard;
    vec3 p = lightClip.xyz / lightClip.w;
    // The depth caster vertex stage writes light clip coordinates without a Y flip.
    vec2 uv = p.xy * .5 + .5;
    if (any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1))) || p.z <= 0.0 || p.z >= 1.0)
        discard;
    vec2 texel = 1.0 / vec2(textureSize(depthMap, 0));
    float blocked = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
        {
            float depth = textureLod(depthMap, uv + vec2(x,y) * texel, 0.0).r;
            blocked += float(depth + 2.0 / 65535.0 < p.z);
        }
    attenuation = vec4(vec3(1.0 - blocked * (0.45 / 9.0)), 1.0);
}

// Both passes classify world-space depth using the same uploaded planes.
// The first and last layers extend beyond the clip planes.
uint grid_layer(float depth, vec4 splits)
{
    if (splits.w != 4.0)
        return 0u;
    uvec3 sides = uvec3(greaterThanEqual(vec3(depth), splits.xyz));
    return sides.x + sides.y + sides.z;
}

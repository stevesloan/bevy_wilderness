// Where the clouds let the sun through (`CloudShadow` in `cloud_shadow.rs`), for
// the bakes: what shades by it afterwards reads it from the sun shadow field
// (`sun_shadow.wesl`), or from the clipmap past that field's end.

// Matches `CloudShadowParams`.
struct CloudShadowParams {
    // Metres along XZ a ray toward the sun covers for each it climbs.
    slant: vec2<f32>,
    // World XZ to map: `uv = xz * inv_size + 0.5` on the plane `y = 0`.
    inv_size: f32,
    // The share of the sun where the map has ended.
    beyond: f32,
}

// How near the map's rim, as a share of its width, it gives way to `beyond`.
const RIM: f32 = 0.05;

// The share of the sun the clouds let through to `world_pos`.
fn cloud_share(
    map: texture_2d<f32>,
    map_sampler: sampler,
    params: CloudShadowParams,
    world_pos: vec3<f32>,
) -> f32 {
    let at = (world_pos.xz - params.slant * world_pos.y) * params.inv_size;
    let inside = 0.5 - max(abs(at.x), abs(at.y));
    let share = textureSampleLevel(map, map_sampler, at + 0.5, 0.0).r;
    return mix(params.beyond, share, smoothstep(0.0, RIM, inside));
}

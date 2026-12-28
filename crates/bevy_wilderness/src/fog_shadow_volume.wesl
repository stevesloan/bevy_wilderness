// Fills one distance slice of the fog shadow volume (`fog_shadow.rs`, and
// `fog_functions.wesl` for its layout): per direction from the viewer, the
// share of the light of the fog out to that distance that the terrain's shadow
// takes. Each slice adds its own stretch of ray to the ones before, carried
// between passes in `carried`.

import bevy_wilderness::fog_functions::{
    HeightFog, fog_shadow_margin, green_depth, layers_along, mist_pooled, pooled_mist, sunlit_between,
    shadow_volume_direction, shadow_volume_reach,
};
import bevy_wilderness::sun_shadow::SunShadowParams;

struct Bake {
    fog: HeightFog,
    shadow: SunShadowParams,
    center: vec3<f32>,
    slice: u32,
    size: vec3<u32>,
    // Stretches the slice's own length of ray is taken in.
    steps: u32,
}

@group(0) @binding(0) var<uniform> bake: Bake;
@group(0) @binding(1) var field: texture_2d<f32>;
@group(0) @binding(2) var field_sampler: sampler;
// The mist's pool (`mist_pool.rs`), read with the field's sampler.
@group(0) @binding(3) var mist_pool: texture_2d<f32>;
// The slices before: r the fog's light the shadow has taken so far, g the shadow
// margin where they ended, b a pooled mist's optical depth to there, a all the
// fog's light so far.
@group(1) @binding(0) var carried: texture_2d<f32>;

// A point under the ground takes its column's margin at the surface
// (`fog_shadow_margin`): a slice reaches past the surface it's read at, and
// what it holds there is filtered into the fog in front. Shaded, it would
// darken the fog over sunlit ground, and lit, brighten it over shaded ground.
fn margin_at(shadow: SunShadowParams, world_pos: vec3<f32>) -> f32 {
    return fog_shadow_margin(field, field_sampler, shadow, world_pos);
}

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32(index >> 1u), f32(index & 1u)) * 2.0;
    return vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
}

// The share of what's behind it that the least fog worth shading hides.
const LEAST_FOG: f32 = 1e-4;

struct Slice {
    @location(0) volume: vec4<f32>,
    @location(1) carried: vec4<f32>,
}

@fragment
fn fragment(@builtin(position) position: vec4<f32>) -> Slice {
    // Adreno corrupts a uniform struct passed by value, so functions get a copy
    // built field by field.
    let fog = HeightFog(
        bake.fog.color,
        bake.fog.density,
        bake.fog.extinction,
        bake.fog.base_height,
        bake.fog.sun_color,
        bake.fog.falloff,
        bake.fog.sun_direction,
        bake.fog.max_distance,
        bake.fog.haze_color,
        bake.fog.molecule_density,
        bake.fog.molecule_extinction,
        bake.fog.molecule_falloff,
        bake.fog.start,
        bake.fog.sun_forward,
        bake.fog.aerosol_density,
        bake.fog.aerosol_falloff,
        bake.fog.shadowed,
        bake.fog.haze_back,
        bake.fog.haze_glow,
        bake.fog.haze_glow_width,
        bake.fog.pool_inv_size,
        bake.fog.pool_steps,
    );
    let shadow = SunShadowParams(
        bake.shadow.inv_world_size,
        bake.shadow.height_bias,
        bake.shadow.penumbra_per_metre,
        bake.shadow.valid,
        bake.shadow.top,
        bake.shadow.clouds,
    );
    let cell = vec2<u32>(position.xy);
    let dir = shadow_volume_direction(cell, bake.size.xy);
    let start = bake.center + dir * fog.start;
    let reach = shadow_volume_reach(fog, shadow);

    let last = f32(bake.size.z - 1u);
    let near = f32(bake.slice - 1u) / last;
    let far = f32(bake.slice) / last;
    var before = reach * near * near;
    var shaded = 0.0;
    var fogged = 0.0;
    var margin_before = 0.0;
    var pooled_before = 0.0;
    if bake.slice == 1u {
        margin_before = margin_at(shadow, start);
    } else {
        let previous = textureLoad(carried, vec2<i32>(cell), 0);
        shaded = previous.r;
        margin_before = previous.g;
        pooled_before = previous.b;
        fogged = previous.a;
    }
    let pooled = mist_pooled(fog) && fog.density > 0.0;
    var shade = 0.0;
    for (var i = 1u; i <= bake.steps; i++) {
        let w = mix(near, far, f32(i) / f32(bake.steps));
        let end = reach * w * w;
        let margin = margin_at(shadow, start + dir * end);
        // In closed form, not from a point: mist is a thin layer, which a
        // stretch's middle can miss.
        var depth = green_depth(fog, layers_along(fog, start.y, before, dir.y));
        let origin_y = start.y + dir.y * before;
        var stretch = green_depth(fog, layers_along(fog, origin_y, end - before, dir.y));
        if pooled {
            // A pool has no closed form from the start: carried, a stretch at
            // a time.
            let mist = pooled_mist(fog, mist_pool, field_sampler, start + dir * before, dir, end - before, 1u);
            depth += pooled_before * fog.extinction.y;
            stretch += mist * fog.extinction.y;
            pooled_before += mist;
        }
        let light = exp(-depth) * (1.0 - exp(-stretch));
        shade = 1.0 - sunlit_between(margin_before, margin);
        fogged += light;
        shaded += light * shade;
        before = end;
        margin_before = margin;
    }
    // With too little fog so far to divide by, the shade here.
    let share = select(shade, shaded / max(fogged, LEAST_FOG), fogged > LEAST_FOG);
    return Slice(vec4<f32>(share, 0.0, 0.0, 1.0), vec4<f32>(shaded, margin_before, pooled_before, fogged));
}

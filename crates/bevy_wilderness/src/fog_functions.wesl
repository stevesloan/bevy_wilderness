// Analytic height fog in exponential layers: mist, and the haze of the air
// itself, molecules and aerosols each thinning at their own height (Crytek/
// Wenzel, with more layers). Imported by the terrain shader and by any material
// that fogs itself, in the lit colour before tonemapping.
//
// The mist can pool in the terrain's gullies instead (`mist_pool.rs`): a map
// holds the surface it fills to, and `fog_layers` reads it along the sight
// line. The functions that take no map give a pooled mist none.

import bevy_wilderness::sun_shadow::{SunShadowParams, MIN_PENUMBRA};

struct HeightFog {
    color: vec3<f32>,         // light the mist scatters toward the eye, cd/m²
    density: f32,             // mist's density at base_height; 0 for none
    extinction: vec3<f32>,    // mist's density's share per channel
    base_height: f32,         // world-Y every layer is measured from
    sun_color: vec3<f32>,     // sunlight reaching the fog, lux
    falloff: f32,             // 1/m mist's density drop per altitude (bigger = thinner, pools in valleys)
    sun_direction: vec3<f32>, // unit, toward the sun
    max_distance: f32,        // saturation distance; also the distance used for sky pixels
    haze_color: vec3<f32>,    // light the haze (molecules and aerosols) scatters toward the eye in every direction, cd/m²
    molecule_density: f32,    // molecules' density at base_height; 0 for none
    molecule_extinction: vec3<f32>, // molecules' density's share per channel
    molecule_falloff: f32,    // 1/m molecules' density drop per altitude
    start: f32,               // m from the eye before any fog
    sun_forward: f32,         // Henyey-Greenstein g of mist and aerosols: 0 scatters sunlight evenly, 1 straight on
    aerosol_density: f32,     // aerosols' density at base_height, every channel alike; 0 for none
    aerosol_falloff: f32,     // 1/m aerosols' density drop per altitude
    shadowed: u32,            // 1 with a fog shadow volume to read; 0 leaves the fog sunlit
    haze_back: vec3<f32>,     // the haze's sunlight past haze_color by cos² to the sun, cd/m²
    haze_glow: vec3<f32>,     // the haze's glow around the sun, by Henyey-Greenstein over its even share, cd/m²
    haze_glow_width: vec3<f32>, // that glow's g per channel
    pool_inv_size: vec2<f32>, // world XZ to the heightmap's uv, uv = xz * this + 0.5; 0 with the mist unpooled
    pool_steps: u32,          // points a sight line reads the pool at
    pool_reach: f32,          // how many times as far as the heightmap the pool's map goes, 1 or over
}

// Whether the mist pools in gullies, its base the pool's map and not base_height.
fn mist_pooled(fog: HeightFog) -> bool {
    return fog.pool_inv_size.x > 0.0;
}

// Whether any layer has density.
fn height_fog_on(fog: HeightFog) -> bool {
    return fog.density + fog.molecule_density + fog.aerosol_density > 0.0;
}

// Optical depth of one exponential layer along a ray of `dist` metres from `origin_y`.
fn layer_depth(density: f32, falloff: f32, base_height: f32, origin_y: f32, dist: f32, dir_y: f32) -> f32 {
    // Clamp both exponents to a finite range: without it a high camera flushes `c`
    // to 0 while a steep down-ray overflows `g` to +inf, and 0·inf = NaN pixels.
    let c = density * exp(clamp(-falloff * (origin_y - base_height), -60.0, 60.0));
    // Optical depth = c·dist·(1-exp(-x))/x, x = dist·dir_y·falloff. Branch on x
    // (not dir_y): far rays make x non-negligible at any dir_y, so a dir_y-only
    // fallback steps at the horizon. (1-exp(-x))/x -> 1 as x -> 0.
    let x = clamp(dist * dir_y * falloff, -60.0, 60.0);
    var g = 1.0;
    if abs(x) >= 1e-4 {
        g = (1.0 - exp(-x)) / x;
    }
    return c * dist * g;
}

// Optical depth of the ray from cam_pos to world_pos past `start`: mist,
// molecules, aerosols. Mist pools low and the air's haze hangs at every
// altitude, its aerosols nearer the ground: no one exponential does all three.
fn height_fog_layers(fog: HeightFog, cam_pos: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let ray = world_pos - cam_pos;
    let d = length(ray);
    let dir_y = ray.y / max(d, 1e-4);
    let skipped = min(fog.start, d);
    let dist = min(d - skipped, fog.max_distance);
    let origin_y = cam_pos.y + dir_y * skipped;
    return layers_along(fog, origin_y, dist, dir_y);
}

// Each layer's optical depth along `dist` metres from `origin_y`, in its own
// units: multiply by its extinction for a channel's. A pooled mist's is 0:
// `fog_layers` has it.
fn layers_along(fog: HeightFog, origin_y: f32, dist: f32, dir_y: f32) -> vec3<f32> {
    return vec3<f32>(
        layer_depth(select(fog.density, 0.0, mist_pooled(fog)), fog.falloff, fog.base_height, origin_y, dist, dir_y),
        layer_depth(fog.molecule_density, fog.molecule_falloff, fog.base_height, origin_y, dist, dir_y),
        layer_depth(fog.aerosol_density, fog.aerosol_falloff, fog.base_height, origin_y, dist, dir_y),
    );
}

// Where `world_xz` is on the pool's map: with a surround the heightmap takes the
// middle two thirds of it, and the country out to `pool_reach` the rest.
fn pool_uv(inv_size: vec2<f32>, reach: f32, world_xz: vec2<f32>) -> vec2<f32> {
    let from_middle = world_xz * inv_size;
    if reach <= 1.0 {
        return from_middle + 0.5;
    }
    let within = 2.0 / 3.0;
    let far = 0.5 * within + (abs(from_middle) - 0.5) * (1.0 - within) / (reach - 1.0);
    return sign(from_middle) * min(abs(from_middle) * within, far) + 0.5;
}

// The pool's surface height, the mist's share, the sun on it and how far each way
// from `world_xz` it lies like that.
fn pool_at(fog: HeightFog, pool: texture_2d<f32>, pool_sampler: sampler, world_xz: vec2<f32>) -> vec4<f32> {
    return pool_read(fog.pool_inv_size, fog.pool_reach, pool, pool_sampler, world_xz);
}

// `pool_at` for a caller that has no copy of the fog to pass.
fn pool_read(
    inv_size: vec2<f32>,
    reach: f32,
    pool: texture_2d<f32>,
    pool_sampler: sampler,
    world_xz: vec2<f32>,
) -> vec4<f32> {
    // Texel centres hold the edges, whatever the sampler does past them.
    let edge = 0.5 / vec2<f32>(textureDimensions(pool));
    let uv = clamp(pool_uv(inv_size, reach, world_xz), edge, 1.0 - edge);
    return textureSampleLevel(pool, pool_sampler, uv, 0.0);
}

// The share of what a droplet scatters that it turns aside; the rest goes on much as
// it was. `mist_pool.rs` lights the pools by the same.
const TURNED: f32 = 0.15;

// Whether `sun_under_mist` has anything to say at `height` in the pool `here`: past this
// the mist over it takes a thousandth of what a wisp would.
fn under_mist(falloff: f32, here: vec4<f32>, height: f32) -> bool {
    return here.y > 0.0 && height < here.x + 7.0 / falloff;
}

// The sun left at `height` in the pool `here` (`pool_at`), `up` the sine of the sun's
// height: in x the share that still comes straight from it, casting shadows, and in y
// the share of its light on level ground that comes down from all over the mist instead.
//
// Half of what a droplet scatters is bent by a few degrees at most, and still the sun
// to a shadow. All that gets down, x and y together, is a cloud's in two streams.
fn sun_under_mist(density: f32, falloff: f32, here: vec4<f32>, height: f32, up: f32) -> vec2<f32> {
    let over = height - here.x;
    let depth = density * here.y * (max(-over, 0.0) + exp(-falloff * max(over, 0.0)) / falloff);
    let sine = max(up, 0.02);
    let straight = exp(-0.5 * depth / sine);
    let turned = TURNED * depth;
    let all = (2.0 / 3.0 + sine + (2.0 / 3.0 - sine) * exp(-turned / sine)) / (4.0 / 3.0 + turned);
    return vec2<f32>(straight, max(all - straight, 0.0));
}

// What `soft` of a sun of `color` (`sun_under_mist`'s y) lights a surface facing `n`
// with, for its albedo to multiply: even over the sky, so by how much of that it faces.
fn soft_sun(color: vec3<f32>, up: f32, soft: f32, n: vec3<f32>) -> vec3<f32> {
    return color * (soft * max(up, 0.0) * (0.5 + 0.5 * n.y) / 3.14159265);
}

// Where along `dist` metres from `origin` toward `dir` a ray is over the pool's
// map: from x to y, empty when y isn't past x.
fn pool_stretch(fog: HeightFog, origin: vec3<f32>, dir: vec3<f32>, dist: f32) -> vec2<f32> {
    let extent = 0.5 * fog.pool_reach / fog.pool_inv_size;
    var t_in = 0.0;
    var t_out = dist;
    let across = vec2<f32>(dir.x, dir.z);
    let start = vec2<f32>(origin.x, origin.z);
    for (var axis = 0; axis < 2; axis++) {
        if abs(across[axis]) < 1e-6 {
            if abs(start[axis]) > extent[axis] {
                return vec2<f32>(0.0);
            }
        } else {
            let a = (-extent[axis] - start[axis]) / across[axis];
            let b = (extent[axis] - start[axis]) / across[axis];
            t_in = max(t_in, min(a, b));
            t_out = min(t_out, max(a, b));
        }
    }
    return vec2<f32>(t_in, t_out);
}

// What one reading of the pool, `here` (`pool_at`) under `height`, gives a ray
// through it: the ray's height over the mist's surface where it comes into what the
// reading speaks for and where it leaves, and the depth of mist it would cross there
// wholly under the surface.
//
// A reading speaks for its own pool and no further: as far each way as the pool is
// wide (the map's w), its surface level. Readings are kilometres apart, and what's
// drawn straight from one to the next would be mist in the open air between a
// valley and a summit, lit like either.
fn pool_reading(fog: HeightFog, here: vec4<f32>, height: f32, dir_y: f32, before: f32, after: f32) -> vec3<f32> {
    let back = min(before, here.w);
    let on = min(after, here.w);
    let over = height - here.x;
    return vec3<f32>(over - dir_y * back, over + dir_y * on, fog.density * here.y * (back + on));
}

// The sun on the mist that's seen at the end of a ray, `before` metres long to `at` in
// the pool `here`: the sun where the ray has gone into the thin top over the surface
// and about as far on as can be seen in there. The sun on the floor behind is not on
// that mist.
fn pool_seen_sun(
    fog: HeightFog,
    pool: texture_2d<f32>,
    pool_sampler: sampler,
    here: vec4<f32>,
    at: vec3<f32>,
    dir: vec3<f32>,
    before: f32,
) -> f32 {
    let under = max(here.x + 2.0 / fog.falloff - at.y, 0.0);
    let back = min(under / max(-dir.y, 1e-3), min(before, here.w));
    let into = 0.7 / max(fog.density * here.y, 1e-5);
    // Every ray to the sky ends clear of the mist, and is spared the fetch.
    if back <= into {
        return here.z;
    }
    return pool_at(fog, pool, pool_sampler, at.xz - dir.xz * (back - into)).z;
}

// The share of its wholly submerged depth a ray crosses between `first` and `last`
// over a pool's surface: 1 under it, where an exponential would thicken without end
// down a deep gully, and thinning by `falloff` above.
fn pool_share(first: vec2<f32>, last: vec2<f32>, falloff: f32) -> vec2<f32> {
    let climb = last - first;
    // Level with the surface the two integrals cancel: the density there does.
    return select(
        (pool_below(last, falloff) - pool_below(first, falloff)) / climb,
        exp(-falloff * max(0.5 * (first + last), vec2<f32>(0.0))),
        abs(climb) < vec2<f32>(0.5),
    );
}

// The integral of a pool's density over height, from its surface to `over`.
fn pool_below(over: vec2<f32>, falloff: f32) -> vec2<f32> {
    return min(over, vec2<f32>(0.0)) + (1.0 - exp(-falloff * max(over, vec2<f32>(0.0)))) / falloff;
}

// A pooled mist's optical depth along `dist` metres from `origin` toward `dir`, and
// in y the sun on what of it is seen from there: the nearer hides the further. The
// pool is read at `steps` points, at least the two ends of the stretch over the map
// and evenly between, and once more for the sun where the far end is in the mist. The
// ends find nearly all of it: a pool lies level between slopes, so a sight line that goes down into
// one ends on its floor.
fn pooled_mist(
    fog: HeightFog,
    pool: texture_2d<f32>,
    pool_sampler: sampler,
    origin: vec3<f32>,
    dir: vec3<f32>,
    dist: f32,
    steps: u32,
) -> vec2<f32> {
    let stretch = pool_stretch(fog, origin, dir, dist);
    if stretch.y <= stretch.x {
        return vec2<f32>(0.0, 1.0);
    }
    let last = max(steps, 2u) - 1u;
    let spacing = (stretch.y - stretch.x) / f32(last);
    var depth = 0.0;
    var through = 1.0;
    var lit = 0.0;
    var sun = 1.0;
    for (var i = 0u; i <= last; i++) {
        let at = origin + dir * (stretch.x + spacing * f32(i));
        let here = pool_at(fog, pool, pool_sampler, at.xz);
        let before = select(0.5 * spacing, 0.0, i == 0u);
        let mist = pool_reading(fog, here, at.y, dir.y, before, select(0.5 * spacing, 0.0, i == last));
        depth += mist.z * pool_share(mist.xx, mist.yy, fog.falloff).x;
        let past = exp(-depth * fog.extinction.y);
        sun = here.z;
        if i == last {
            sun = pool_seen_sun(fog, pool, pool_sampler, here, at, dir, before);
        }
        lit += sun * (through - past);
        through = past;
    }
    return vec2<f32>(depth, select(sun, lit / (1.0 - through), through < 0.999));
}

// `pooled_mist`'s two ends, each a `pool_reading`. Every number is close to straight
// across a triangle, where the depth they give turns sharply at the mist's surface:
// worked out at the corners, and `pool_ray_through` per pixel, the mist keeps its edge.
struct PoolRay {
    // The ray's height over the mist's surface halfway through what the reading speaks
    // for, and how much further up it is at the end of that, both times the falloff.
    middle: vec2<f32>,
    climb: vec2<f32>,
    // The optical depth, in green, of what it would cross there wholly under the surface.
    submerged: vec2<f32>,
    lit: vec2<f32>,
}

fn pool_ray(
    fog: HeightFog,
    pool: texture_2d<f32>,
    pool_sampler: sampler,
    cam_pos: vec3<f32>,
    world_pos: vec3<f32>,
) -> PoolRay {
    let ray = world_pos - cam_pos;
    let d = length(ray);
    let dir = ray / max(d, 1e-4);
    let skipped = min(fog.start, d);
    let origin = cam_pos + dir * skipped;
    let stretch = pool_stretch(fog, origin, dir, min(d - skipped, fog.max_distance));
    let half = (stretch.y - stretch.x) * 0.5;
    if half <= 0.0 {
        return PoolRay(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(1.0));
    }
    let start = origin + dir * stretch.x;
    let end = origin + dir * stretch.y;
    let near = pool_at(fog, pool, pool_sampler, start.xz);
    let far = pool_at(fog, pool, pool_sampler, end.xz);
    let a = pool_reading(fog, near, start.y, dir.y, 0.0, half);
    let b = pool_reading(fog, far, end.y, dir.y, half, 0.0);
    let sun = pool_seen_sun(fog, pool, pool_sampler, far, end, dir, half);
    let first = vec2<f32>(a.x, b.x);
    let last = vec2<f32>(a.y, b.y);
    return PoolRay(
        0.5 * fog.falloff * (first + last),
        0.5 * fog.falloff * (last - first),
        vec2<f32>(a.z, b.z) * fog.extinction.y,
        vec2<f32>(near.z, sun),
    );
}

// The optical depth, in green, of each of a `PoolRay`'s readings: `pool_share`, in
// heights already times the falloff.
fn pool_ray_depths(middle: vec2<f32>, climb: vec2<f32>, submerged: vec2<f32>) -> vec2<f32> {
    // Level with the surface the integral's two ends would cancel. A little apart, they
    // give the density there.
    let half = max(abs(climb), vec2<f32>(0.05));
    return submerged * (pool_ray_below(middle + half) - pool_ray_below(middle - half)) / (2.0 * half);
}

// `pool_below`, but for a constant that a difference of two loses.
fn pool_ray_below(over: vec2<f32>) -> vec2<f32> {
    return min(over, vec2<f32>(0.0)) - exp(-max(over, vec2<f32>(0.0)));
}

// How much of what's behind a `PoolRay`'s mist gets through it: alike in every channel,
// droplets being far larger than any wavelength.
fn pool_ray_through(middle: vec2<f32>, climb: vec2<f32>, submerged: vec2<f32>) -> f32 {
    let depths = pool_ray_depths(middle, climb, submerged);
    return exp(-(depths.x + depths.y));
}

// The sun on a `PoolRay`'s mist, as `pooled_mist`'s.
fn pool_ray_lit(ray: PoolRay) -> f32 {
    let through = exp(-pool_ray_depths(ray.middle, ray.climb, ray.submerged));
    let light = vec2<f32>(1.0 - through.x, through.x * (1.0 - through.y));
    return (dot(ray.lit, light) + 1e-4 * ray.lit.y) / (light.x + light.y + 1e-4);
}

// `height_fog_layers` with the mist's pool to read: every layer, pooled or not, and
// the sun on a pooled mist (`mist_sunlit`).
fn fog_layers(
    fog: HeightFog,
    pool: texture_2d<f32>,
    pool_sampler: sampler,
    cam_pos: vec3<f32>,
    world_pos: vec3<f32>,
) -> vec4<f32> {
    var layers = vec4<f32>(height_fog_layers(fog, cam_pos, world_pos), 1.0);
    if mist_pooled(fog) && fog.density > 0.0 {
        let ray = world_pos - cam_pos;
        let d = length(ray);
        let dir = ray / max(d, 1e-4);
        let skipped = min(fog.start, d);
        let dist = min(d - skipped, fog.max_distance);
        let pooled = pooled_mist(fog, pool, pool_sampler, cam_pos + dir * skipped, dir, dist, fog.pool_steps);
        layers.x = pooled.x;
        layers.w = pooled.y;
    }
    return layers;
}

// `layers`' optical depth in green, the channel visibility is quoted for.
fn green_depth(fog: HeightFog, layers: vec3<f32>) -> f32 {
    return layers.x * fog.extinction.y + layers.y * fog.molecule_extinction.y + layers.z;
}

// How much of what's behind the fog survives it, per channel.
fn height_fog_transmittance(fog: HeightFog, cam_pos: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let layers = height_fog_layers(fog, cam_pos, world_pos);
    return exp(-layers.x * fog.extinction - layers.y * fog.molecule_extinction - vec3<f32>(layers.z));
}

// The phase function past its even share: the even share is in `color`, what's
// left is the brightening around the sun.
const EVEN_SHARE: f32 = 0.07957747; // 1 / 4π

// Droplets (Henyey-Greenstein): a strong glow toward the sun.
fn forward_glow(cos_sun: f32, g: f32) -> f32 {
    let phase = EVEN_SHARE * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cos_sun, 1.5);
    return max(phase - EVEN_SHARE, 0.0);
}

// The light the mist scatters toward the eye at `cos_sun` from the sun, with
// `sunlit` of it reached by the sun.
fn mist_light(fog: HeightFog, cos_sun: f32, sunlit: f32) -> vec3<f32> {
    let even = max(fog.color - (1.0 - sunlit) * fog.sun_color * EVEN_SHARE, vec3<f32>(0.0));
    return even + fog.sun_color * forward_glow(cos_sun, fog.sun_forward) * sunlit;
}

// The sun on the mist along a ray: a pooled mist's is in its map, shaded by the
// terrain and by itself, and any other has the share `fog_sunlit_share` gives.
fn mist_sunlit(fog: HeightFog, layers: vec4<f32>, sunlit: f32) -> f32 {
    return select(sunlit, layers.w, mist_pooled(fog));
}

// The light the haze scatters toward the eye at `cos_sun` from the sun: far
// off, the sky's horizon that way. With `sunlit` of it reached by the sun.
fn haze_light(fog: HeightFog, cos_sun: f32, sunlit: f32) -> vec3<f32> {
    let g = fog.haze_glow_width;
    let glow = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cos_sun, vec3<f32>(1.5));
    return fog.haze_color + (fog.haze_back * cos_sun * cos_sun + fog.haze_glow * glow) * sunlit;
}

// The integral of the sun's share over a shadow margin, where the share ramps
// from 0 at -1 to 1 at 1 (`sun_shadow_margin`).
fn sunlit_integral(margin: f32) -> f32 {
    if margin <= -1.0 {
        return 0.0;
    }
    if margin >= 1.0 {
        return margin;
    }
    return (margin + 1.0) * (margin + 1.0) * 0.25;
}

// The sun's share along a stretch of ray whose margin runs linearly from `a` to
// `b`. Taking it over the stretch rather than at its ends is what keeps the fog
// from banding: the share moves smoothly as a shadow's edge passes a sample
// point, where the points' own 0 or 1 would step together across the screen.
fn sunlit_between(a: f32, b: f32) -> f32 {
    if abs(b - a) < 1e-3 {
        return clamp(0.25 * (a + b) + 0.5, 0.0, 1.0);
    }
    return (sunlit_integral(b) - sunlit_integral(a)) / (b - a);
}

// The fog shadow volume (`fog_shadow.rs`): around the viewer, for each
// direction and distance, the share of the light of the fog between that the
// terrain's shadow takes. A share, not the light taken: a pixel would have to
// divide that by its own fog, exact where the volume is filtered and its pooled
// mist read at fewer points, and the difference streaks the mist's top.
// World-aligned, so turning the head changes nothing in it, and both eyes read
// the one volume. x is the azimuth, wrapping; y the elevation, straight down to
// straight up, its rows closest together at the horizon; z the distance, as the
// root of its share of `shadow_volume_reach`, so slices are thin near the eye.
// A texel's distance is the same in every direction: were it a share of each
// ray's own length to the ground or the field's edge, neighbouring rows would
// hold different distances at one z, and filtering between them terraces.

// Share of the rows' spacing kept at the horizon, against a spacing even in
// the ray's height: smaller packs more rows there.
const VOLUME_HORIZON: f32 = 0.25;

// A direction's row, -1 straight down to 1 straight up.
fn shadow_volume_row(dir_y: f32) -> f32 {
    let a = VOLUME_HORIZON;
    let s = (sqrt(a * a + 4.0 * (1.0 - a) * abs(dir_y)) - a) / (2.0 * (1.0 - a));
    return sign(dir_y) * min(s, 1.0);
}

// `shadow_volume_row`'s inverse.
fn shadow_volume_dir_y(row: f32) -> f32 {
    return row * (VOLUME_HORIZON + (1.0 - VOLUME_HORIZON) * abs(row));
}

// The direction of the volume's cell (`column`, `row`) of `size`.
fn shadow_volume_direction(cell: vec2<u32>, size: vec2<u32>) -> vec3<f32> {
    let azimuth = ((f32(cell.x) + 0.5) / f32(size.x) - 0.5) * 6.2831853;
    let y = shadow_volume_dir_y(f32(cell.y) / f32(size.y - 1u) * 2.0 - 1.0);
    let flat = sqrt(max(1.0 - y * y, 0.0));
    return vec3<f32>(flat * cos(azimuth), y, flat * sin(azimuth));
}

// How far from the fog's start the volume reaches, the terrain's width: past
// it the fog counts as sunlit.
fn shadow_volume_reach(fog: HeightFog, params: SunShadowParams) -> f32 {
    return max(min(fog.max_distance, 1.0 / max(params.inv_world_size, 1e-9)), 1e-3);
}

// How far `world_pos` is above the terrain's shadow ceiling, in penumbra
// half-widths, as `sun_shadow_margin`, with a point under its column's ground
// taken at the surface: a lit column's ground is exactly at its ceiling, the
// penumbra's midpoint, and the lift takes it into full sun, as
// `ground_sun_at`. Large outside the field.
fn fog_shadow_margin(
    field: texture_2d<f32>,
    field_sampler: sampler,
    params: SunShadowParams,
    world_pos: vec3<f32>,
) -> f32 {
    let uv = world_pos.xz * params.inv_world_size + 0.5;
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return 1e3;
    }
    let field_sample = textureSampleLevel(field, field_sampler, uv, 0.0);
    let penumbra = max(field_sample.g * params.penumbra_per_metre, MIN_PENUMBRA);
    let above = world_pos.y - (field_sample.r + params.height_bias);
    return max(above, 2.0 * MIN_PENUMBRA - field_sample.b) / penumbra;
}

// The share of the fog's light between cam_pos and world_pos that the sun
// reaches, but for a pooled mist's (`mist_sunlit`), from the fog shadow volume, in green, the channel visibility is
// quoted for. `layers` are the ray's, from `fog_layers` or `height_fog_layers`.
// The volume is centred on the viewer and read as if on cam_pos: an eye's few
// centimetres from it don't show in fog that starts metres away.
// `volume_sampler` must be linear and repeat in x. 1 with no volume: without
// one, the fog's parameters carry the terrain's shade as a whole
// (`HeightFog::seen_from`).
fn fog_sunlit_share(
    fog: HeightFog,
    volume: texture_3d<f32>,
    volume_sampler: sampler,
    params: SunShadowParams,
    cam_pos: vec3<f32>,
    world_pos: vec3<f32>,
    layers: vec3<f32>,
) -> f32 {
    if fog.shadowed == 0u || params.valid < 0.5 {
        return 1.0;
    }
    let ray = world_pos - cam_pos;
    let d = length(ray);
    let dir = ray / max(d, 1e-4);
    let skipped = min(fog.start, d);
    let dist = min(d - skipped, fog.max_distance);
    let reach = shadow_volume_reach(fog, params);
    let size = vec3<f32>(textureDimensions(volume));
    // The first slice is the fog's start, with no fog yet to be shaded: nearer
    // than the second, what that holds.
    let along = max(sqrt(min(dist / reach, 1.0)), 1.0 / (size.z - 1.0));
    // Texel centres hold the first and last row and slice; the azimuth wraps.
    let at = vec3<f32>(
        atan2(dir.z, dir.x) / 6.2831853 + 0.5,
        (shadow_volume_row(dir.y) * 0.5 + 0.5) * (size.y - 1.0) / size.y + 0.5 / size.y,
        along * (size.z - 1.0) / size.z + 0.5 / size.z,
    );
    var shaded = textureSampleLevel(volume, volume_sampler, at, 0.0).r;
    if dist > reach {
        // Of the fog out to `reach`, and past it none is shaded.
        let near = layers_along(fog, cam_pos.y + dir.y * skipped, reach, dir.y);
        let mist = select(layers.x, 0.0, mist_pooled(fog));
        let total = 1.0 - exp(-green_depth(fog, vec3<f32>(mist, layers.yz)));
        shaded *= min((1.0 - exp(-green_depth(fog, near))) / max(total, 1e-6), 1.0);
    }
    return 1.0 - shaded;
}

// `color`, exposed by `exposure`, as seen from cam_pos through the fog to world_pos.
fn apply_height_fog(
    fog: HeightFog,
    color: vec3<f32>,
    cam_pos: vec3<f32>,
    world_pos: vec3<f32>,
    exposure: f32,
) -> vec3<f32> {
    return apply_height_fog_lit(fog, color, cam_pos, world_pos, exposure, 1.0);
}

// `apply_height_fog_lit` through `layers` already worked out for the ray
// (`fog_layers`).
fn apply_fog_layers(
    fog: HeightFog,
    layers: vec4<f32>,
    color: vec3<f32>,
    cam_pos: vec3<f32>,
    world_pos: vec3<f32>,
    exposure: f32,
    sunlit: f32,
) -> vec3<f32> {
    let veil = fog_veil(fog, layers, cam_pos, world_pos, exposure, sunlit);
    return color * veil.transmittance + veil.light;
}

// What the fog along a ray does to whatever is behind it.
struct FogVeil {
    // The share that gets through, per channel.
    transmittance: vec3<f32>,
    // The light the fog adds, exposed.
    light: vec3<f32>,
}

// `apply_fog_layers` before it has a colour to fog: smooth enough to work out at
// a small triangle's corners, unless the mist is pooled. That turns sharply
// where the ground rises through its surface.
fn fog_veil(
    fog: HeightFog,
    layers: vec4<f32>,
    cam_pos: vec3<f32>,
    world_pos: vec3<f32>,
    exposure: f32,
    sunlit: f32,
) -> FogVeil {
    let cos_sun = dot(normalize(world_pos - cam_pos), fog.sun_direction);
    return veil_of(
        layers.x * fog.extinction,
        layers.y * fog.molecule_extinction + vec3<f32>(layers.z),
        mist_light(fog, cos_sun, mist_sunlit(fog, layers, sunlit)),
        haze_light(fog, cos_sun, sunlit),
        exposure,
    );
}

// The veil of a mist and a haze of these optical depths, each scattering its own
// light toward the eye.
fn veil_of(mist: vec3<f32>, haze: vec3<f32>, mist_light: vec3<f32>, haze_light: vec3<f32>, exposure: f32) -> FogVeil {
    // Beer-Lambert per channel: what's behind the fog fades, and what the fog
    // scatters toward the eye takes its place in the same measure.
    let depth = mist + haze;
    let transmittance = exp(-depth);
    // Each layer lends the ray its light in proportion to the depth it adds.
    let scattered = (mist * mist_light + haze * haze_light) / max(depth, vec3<f32>(1e-30));
    return FogVeil(transmittance, scattered * exposure * (1.0 - transmittance));
}

// `apply_height_fog` with `sunlit` of the fog reached by the sun
// (`fog_sunlit_share`): the rest keeps only the sky's light.
fn apply_height_fog_lit(
    fog: HeightFog,
    color: vec3<f32>,
    cam_pos: vec3<f32>,
    world_pos: vec3<f32>,
    exposure: f32,
    sunlit: f32,
) -> vec3<f32> {
    let layers = vec4<f32>(height_fog_layers(fog, cam_pos, world_pos), 1.0);
    return apply_fog_layers(fog, layers, color, cam_pos, world_pos, exposure, sunlit);
}

// Composites the terrain splat into one rectangle of a texture-clipmap level:
// albedo + cavity into the first target, octahedral normal + roughness into the
// second, the layers' weights into the third. Drawn as a fullscreen triangle
// clipped by the viewport to the rectangle's slots in the level's array layer;
// see `vt.rs`.
//
// A fragment's world XZ is linear in its framebuffer position (`draw`), so the
// derivatives the layer samples take span one level texel (plus the height it
// climbs, on a side projection): every level is prefiltered at its own density.

@if(VT_LIT) import bevy_wilderness::sun_shadow::{SunShadowParams, ground_sun_at, sun_visibility_at, MIN_PENUMBRA};
@if(VT_LIT) import bevy_wilderness::fog_functions::{pool_read, soft_sun, sun_under_mist};
import bevy_wilderness::cloud_shadow::{CloudShadowParams, cloud_share};
import bevy_wilderness::surround::{Surround, heightmap_holds, surround_detail_weight, surround_height, surround_read, surround_texel_size};

@group(0) @binding(0) var heightmap_texture: texture_2d<f32>;
@group(0) @binding(1) var albedo_array: texture_2d_array<f32>;
@group(0) @binding(2) var albedo_sampler: sampler;
@group(0) @binding(3) var normal_array: texture_2d_array<f32>;
@group(0) @binding(4) var normal_sampler: sampler;
@group(0) @binding(5) var orm_array: texture_2d_array<f32>;
@group(0) @binding(6) var orm_sampler: sampler;
@group(0) @binding(7) var<uniform> params: TerrainParams;
@group(0) @binding(8) var<uniform> terrain: CompositeTerrain;
@group(0) @binding(9) var mask_texture: texture_2d<f32>;
// The surround, a slice per layer: its heights, the sun reaching its ground
// (r) and its masks. Stand-ins where the clipmap has none.
@group(0) @binding(10) var surround_texture: texture_2d_array<f32>;
@group(0) @binding(11) var surround_sun_texture: texture_2d_array<f32>;
@group(0) @binding(12) var surround_mask_texture: texture_2d_array<f32>;
@group(0) @binding(13) var cloud_map: texture_2d<f32>;
@group(1) @binding(0) var<uniform> draw: CompositeDraw;

// `VT_LIT` (`TerrainShading::Simple`): the texel is written lit, as the main
// pass's simple shading would light it, so the main pass reads its light from
// here rather than working it out per pixel. Mirrors that shading: keep them in
// step, as the main pass's lit fallbacks still use its own.
@if(VT_LIT) @group(2) @binding(0) var<uniform> light: CompositeLight;
@if(VT_LIT) @group(2) @binding(1) var sun_shadow_field: texture_2d<f32>;
@if(VT_LIT) @group(2) @binding(2) var baked_light_atlas: texture_2d<f32>;
@if(VT_LIT) @group(2) @binding(3) var light_sampler: sampler;
@if(VT_LIT) @group(2) @binding(4) var mist_pool: texture_2d<f32>;

// Matches `BakedRegionGpu`.
@if(VT_LIT)
struct BakedRegion {
    world: vec4<f32>,
    color: vec4<f32>,
    direction: vec4<f32>,
}
// Matches `BakedLightParams`.
@if(VT_LIT)
struct BakedLight {
    count: u32,
    exposure: f32,
    sky_luminance: f32,
    patch_fade: f32,
    regions: array<BakedRegion, 8>,
}
// Matches `CompositeMist` in `vt.rs`.
@if(VT_LIT)
struct CompositeMist {
    inv_size: vec2<f32>,
    reach: f32,
    // 0 for none.
    density: f32,
    falloff: f32,
}
// Matches `CompositeLight` in `vt.rs`.
@if(VT_LIT)
struct CompositeLight {
    sun_color: vec4<f32>,
    sun_direction: vec4<f32>,
    ambient: vec4<f32>,
    sun_shadow: SunShadowParams,
    baked: BakedLight,
    mist: CompositeMist,
}

struct TerrainParams {
    tiling_scale: vec4<f32>,
    height_blend: vec4<f32>,
    roughness: vec4<f32>,
    normal_strength: vec4<f32>,
    slope_min: vec4<f32>,
    slope_max: vec4<f32>,
    slope_blend: vec4<f32>,
    height_min: vec4<f32>,
    height_max: vec4<f32>,
    height_range_blend: vec4<f32>,
    cavity_min: vec4<f32>,
    cavity_max: vec4<f32>,
    cavity_blend: vec4<f32>,
    // Negative = no mask rule.
    mask_channel: vec4<f32>,
    mask_min: vec4<f32>,
    mask_max: vec4<f32>,
    mask_blend: vec4<f32>,
    // Per mask channel: albedo multiplier (rgb), strength (w).
    mask_tint: array<vec4<f32>, 4>,
    // Per mask channel: ramp start (x), end (y).
    mask_tint_range: array<vec4<f32>, 4>,
    layer_count: u32,
}

// Matches `CompositeTerrain` in `vt/render.rs`.
struct CompositeTerrain {
    minmax: vec2<f32>,
    // Heightmap texel size, metres.
    texel_size: f32,
    // 1 = looping terrain: heightmap reads wrap toroidally.
    looping: u32,
    // 0 = no masks: the mask binding holds a stand-in, and reads are 0.
    has_masks: u32,
    // 1 = a surround lies past the heightmap, described by `surround`.
    has_surround: u32,
    // 0 = that binding holds a stand-in: the surround is in full sun, or has
    // no masks.
    has_surround_sun: u32,
    has_surround_masks: u32,
    surround: Surround,
    clouds: CloudShadowParams,
}

// Matches `CompositeDraw` in `vt/render.rs`.
struct CompositeDraw {
    // World XZ of framebuffer (0, 0) in this layer for this draw.
    origin: vec2<f32>,
    // The level's texel size, metres.
    texel: f32,
    _pad: f32,
}

fn band(x: f32, lo: f32, hi: f32, blend: f32) -> f32 {
    let up = smoothstep(lo - blend, lo, x);
    let down = 1.0 - smoothstep(hi, hi + blend, x);
    return up * down;
}

const MAX_LAYERS: u32 = 4u;

// How far below the highest layer another still shows, and how far below it the
// weights still record it. Both match `terrain.wesl`.
const COMPOSITE_DEPTH: f32 = 0.2;
const SHARE_DEPTH: f32 = 1.0;

struct SplatResult {
    color: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
    // How near each layer came to winning the height blend, summing to 1, for
    // the main pass to draw the materials itself up close.
    weights: vec4<f32>,
}

fn heightmap_uv(world_xz: vec2<f32>) -> vec2<f32> {
    let texture_size = vec2<f32>(textureDimensions(heightmap_texture));
    return world_xz / (texture_size * terrain.texel_size) + 0.5;
}

fn load_height_texel(p: vec2<i32>, size: vec2<i32>) -> f32 {
    var idx = clamp(p, vec2(0), size - 1);
    if terrain.looping != 0u {
        idx = ((p % size) + size) % size;
    }
    return textureLoad(heightmap_texture, idx, 0).r;
}

fn height_bilinear(uv: vec2<f32>) -> f32 {
    let tex_size = vec2<i32>(textureDimensions(heightmap_texture));
    let pos = uv * vec2<f32>(tex_size);
    let p0 = vec2<i32>(floor(pos));
    let f = pos - floor(pos);
    let h00 = load_height_texel(p0, tex_size);
    let h10 = load_height_texel(p0 + vec2(1, 0), tex_size);
    let h01 = load_height_texel(p0 + vec2(0, 1), tex_size);
    let h11 = load_height_texel(p0 + vec2(1, 1), tex_size);
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

// The masks cover the heightmap's extent at their own resolution. Read with
// textureLoad, so by hand: bilinear, wrapping on looping terrain.
fn mask_at(world_xz: vec2<f32>) -> vec4<f32> {
    // The masks stop at the heightmap's edge, giving way there to the
    // surround's own.
    let weight = detail_weight(world_xz);
    var beyond = vec4<f32>(0.0);
    if weight < 1.0 && terrain.has_surround_masks != 0u {
        let size = vec2<f32>(textureDimensions(surround_texture));
        beyond = surround_read(surround_mask_texture, terrain.surround, size, world_xz, 0.5);
    }
    if weight <= 0.0 {
        return beyond;
    }
    return mix(beyond, mask_bilinear(world_xz), weight);
}

fn mask_bilinear(world_xz: vec2<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(mask_texture));
    let pos = heightmap_uv(world_xz) * vec2<f32>(size) - 0.5;
    let p0 = vec2<i32>(floor(pos));
    let f = pos - floor(pos);
    let m00 = load_mask_texel(p0, size);
    let m10 = load_mask_texel(p0 + vec2(1, 0), size);
    let m01 = load_mask_texel(p0 + vec2(0, 1), size);
    let m11 = load_mask_texel(p0 + vec2(1, 1), size);
    return mix(mix(m00, m10, f.x), mix(m01, m11, f.x), f.y);
}

fn load_mask_texel(p: vec2<i32>, size: vec2<i32>) -> vec4<f32> {
    var idx = clamp(p, vec2(0), size - 1);
    if terrain.looping != 0u {
        idx = ((p % size) + size) % size;
    }
    return textureLoad(mask_texture, idx, 0);
}

// The heightmap's say in the ground's masks and sun at `world_xz`.
fn detail_weight(world_xz: vec2<f32>) -> f32 {
    if terrain.has_surround == 0u {
        return 1.0;
    }
    let half = 0.5 * terrain.texel_size * vec2<f32>(textureDimensions(heightmap_texture));
    return surround_detail_weight(terrain.surround, half, world_xz);
}

// Whether the heightmap gives the height at `world_xz`, not the surround.
// Matches `in_heightmap` in `terrain.wesl`.
fn in_heightmap(world_xz: vec2<f32>) -> bool {
    if terrain.has_surround == 0u {
        return true;
    }
    let half = 0.5 * terrain.texel_size * vec2<f32>(textureDimensions(heightmap_texture));
    return heightmap_holds(half, terrain.texel_size, world_xz);
}

// Matches `base_height_at` in `terrain.wesl`.
fn terrain_height(world_xz: vec2<f32>) -> f32 {
    if !in_heightmap(world_xz) {
        return surround_height(surround_texture, terrain.surround, world_xz);
    }
    let h = height_bilinear(heightmap_uv(world_xz));
    return h * (terrain.minmax.y - terrain.minmax.x) + terrain.minmax.x;
}

// The spacing of the heights behind `world_xz`, metres: the heightmap's
// texel, or the surround's past it.
fn height_texel_at(world_xz: vec2<f32>) -> f32 {
    if in_heightmap(world_xz) {
        return terrain.texel_size;
    }
    return surround_texel_size(surround_texture, terrain.surround, world_xz);
}

// The sun reaching the surround's ground at `world_xz`, past its own hills and the
// clouds, 0 to 1.
fn surround_sun(world_xz: vec2<f32>) -> f32 {
    let clouds = CloudShadowParams(terrain.clouds.slant, terrain.clouds.inv_size, terrain.clouds.beyond);
    let ground = vec3<f32>(world_xz.x, terrain_height(world_xz), world_xz.y);
    let share = cloud_share(cloud_map, albedo_sampler, clouds, ground);
    if terrain.has_surround_sun == 0u {
        return share;
    }
    let size = vec2<f32>(textureDimensions(surround_texture));
    return share * surround_read(surround_sun_texture, terrain.surround, size, world_xz, 0.0).r;
}

// Central differences across `step` metres. A coarse level passes its own texel
// size, so its normal is the slope averaged over the texel rather than a point
// sample of the full-resolution heightmap, which would alias.
fn geo_normal(world_xz: vec2<f32>, step: f32) -> vec3<f32> {
    let h_r = terrain_height(world_xz + vec2(step, 0.0));
    let h_l = terrain_height(world_xz - vec2(step, 0.0));
    let h_t = terrain_height(world_xz + vec2(0.0, step));
    let h_b = terrain_height(world_xz - vec2(0.0, step));
    let dh_dx = (h_r - h_l) / (2.0 * step);
    let dh_dy = (h_t - h_b) / (2.0 * step);
    return normalize(vec3(-dh_dx, 1.0, -dh_dy));
}

// Curvature as a depression angle: <0.5 concave, >0.5 convex, 0.5 flat.
fn cavity_at(world_xz: vec2<f32>, origin_h: f32) -> f32 {
    const CAVITY_RING_TAPS = 8;
    const CAVITY_SATURATION = 0.2679;  // tan(15°)
    let r = max(2.0 * terrain.texel_size, 16.0);
    var ring = 0.0;
    for (var k = 0; k < CAVITY_RING_TAPS; k++) {
        let a = f32(k) * (6.2831853 / f32(CAVITY_RING_TAPS));
        ring += terrain_height(world_xz + vec2<f32>(cos(a), sin(a)) * r);
    }
    let depression = (ring / f32(CAVITY_RING_TAPS) - origin_h) / r;
    return clamp(0.5 - 0.5 * depression / CAVITY_SATURATION, 0.0, 1.0);
}

// --- Stochastic hex tiling (Mikkelsen) ---

// In integers, as every cell around a corner works its offset out again: a hash
// that rounds differently in one of them cuts the texture along that cell's edge.
fn hex_hash(corner: vec2<f32>) -> vec2<f32> {
    let c = bitcast<vec2<u32>>(vec2<i32>(corner)) * vec2<u32>(0x8da6b343u, 0xd8163841u);
    var h = c.x ^ c.y;
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h ^= h >> 16u;
    return vec2<f32>(f32(h & 0xffffu), f32(h >> 16u)) / 65536.0;
}

fn triangle_grid(
    uv: vec2<f32>,
    w: ptr<function, vec3<f32>>,
    v1: ptr<function, vec2<f32>>,
    v2: ptr<function, vec2<f32>>,
    v3: ptr<function, vec2<f32>>,
) {
    // Cells span ~1 texture repeat: smaller ones speckle under minification,
    // larger ones show repetition.
    let skewed = vec2<f32>(uv.x - 0.57735027 * uv.y, 1.15470054 * uv.y);
    let base = floor(skewed);
    let f = fract(skewed);
    let fz = 1.0 - f.x - f.y;
    let s = step(0.0, -fz);
    let s2 = 2.0 * s - 1.0;
    *w = vec3<f32>(-fz * s2, s - f.y * s2, s - f.x * s2);
    *v1 = base + vec2<f32>(s, s);
    *v2 = base + vec2<f32>(s, 1.0 - s);
    *v3 = base + vec2<f32>(1.0 - s, s);
}

fn hex_sample(
    tex: texture_2d_array<f32>,
    samp: sampler,
    layer: u32,
    uv: vec2<f32>,
    ddx: vec2<f32>,
    ddy: vec2<f32>,
) -> vec4<f32> {
    var w: vec3<f32>;
    var v1: vec2<f32>;
    var v2: vec2<f32>;
    var v3: vec2<f32>;
    triangle_grid(uv, &w, &v1, &v2, &v3);
    // Per-cell offsets break implicit derivatives, hence the explicit ones.
    let c1 = textureSampleGrad(tex, samp, uv + hex_hash(v1), layer, ddx, ddy);
    let c2 = textureSampleGrad(tex, samp, uv + hex_hash(v2), layer, ddx, ddy);
    let c3 = textureSampleGrad(tex, samp, uv + hex_hash(v3), layer, ddx, ddy);
    // Sharpened weights keep transitions crisp (no ghosting).
    let ws = pow(w, vec3<f32>(7.0)) + vec3<f32>(1e-6);
    let wn = ws / (ws.x + ws.y + ws.z);
    return c1 * wn.x + c2 * wn.y + c3 * wn.z;
}

// --- Biplanar projection ---
// Layer textures project along whichever of X, Y and Z the surface faces most,
// so cliffs don't smear a top-down projection down their faces. Weights are
// zero below |n| = 0.5 on an axis, so at most two projections are sampled
// except in a sliver around the diagonal; flat ground pays for the top one only.
// Mirrored in `terrain.wesl` for the near overlay: keep the two in step, or the
// overlay won't line up with the surface it details.

const BIPLANAR_SHARPNESS: f32 = 4.0;

fn projection_weights(n: vec3<f32>) -> vec3<f32> {
    let w = pow(clamp((abs(n) - 0.5) * 2.0, vec3(0.0), vec3(1.0)), vec3(BIPLANAR_SHARPNESS));
    return w / (w.x + w.y + w.z);
}

// Columns: the world directions of a projection's u and v, then its axis. The
// side projections run v down the world, so textures stand upright on cliffs.
fn projection_basis(k: u32) -> mat3x3<f32> {
    if k == 0u {
        return mat3x3<f32>(vec3(0.0, 0.0, 1.0), vec3(0.0, -1.0, 0.0), vec3(1.0, 0.0, 0.0));
    }
    if k == 1u {
        return mat3x3<f32>(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0));
    }
    return mat3x3<f32>(vec3(1.0, 0.0, 0.0), vec3(0.0, -1.0, 0.0), vec3(0.0, 0.0, 1.0));
}

// Whiteout blend of an OpenGL tangent-space normal (x along the projection's u,
// y against its v, as texture rows run down) onto the surface normal `n`. Correct on either side of the axis, so the
// side projections need no mirroring.
fn whiteout(tn: vec3<f32>, n: vec3<f32>, b: mat3x3<f32>) -> vec3<f32> {
    return b[0] * (tn.x + dot(n, b[0]))
        + b[1] * (dot(n, b[1]) - tn.y)
        + b[2] * (abs(tn.z) * dot(n, b[2]));
}

// A step or two of the heightmap in a steep face can lie flat enough for grass
// or snow, but drawn from above and seen from the side each is a drip. The
// layers' slope is no gentler than the ground's this many metres either side, less
// the slack that lets a real ledge or a cliff's edge keep its own.
// `shared::surface` in the game places footsteps by the same rule.
const LEDGE: f32 = 6.0;
const LEDGE_SLACK: f32 = 0.21;

fn layer_slope(world_xz: vec2<f32>, normal: vec3<f32>, step: f32) -> f32 {
    let slope = acos(clamp(normal.y, -1.0, 1.0));
    if step >= LEDGE {
        return slope;
    }
    return max(slope, acos(clamp(geo_normal(world_xz, LEDGE).y, -1.0, 1.0)) - LEDGE_SLACK);
}

fn splat_terrain(
    p: vec3<f32>,
    dp_dx: vec3<f32>,
    dp_dy: vec3<f32>,
    normal: vec3<f32>,
    slope: f32,
    cavity: f32,
) -> SplatResult {
    let height = p.y;

    var w = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var masks = vec4<f32>(0.0);
    if terrain.has_masks != 0u {
        masks = mask_at(p.xz);
    }
    for (var i = 0u; i < MAX_LAYERS; i++) {
        if i >= params.layer_count {
            continue;
        }
        w[i] = band(slope, params.slope_min[i], params.slope_max[i], params.slope_blend[i])
             * band(height, params.height_min[i], params.height_max[i], params.height_range_blend[i])
             * band(cavity, params.cavity_min[i], params.cavity_max[i], params.cavity_blend[i]);
        let ch = params.mask_channel[i];
        if ch >= 0.0 {
            w[i] *= band(masks[u32(ch)], params.mask_min[i], params.mask_max[i], params.mask_blend[i]);
        }
    }

    let wsum = w[0] + w[1] + w[2] + w[3];
    if wsum < 1e-4 {
        w[0] = 1.0;
    } else {
        for (var i = 0u; i < MAX_LAYERS; i++) {
            w[i] = w[i] / wsum;
        }
    }

    let pw = projection_weights(normal);
    var colors = array<vec3<f32>, 4>();
    var normals = array<vec3<f32>, 4>();
    var orms = array<vec3<f32>, 4>();
    var scores = array<f32, 4>();
    var maxs = -1e9;
    for (var i = 0u; i < MAX_LAYERS; i++) {
        // A layer the rules exclude can't win the height blend below, so its
        // samples are skipped.
        if w[i] <= 1e-4 {
            scores[i] = -1e9;
            continue;
        }
        var a = vec4<f32>(0.0);
        var n = vec3<f32>(0.0);
        var o = vec3<f32>(0.0);
        for (var k = 0u; k < 3u; k++) {
            if pw[k] <= 0.0 {
                continue;
            }
            let b = projection_basis(k);
            let puv = vec2<f32>(dot(p, b[0]), dot(p, b[1]));
            let pdx = vec2<f32>(dot(dp_dx, b[0]), dot(dp_dx, b[1]));
            let pdy = vec2<f32>(dot(dp_dy, b[0]), dot(dp_dy, b[1]));
            let s = 1.0 / params.tiling_scale[i];
            a += hex_sample(albedo_array, albedo_sampler, i, puv * s, pdx * s, pdy * s) * pw[k];
            let tn = hex_sample(normal_array, normal_sampler, i, puv * s, pdx * s, pdy * s).xyz * 2.0 - 1.0;
            n += whiteout(vec3<f32>(tn.xy * params.normal_strength[i], tn.z), normal, b) * pw[k];
            o += hex_sample(orm_array, orm_sampler, i, puv * s, pdx * s, pdy * s).rgb * pw[k];
        }
        colors[i] = a.rgb;
        normals[i] = normalize(n);
        orms[i] = o;
        scores[i] = w[i] + a.a * params.height_blend[i];
        maxs = max(maxs, scores[i]);
    }

    var rgb = vec3<f32>(0.0);
    var nsum = vec3<f32>(0.0);
    var orm = vec3<f32>(0.0);
    var rough = 0.0;
    var bsum = 0.0;
    var shares = vec4<f32>(0.0);
    for (var i = 0u; i < MAX_LAYERS; i++) {
        let b = max(0.0, scores[i] - (maxs - COMPOSITE_DEPTH));
        rgb += colors[i] * b;
        nsum += normals[i] * b;
        orm += orms[i] * b;
        rough += params.roughness[i] * b;
        bsum += b;
        shares[i] = max(0.0, scores[i] - (maxs - SHARE_DEPTH));
    }
    let inv = 1.0 / max(bsum, 1e-4);
    rgb *= inv;
    orm *= inv;

    var tint = vec3<f32>(1.0);
    for (var c = 0u; c < 4u; c++) {
        let t = params.mask_tint[c];
        let r = params.mask_tint_range[c];
        tint *= mix(vec3<f32>(1.0), t.rgb, smoothstep(r.x, r.y, masks[c]) * t.w);
    }

    var out: SplatResult;
    out.color = rgb * tint;
    out.normal = normalize(nsum);
    out.roughness = (rough * inv) * orm.g;
    out.weights = shares / max(dot(shares, vec4<f32>(1.0)), 1e-4);
    return out;
}

fn oct_wrap(v: vec2<f32>) -> vec2<f32> {
    return (1.0 - abs(v.yx)) * select(vec2(-1.0), vec2(1.0), v >= vec2(0.0));
}

// Folded around world up (`terrain.wesl`'s `oct_decode` unfolds it): a
// heightfield's normals all point up, so none cross the fold, where filtering
// between texels on either side would blend in a normal from the far side.
fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    let m = abs(n.x) + abs(n.y) + abs(n.z);
    var v = n.xz / m;
    v = select(oct_wrap(v), v, n.y >= 0.0);
    return v * 0.5 + 0.5;
}

// The baked light's region `i` at `xz`, re-aimed at `n`, as `terrain.wesl`
// samples it.
@if(VT_LIT)
fn baked_region_sample(i: u32, xz: vec2<f32>, n: vec3<f32>) -> vec4<f32> {
    let region = light.baked.regions[i];
    let local = (xz - region.world.xy) / (region.world.zw - region.world.xy);
    let half_texel = 0.5 / vec2<f32>(textureDimensions(baked_light_atlas));
    let size = region.color.zw - region.color.xy;
    let inner = clamp(local * size, half_texel, size - half_texel);
    let color = textureSampleLevel(baked_light_atlas, light_sampler, region.color.xy + inner, 0.0);
    let direction = textureSampleLevel(baked_light_atlas, light_sampler, region.direction.xy + inner, 0.0);
    let d = direction.xyz * 2.0 - 1.0;
    let scale = (0.5 * dot(n, d) + 0.5) / max(direction.w, 0.05);
    return vec4<f32>(color.rgb * scale, color.a);
}

@if(VT_LIT)
fn baked_region_contains(i: u32, xz: vec2<f32>) -> bool {
    let world = light.baked.regions[i].world;
    return all(xz >= world.xy) && all(xz <= world.zw);
}

// `albedo` lit by the baked light (or the ambient outside it) and the sun, in
// the scene's light units: what the main pass multiplies by the exposure.
@if(VT_LIT)
fn lit_texel(xz: vec2<f32>, height: f32, n: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    var indirect = light.ambient.rgb;
    let params = light.sun_shadow;
    // What the terrain leaves of the sun, and what the clouds do.
    var visible = vec2<f32>(1.0, params.clouds);
    if params.valid > 0.5 {
        let uv = xz * params.inv_world_size + 0.5;
        if terrain.looping != 0u {
            visible = ground_sun_at(sun_shadow_field, light_sampler, params, uv, 2.0 * MIN_PENUMBRA);
        } else if all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) {
            // The sampler repeats, so keep the read on texel centres at the
            // edges, or it blends in the far edge's shadow.
            let half_texel = 0.5 / vec2<f32>(textureDimensions(sun_shadow_field));
            let inside = clamp(uv, half_texel, 1.0 - half_texel);
            visible = ground_sun_at(sun_shadow_field, light_sampler, params, inside, 2.0 * MIN_PENUMBRA);
        } else if terrain.has_surround != 0u {
            visible = vec2<f32>(surround_sun(xz), 1.0);
        }
    }
    let count = light.baked.count;
    if count > 0u && baked_region_contains(0u, xz) {
        var baked = vec4<f32>(0.0);
        var left = 1.0;
        for (var k = count; k > 0u && left > 0.0; k--) {
            let i = k - 1u;
            if !baked_region_contains(i, xz) {
                continue;
            }
            let world = light.baked.regions[i].world;
            let edge = min(min(xz.x - world.x, world.z - xz.x), min(xz.y - world.y, world.w - xz.y));
            let weight = select(smoothstep(0.0, light.baked.patch_fade, edge), 1.0, i == 0u);
            baked += baked_region_sample(i, xz, n) * (left * weight);
            left *= 1.0 - weight;
        }
        indirect = baked.rgb * light.baked.exposure;
        // Over a surround, its own shadow is finer than the baked one.
        visible.x = select(min(baked.a, visible.x), baked.a, in_heightmap(xz));
    }
    var direct = visible.x * visible.y;
    if light.mist.density > 0.0 {
        let here = pool_read(light.mist.inv_size, light.mist.reach, mist_pool, light_sampler, xz);
        let left = sun_under_mist(light.mist.density, light.mist.falloff, here, height, light.sun_direction.y);
        // The mist takes the sun at its top, over what shades the ground.
        var above = direct;
        if params.valid > 0.5 && terrain.looping == 0u && in_heightmap(xz) {
            let half_texel = 0.5 / vec2<f32>(textureDimensions(sun_shadow_field));
            let inside = clamp(xz * params.inv_world_size + 0.5, half_texel, 1.0 - half_texel);
            above = sun_visibility_at(sun_shadow_field, light_sampler, params, inside, max(height, here.x));
        }
        indirect += soft_sun(light.sun_color.rgb, light.sun_direction.y, left.y * above, n);
        direct *= left.x;
    }
    let sun = light.sun_color.rgb * saturate(dot(n, light.sun_direction.xyz)) / 3.14159265 * direct;
    return albedo * (indirect + sun);
}

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32(index >> 1u), f32(index & 1u)) * 2.0;
    return vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
}

struct CompositeOutput {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) weights: vec4<f32>,
}

@fragment
fn fragment(@builtin(position) position: vec4<f32>) -> CompositeOutput {
    let world_xz = draw.origin + position.xy * draw.texel;
    let height = terrain_height(world_xz);
    let cavity = cavity_at(world_xz, height);
    let step = max(draw.texel, height_texel_at(world_xz));
    let normal = geo_normal(world_xz, step);
    let slope = layer_slope(world_xz, normal, step);
    // Derivatives in uniform control flow, for the layer samples' mip selection.
    let p = vec3<f32>(world_xz.x, height, world_xz.y);
    let splat = splat_terrain(p, dpdx(p), dpdy(p), normal, slope, cavity);
    var out: CompositeOutput;
    // Alpha is the cavity, and past the heightmap's say the sun on the
    // surround's ground, which the main pass reads where its field ends.
    var spare = cavity;
    if detail_weight(world_xz) < 1.0 {
        spare = surround_sun(world_xz);
    }
    out.albedo = vec4<f32>(splat.color, spare);
    @if(VT_LIT) {
        out.albedo = vec4<f32>(lit_texel(world_xz, height, splat.normal, splat.color), spare);
    }
    // Alpha is the colour's brightness before the light, for `simple_ground`.
    out.normal = vec4<f32>(oct_encode(splat.normal), splat.roughness, dot(splat.color, vec3<f32>(0.2126, 0.7152, 0.0722)));
    out.weights = splat.weights;
    return out;
}

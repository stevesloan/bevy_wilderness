import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::view_transformations::position_world_to_clip;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_wilderness::sun_shadow::{SunShadowParams, ground_sun_at, sun_visibility, MIN_PENUMBRA};
import bevy_wilderness::surround::{Surround, heightmap_holds, surround_height};

// Fragment-shading machinery, gated to the pipelines that shade (the forward
// fragment and the deferred g-buffer fragment). Depth-only pipelines — the
// shadow pass rendering the terrain's displaced silhouette for clay mode's
// dynamic shadows, or a depth/normal prepass — compile this module too
// for `fn vertex`, but `pbr_fragment` doesn't build against `prepass::io`'s
// trimmed VertexOutput and their layouts lack the light/cluster bindings.
// `WILDERNESS_SHADE` is pushed in `GridMaterial::specialize`.
@if(WILDERNESS_SHADE)
import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    mesh_view_bindings::{lights, clustered_lights},
    pbr_types,
    mesh_view_types,
    pbr_lighting as lighting,
    pbr_lighting::LAYER_BASE,
    clustered_forward as clustering,
    shadows,
    pbr_ambient as ambient,
    mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT,
};

@if(WILDERNESS_SHADE && ENVIRONMENT_MAP)
import bevy_pbr::light_probe::environment_map;

// Shared with every other material that fogs itself.
@if(WILDERNESS_SHADE)
import bevy_wilderness::fog_functions::{
    HeightFog, apply_fog_layers, fog_layers, fog_sunlit_share, mist_light, mist_sunlit, pool_read, soft_sun, sun_under_mist,
};
@if(WILDERNESS_VERTEX_FOG)
import bevy_wilderness::fog_functions::{
    fog_veil, height_fog_layers, height_fog_on, EVEN_SHARE, forward_glow, haze_light, pool_ray, pool_ray_lit,
    pool_ray_through,
};
// The Simple path's own: it skips `main_pass_post_lighting_processing`.
@if(TONEMAP_IN_SHADER) import bevy_core_pipeline::tonemapping::tone_mapping;

@if(MESHLET_MESH_MATERIAL_PASS)
import bevy_pbr::meshlet::visibility_buffer_resolve::VertexOutput;
@elif(PREPASS_PIPELINE)
import bevy_pbr::prepass::io::{Vertex, VertexOutput, FragmentOutput};
@else
import bevy_pbr::render::{
    forward_io::{Vertex, VertexOutput, FragmentOutput},
    pbr_functions::main_pass_post_lighting_processing,
};

@if(!MESHLET_MESH_MATERIAL_PASS && PREPASS_PIPELINE && DEFERRED_PREPASS)
import bevy_pbr::deferred::functions::deferred_output;

@group(constants::MATERIAL_BIND_GROUP) @binding(102) var heightmap_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var heightmap_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(108) var<uniform> texel_size: f32;
@group(constants::MATERIAL_BIND_GROUP) @binding(109) var<uniform> minmax: vec2<f32>;
// Packed flags (this material is at the bind-group binding limit, so quality
// knobs ride here instead of new uniforms): bit0 = wireframe, bit1 = ring-level
// height reads (`ring_height_at`), bit2 = single-layer detail, bit3 = looping,
// bit7 = a surround lies past the heightmap (`dev.surround`).
@group(constants::MATERIAL_BIND_GROUP) @binding(111) var<uniform> flags: u32;
// The surround's heights (`Clipmap::surround`), a slice per layer: read with
// textureLoad, so no sampler. A stand-in while there's none, never read then.
@group(constants::MATERIAL_BIND_GROUP) @binding(112) var surround_texture: texture_2d_array<f32>;
// The texture clipmap (`vt.rs`): one layer per level, finest first, the last
// covering the whole world. Albedo + cavity; octahedral normal + roughness,
// then as many layers again of the materials' weights.
@group(constants::MATERIAL_BIND_GROUP) @binding(121) var vt_albedo_texture: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(122) var vt_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(123) var vt_normal_texture: texture_2d_array<f32>;
// The sun shadow-ceiling field (see `sun_shadow.wesl`), which shadows the
// ground as it does meshes. Its params ride in `dev.sun_shadow`.
@group(constants::MATERIAL_BIND_GROUP) @binding(132) var sun_shadow_field: texture_2d<f32>;
// The host's baked lighting (see `baked_light.rs`), sampled with 122. Its
// regions ride in `dev.baked`; with none, nothing reads it.
@group(constants::MATERIAL_BIND_GROUP) @binding(133) var baked_light_atlas: texture_2d<f32>;
// The fog shadow volume (see `fog_functions.wesl`), sampled with 122: the
// shader keeps the two axes that mustn't wrap on texel centres.
@group(constants::MATERIAL_BIND_GROUP) @binding(134) var fog_shadow_volume: texture_3d<f32>;
// The mist's pool (`mist_pool.rs`), sampled with 122.
@group(constants::MATERIAL_BIND_GROUP) @binding(135) var mist_pool: texture_2d<f32>;
// Matches `BakedRegionGpu`: world = min xz, max xz; color = atlas UV min, max;
// direction.xy = its tile's UV min, the same size as `color`'s.
struct BakedRegion {
    world: vec4<f32>,
    color: vec4<f32>,
    direction: vec4<f32>,
}
// Matches `BakedLightParams`.
struct BakedLight {
    count: u32,
    exposure: f32,
    sky_luminance: f32,
    patch_fade: f32,
    regions: array<BakedRegion, 8>,
}
// The clipmap, the field and the baked light share vt_sampler (122): linear,
// repeating, no mips.
// Dev/experiment + editing scalars packed into one uniform (bindings 112/113
// freed for ceiling headroom). debug_view: 0 = lit terrain, 1 = cavity,
// 2 = sun visibility, 3 = flat colour, 7 = albedo — those output unlit. 4–6 are
// lit with one part of the shading removed, for measuring its cost. The stamp_*
// fields are the stamp preview transform, read in `fn vertex` while flags
// bit5 is set (must match the Rust `DevParams` field-for-field).
struct DevParams {
    sun_shadow: SunShadowParams,
    baked: BakedLight,
    debug_view: u32,
    stamp_center: vec2<f32>,
    stamp_half_size: vec2<f32>,
    stamp_rotation: f32,
    stamp_strength: f32,
    holes: HoleBuffer,
    hole_count: u32,
    // Clipmap half-width in cells: each ring spans half_width × its cell size
    // from its center. Drives the geomorph band.
    ring_half_cells: f32,
    // Metres from the viewer to where the rings end, and what the ground fades
    // into there.
    reach: f32,
    edge: EdgeLight,
    vt: VtParams,
    surround: Surround,
    // Where the rings are centred (xz) when z is 1: on an `AwayFromCamera` target.
    // Otherwise they're centred on the camera.
    rings_at: vec3<f32>,
}
// Matches `EdgeLight` in `height_fog.rs`. Index it in place: by value, it's
// 6 KB on the stack.
struct EdgeLight {
    sky: array<vec4<f32>, 384>,
    horizon: f32,
    sun_azimuth: f32,
}
// Matches `VtLevelGpu`.
struct VtLevel {
    // Visible world rect: min x, min z, max x, max z. Empty when min > max.
    rect: vec4<f32>,
    // Texel size, coverage, fade band at the rect's edge (all metres), unused.
    info: vec4<f32>,
}
// Matches `VtParams`.
struct VtParams {
    levels: array<VtLevel, 8>,
    count: u32,
    size: u32,
}
// Terrain holes, two vec4 per shape (packed by Rust `HoleBuffer::pack`):
//   [0] = center.xy, basis.xy      (basis = rect local +X; unused for circles)
//   [1] = half.xy | radius, kind (0 rect / 1 circle), min_extent
struct HoleBuffer {
    shapes: array<vec4<f32>, 48>,
}
// A shape only cuts a LOD ring whose cells it spans at least this many times
// over, so small holes seal at distance rather than removing huge far
// triangles. Tune in-headset; 3 bounds the visible hole to ~1.7× authored.
const HOLE_MIN_CELLS: f32 = 3.0;
@group(constants::MATERIAL_BIND_GROUP) @binding(110) var<uniform> dev: DevParams;
// Height fog params. density == 0 skips it. Shading-only:
// the HeightFog type comes from the gated fog_functions import above.
@if(WILDERNESS_SHADE)
@group(constants::MATERIAL_BIND_GROUP) @binding(114) var<uniform> fog: HeightFog;

// Adreno corrupts a uniform struct passed by value, so functions get a copy
// built field by field. A new field means updating the copy.
@if(WILDERNESS_SHADE)
fn fog_copy() -> HeightFog {
    return HeightFog(
        fog.color,
        fog.density,
        fog.extinction,
        fog.base_height,
        fog.sun_color,
        fog.falloff,
        fog.sun_direction,
        fog.max_distance,
        fog.haze_color,
        fog.molecule_density,
        fog.molecule_extinction,
        fog.molecule_falloff,
        fog.start,
        fog.sun_forward,
        fog.aerosol_density,
        fog.aerosol_falloff,
        fog.shadowed,
        fog.haze_back,
        fog.haze_glow,
        fog.haze_glow_width,
        fog.pool_inv_size,
        fog.pool_steps,
        fog.pool_reach,
    );
}

// The rings end in a straight line. Over the last of their reach the haze takes
// the colour of the sky behind, then the ground fades into that sky, as it does
// where the air runs on. The shares of the reach where each starts:
const EDGE_TINT: f32 = 0.35;
const EDGE_START: f32 = 0.4;
// The table's layout: `EdgeLight::COLUMNS`, `ROWS_UNDER`, `ROWS`, `DOWN` and `UP`.
const EDGE_COLUMNS: u32 = 32u;
const EDGE_ROWS_UNDER: u32 = 8u;
const EDGE_ROWS: u32 = 12u;
const EDGE_DOWN: f32 = 0.22;
const EDGE_UP: f32 = 0.12;

// How far the haze has the sky's colour, and how far the ground has faded, 0 to 1:
// evenly down the view, not along the ground. From the air the far half of level
// ground is a degree or so of it, and a fade by distance is a line there.
@if(WILDERNESS_SHADE)
fn edge_shares(world: vec3<f32>) -> vec2<f32> {
    let away = distance(world.xz, view.world_position.xz) / max(dev.reach, 1.0);
    let under_end = 1.0 / max(away, 1e-4) - 1.0;
    let starts = 1.0 / vec2<f32>(EDGE_TINT, EDGE_START) - 1.0;
    return 1.0 - smoothstep(vec2<f32>(0.0), starts, vec2<f32>(under_end));
}

// The sky's light toward `dir`. Matches `EdgeLight::toward`.
@if(WILDERNESS_SHADE)
fn sky_at_edge(dir: vec3<f32>) -> vec3<f32> {
    let turn = atan2(dir.z, dir.x) - dev.edge.sun_azimuth;
    let from_sun = turn - 6.2831853 * round(turn / 6.2831853);
    let across = (1.0 + sign(from_sun) * sqrt(abs(from_sun) / 3.14159265)) * f32(EDGE_COLUMNS / 2u);
    let rise = dir.y - dev.edge.horizon;
    var row = f32(EDGE_ROWS_UNDER - 1u) * (1.0 - sqrt(clamp(-rise / EDGE_DOWN, 0.0, 1.0)));
    var top = EDGE_ROWS_UNDER - 1u;
    if rise >= 0.0 {
        row = f32(EDGE_ROWS_UNDER) + f32(EDGE_ROWS - EDGE_ROWS_UNDER - 1u) * sqrt(min(rise / EDGE_UP, 1.0));
        top = EDGE_ROWS - 1u;
    }
    let c = u32(across);
    let r = u32(row);
    let left = c % EDGE_COLUMNS;
    let right = (c + 1u) % EDGE_COLUMNS;
    let low = min(r, top) * EDGE_COLUMNS;
    let high = min(r + 1u, top) * EDGE_COLUMNS;
    let under = mix(dev.edge.sky[low + left].rgb, dev.edge.sky[low + right].rgb, fract(across));
    let over = mix(dev.edge.sky[high + left].rgb, dev.edge.sky[high + right].rgb, fract(across));
    return mix(under, over, fract(row));
}

@if(WILDERNESS_SHADE)
fn fog_at_edge(share: f32, world: vec3<f32>) -> HeightFog {
    var here = fog_copy();
    if share <= 0.0 {
        return here;
    }
    // All of it in the even term, so the edge is the sky's colour however the
    // sun's own terms run.
    here.haze_color = mix(here.haze_color, sky_at_edge(normalize(world - view.world_position)), share);
    here.haze_back *= 1.0 - share;
    here.haze_glow *= 1.0 - share;
    return here;
}

// What shows past the ground's end, the way of `world`, exposed: the sky, behind
// the mist this side of it, `fog_layers`'s.
@if(WILDERNESS_SHADE)
fn past_edge(world: vec3<f32>, layers: vec4<f32>) -> vec3<f32> {
    let dir = normalize(world - view.world_position);
    let light = mist_light(fog_copy(), dot(dir, fog.sun_direction), mist_sunlit(fog_copy(), layers, 1.0));
    return mix(light, sky_at_edge(dir), exp(-layers.x * fog.extinction)) * view.exposure;
}

@if(WILDERNESS_SHADE)
fn sun_shadow_copy() -> SunShadowParams {
    return SunShadowParams(
        dev.sun_shadow.inv_world_size,
        dev.sun_shadow.height_bias,
        dev.sun_shadow.penumbra_per_metre,
        dev.sun_shadow.valid,
        dev.sun_shadow.top,
        dev.sun_shadow.clouds,
    );
}
@group(constants::MATERIAL_BIND_GROUP) @binding(125) var detail_albedo_array: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(126) var detail_albedo_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(127) var detail_normal_array: texture_2d_array<f32>;
// detail_normal/detail_orm share detail_albedo_sampler (126) — same tiling config.

// Near-range detail overlay parameters.
struct DetailParams {
    normal_strength: f32,
    albedo_strength: f32,
    near: f32,
    far: f32,
    // Per layer, for the direct near field (`material.rs`).
    layer_tiling: vec4<f32>,
    layer_height_blend: vec4<f32>,
    layer_normal: vec4<f32>,
    layer_roughness: vec4<f32>,
    layer_count: u32,
    // Per layer, the micro tiling (m); 0 = none.
    layer_micro: vec4<f32>,
    // Per layer, the clipmap's tiling (m).
    layer_macro: vec4<f32>,
    micro_near: f32,
    micro_far: f32,
    micro_strength: f32,
    // Per layer, how deep its near relief is cut (m); 0 = flat.
    layer_relief: vec4<f32>,
    // Per layer, how strongly its grains glint in the sun; 0 = none.
    layer_sparkle: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(129) var<uniform> detail: DetailParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(130) var detail_orm_array: texture_2d_array<f32>;

// Editor visualization overlay (`editing` feature): 0..1 mask tinted into the
// surface albedo. Shares the heightmap sampler — no new sampler/uniform slots.
// The def is pushed by GridMaterial::specialize only in editing builds, so the
// declaration matches the bind-group layout on both sides.
@if(WILDERNESS_EDIT_OVERLAY)
@group(constants::MATERIAL_BIND_GROUP) @binding(115) var edit_overlay_texture: texture_2d<f32>;

// Stamp preview heightfield (`editing`): composited in `fn vertex` while
// flags bit5 is set — the GPU floating preview that makes half-map stamps
// per-frame free. Shares the heightmap sampler like the overlay.
@if(WILDERNESS_STAMP)
@group(constants::MATERIAL_BIND_GROUP) @binding(116) var stamp_texture: texture_2d<f32>;

// Fetch one heightmap texel, resolving out-of-range indices two ways: looping
// (flags bit3) wraps toroidally so the far rings read the tiled heightmap;
// otherwise clamp to the edge (finite terrain — uv == 1.0 mustn't read OOB).
fn load_height_texel(p: vec2<i32>, size: vec2<i32>, lod: i32) -> f32 {
    var idx = clamp(p, vec2(0), size - 1);
    if (flags & 8u) != 0u {
        idx = ((p % size) + size) % size;
    }
    return textureLoad(heightmap_texture, idx, lod).r;
}

fn height_bilinear(uv: vec2<f32>, lod: i32) -> f32 {
    let tex_size = vec2<i32>(textureDimensions(heightmap_texture, lod));
    let pos = uv * vec2<f32>(tex_size);
    let p0 = vec2<i32>(floor(pos));
    let f = pos - floor(pos);

    let h00 = load_height_texel(p0, tex_size, lod);
    let h10 = load_height_texel(p0 + vec2(1, 0), tex_size, lod);
    let h01 = load_height_texel(p0 + vec2(0, 1), tex_size, lod);
    let h11 = load_height_texel(p0 + vec2(1, 1), tex_size, lod);

    let hx0 = mix(h00, h10, f.x);
    let hx1 = mix(h01, h11, f.x);

    return mix(hx0, hx1, f.y);
}

fn surround_height_at(xz: vec2<f32>) -> f32 {
    return surround_height(surround_texture, dev.surround, xz);
}

// Whether the heightmap gives the height at `xz`, not a surround past it. The
// switch is hard, with no fade here: the surround's heights were faded to the
// heightmap's edge when they were assembled, and the fade's arithmetic in
// this shader cost the Quest about 2.5 ms a frame near the edge.
fn in_heightmap(xz: vec2<f32>) -> bool {
    if (flags & 128u) == 0u {
        return true;
    }
    let half = 0.5 * texel_size * vec2<f32>(textureDimensions(heightmap_texture));
    return heightmap_holds(half, texel_size, xz);
}

// Terrain height (world Y) at world `xz`: the heightmap, wrapped when looping
// and clamped to its coverage otherwise, or the surround past it.
fn base_height_at(xz: vec2<f32>) -> f32 {
    if !in_heightmap(xz) {
        return surround_height_at(xz);
    }
    let world_size = texel_size * vec2<f32>(textureDimensions(heightmap_texture));
    let uv = xz / world_size + 0.5;
    let looping = (flags & 8u) != 0u;
    let sample_uv = select(clamp(uv, vec2(0.0), vec2(1.0)), uv, looping);
    return height_bilinear(sample_uv, 0) * (minmax.y - minmax.x) + minmax.x;
}

// The heightmap mip a ring with cells of `cell` metres reads one texel a vertex
// from, or -1 for a bilinear read of the heightmap. Flags bit1 says the
// heightmap is a chain whose mip n keeps every 2^n-th texel, far ones raised to
// keep their peaks, and that every ring vertex lands on a texel of its level
// (`height_mips.rs`), so the texels read sit together in the cache.
fn ring_lod(cell: f32) -> i32 {
    if (flags & 2u) == 0u {
        return -1;
    }
    let lod = i32(round(log2(cell / texel_size)));
    return min(lod, i32(textureNumLevels(heightmap_texture)) - 1);
}

// Terrain height (world Y) at `xz`, a vertex of a ring reading mip `lod`.
fn ring_height_at(xz: vec2<f32>, lod: i32) -> f32 {
    if lod < 0 {
        return base_height_at(xz);
    }
    if !in_heightmap(xz) {
        return surround_height_at(xz);
    }
    let world_size = texel_size * vec2<f32>(textureDimensions(heightmap_texture));
    let size = vec2<i32>(textureDimensions(heightmap_texture, lod));
    let p = vec2<i32>(round((xz / world_size + 0.5) * vec2<f32>(size)));
    return load_height_texel(p, size, lod) * (minmax.y - minmax.x) + minmax.x;
}

// --- Geomorphing ---
// Each ring has half the resolution of the one inside it, so where a ring
// meets the next coarser one the surface changes detail abruptly — and since
// rings snap with the camera, that seam jumps as you move: LOD popping, worst
// in VR where the head never stops. Across the outer band of each ring every
// vertex blends toward the height the *coarser* ring renders at that spot, so
// at the seam the two match exactly and resolution changes continuously
// (Losasso & Hoppe, GPU Gems 2 clipmaps; CDLOD morphing). The band is placed
// by distance from the camera, which is the clipmap target, or from a target
// that's `AwayFromCamera`: measured from anywhere else, the rings tear apart. In
// stereo each eye's position differs by ~3 cm, so the eyes' morphs differ by
// well under a millimetre; measuring from the head (the target) would make
// them identical — see the roadmap's VR rendering path.
const MORPH_BAND: f32 = 0.3; // fraction of the ring's half-width

// The coarser ring's surface at fine vertex `xz` (a multiple of `cell`), whose
// own height is `fine` and heightmap mip `fine_lod`: coarse vertices lie every 2
// cells, so a fine vertex is either one of them, the middle of a coarse edge
// (average of its ends), or a coarse quad's center — on the quad's (+x, +z)
// diagonal, the ring meshes' triangulation.
fn coarse_height_at(xz: vec2<f32>, cell: f32, fine: f32, fine_lod: i32) -> f32 {
    // The coarser ring reads the next mip, whose peaks are its own.
    let lod = select(min(fine_lod + 1, i32(textureNumLevels(heightmap_texture)) - 1), -1, fine_lod < 0);
    let k = vec2<i32>(round(xz / cell));
    let odd = vec2<bool>((k.x & 1) != 0, (k.y & 1) != 0);
    if odd.x && odd.y {
        return 0.5 * (ring_height_at(xz - vec2<f32>(cell), lod) + ring_height_at(xz + vec2<f32>(cell), lod));
    }
    if odd.x {
        let dx = vec2<f32>(cell, 0.0);
        return 0.5 * (ring_height_at(xz - dx, lod) + ring_height_at(xz + dx, lod));
    }
    if odd.y {
        let dz = vec2<f32>(0.0, cell);
        return 0.5 * (ring_height_at(xz - dz, lod) + ring_height_at(xz + dz, lod));
    }
    // Without mips the two rings read the same height here.
    if lod < 0 {
        return fine;
    }
    return ring_height_at(xz, lod);
}

// The Simple path with its fog worked out here rather than per pixel
// (`GridMaterial::fogs_by_vertex`): a ring's triangles are small enough from
// where they're seen. Nothing here is `centroid`: on an Adreno under MSAA that
// cost more than the whole fog.
@if(WILDERNESS_VERTEX_FOG)
struct TerrainVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @if(!WILDERNESS_POOLED_MIST)
    @location(1) fog_transmittance: vec3<f32>,
    @if(!WILDERNESS_POOLED_MIST)
    @location(2) fog_light: vec3<f32>,
    // A `PoolRay`'s `middle` and `climb`.
    @if(WILDERNESS_POOLED_MIST)
    @location(1) pool: vec4<f32>,
    // What gets through the haze, then the first of the ray's `submerged`.
    @if(WILDERNESS_POOLED_MIST)
    @location(2) haze: vec4<f32>,
    // What the mist adds for all it stops, then the second.
    @if(WILDERNESS_POOLED_MIST)
    @location(3) mist_light: vec4<f32>,
    // What the haze adds, once with no mist and once more for what gets through it.
    @if(WILDERNESS_POOLED_MIST)
    @location(4) haze_light: vec3<f32>,
}
@if(!WILDERNESS_VERTEX_FOG)
alias TerrainVertex = VertexOutput;

@vertex
fn vertex(vertex: Vertex, @builtin(vertex_index) idx: u32) -> TerrainVertex {
    var out: TerrainVertex;
    let model = mesh_functions::get_world_from_local(vertex.instance_index);
    out.world_position = model * vec4<f32>(vertex.position, 1.0);
    // Lighting reads the mesh's flags by it, whether it receives shadows among them.
    @if(VERTEX_OUTPUT_INSTANCE_INDEX && !WILDERNESS_VERTEX_FOG)
    out.instance_index = vertex.instance_index;

    let texture_size = vec2<f32>(textureDimensions(heightmap_texture));
    let world_size = texel_size * texture_size;

    let looping = (flags & 8u) != 0u;
    let height_uv = out.world_position.xz / world_size + 0.5;
    // Looping wraps the read toroidally (height_bilinear handles the indices), so
    // the uv isn't clamped; finite terrain clamps to keep the far edge in bounds.
    let level_cell = length(model[0].xyz);
    let lod = ring_lod(level_cell);
    var world_y = ring_height_at(out.world_position.xz, lod);

    // Geomorph toward the coarser ring across this ring's outer band.
    let ring = dev.ring_half_cells * level_cell;
    // The seam sits `ring` from the snapped ring center, which trails the
    // camera by up to a snap step (≤ 2 cells): finish morphing before it.
    let morph_end = ring - 4.0 * level_cell;
    let morph_start = morph_end - MORPH_BAND * ring;
    let center = select(view.world_position.xz, dev.rings_at.xy, dev.rings_at.z > 0.5);
    let to_center = abs(out.world_position.xz - center);
    let morph = saturate((max(to_center.x, to_center.y) - morph_start) / (morph_end - morph_start));
    if morph > 0.0 {
        world_y = mix(world_y, coarse_height_at(out.world_position.xz, level_cell, world_y, lod), morph);
    }

    // Stamp floating preview (flags bit5): add the stamp heightfield
    // through its world transform, exactly what a commit will write into the
    // f32 field — same bilinear (texel centers at half-integers, clamped),
    // same mask weighting, same encode-range clamp. Keep this in lockstep
    // with the editor's CPU apply or the commit pops.
    @if(WILDERNESS_STAMP)
    if (flags & 32u) != 0u {
        var rel = out.world_position.xz - dev.stamp_center;
        if looping {
            // Shortest toroidal offset, so a stamp near the seam previews on
            // the far side (and on the visible repeats).
            rel -= world_size * round(rel / world_size);
        }
        let c = cos(dev.stamp_rotation);
        let s = sin(dev.stamp_rotation);
        // World → stamp-local (inverse of the stamp's +Y rotation).
        let local = vec2(c * rel.x + s * rel.y, -s * rel.x + c * rel.y);
        let stamp_uv = local / (dev.stamp_half_size * 2.0) + 0.5;
        if all(stamp_uv > vec2(0.0)) && all(stamp_uv < vec2(1.0)) {
            var weight = 1.0;
            // Mask-confined (bit6): weight by the mask overlay, sampled the
            // same wrapped way the fragment tints it.
            @if(WILDERNESS_EDIT_OVERLAY)
            if (flags & 64u) != 0u {
                let overlay_uv = select(clamp(height_uv, vec2(0.0), vec2(1.0)), fract(height_uv), looping);
                weight = textureSampleLevel(edit_overlay_texture, heightmap_sampler, overlay_uv, 0.0).r;
            }
            let stamp_h = textureSampleLevel(stamp_texture, heightmap_sampler, stamp_uv, 0.0).r;
            world_y = clamp(world_y + dev.stamp_strength * stamp_h * weight, minmax.x, minmax.y);
        }
    }

    // Out past the heightmap coverage the coarse LOD skirt would render as a wall
    // at the edge height. Drop those vertices to the height floor so the stripe
    // stays low and out of sight (the sample above is clamped, not read OOB).
    // When looping there is no "outside" — the tiled heightmap covers every
    // ring — and with a surround the ground carries on into it.
    let in_coverage = all(height_uv >= vec2(0.0)) && all(height_uv <= vec2(1.0));
    out.world_position.y = select(minmax.x, world_y, in_coverage || looping || (flags & 128u) != 0u);

    // Collapse every triangle touching a vertex inside a hole: a NaN clip
    // position is culled before rasterization, so no fragment work and no
    // early-Z loss. Tested on world XZ (wrapped to the canonical tile when
    // looping) with the ring's cell size read off the instance transform —
    // both view-independent, so stereo eyes cull identically.
    @if(WILDERNESS_HOLES) {
        let cell = length(model[0].xyz);
        var p = out.world_position.xz;
        if looping {
            p -= world_size * round(p / world_size);
        }
        for (var i = 0u; i < dev.hole_count; i++) {
            let a = dev.holes.shapes[i * 2u];
            let b = dev.holes.shapes[i * 2u + 1u];
            if b.w < HOLE_MIN_CELLS * cell {
                continue;
            }
            let d = p - a.xy;
            var inside = false;
            if b.z < 0.5 {
                let u = d.x * a.z + d.y * a.w;
                let v = -d.x * a.w + d.y * a.z;
                inside = abs(u) <= b.x && abs(v) <= b.y;
            } else {
                inside = dot(d, d) <= b.x * b.x;
            }
            if inside {
                out.position = vec4<f32>(bitcast<f32>(0x7fc00000u));
                return out;
            }
        }
    }

    out.position = position_world_to_clip(out.world_position.xyz);

    @if(WILDERNESS_VERTEX_FOG) {
        let edge = edge_shares(out.world_position.xyz);
        let here = fog_at_edge(edge.x, out.world_position.xyz);
        let layers = height_fog_layers(here, view.world_position, out.world_position.xyz);
        @if(WILDERNESS_POOLED_MIST) {
            let mist = pool_ray(here, mist_pool, vt_sampler, view.world_position, out.world_position.xyz);
            let cos_sun = dot(normalize(out.world_position.xyz - view.world_position), here.sun_direction);
            // Past the edge as through more haze, which has the sky's colour by the end.
            let haze = exp(-layers.y * here.molecule_extinction - vec3<f32>(layers.z)) * (1.0 - edge.y);
            let sun = pool_ray_lit(mist) * (EVEN_SHARE + forward_glow(cos_sun, here.sun_forward)) - EVEN_SHARE;
            let droplets = max(here.color + here.sun_color * sun, vec3<f32>(0.0));
            // `veil_of` lends each its light by its share of the depth, which would have a
            // pixel divide by it. Half of each before the other and half behind it comes
            // to the same but for the third power of the depths.
            let half = 0.5 * view.exposure;
            out.pool = vec4<f32>(mist.middle, mist.climb);
            out.haze = vec4<f32>(haze, mist.submerged.x);
            out.mist_light = vec4<f32>(droplets * (1.0 + haze) * half, mist.submerged.y);
            out.haze_light = haze_light(here, cos_sun, 1.0) * (1.0 - haze) * half;
        }
        @if(!WILDERNESS_POOLED_MIST)
        out.fog_transmittance = vec3<f32>(1.0);
        @if(!WILDERNESS_POOLED_MIST)
        if height_fog_on(here) {
            let veil = fog_veil(here, vec4<f32>(layers, 1.0), view.world_position, out.world_position.xyz, view.exposure, 1.0);
            out.fog_transmittance = veil.transmittance * (1.0 - edge.y);
            out.fog_light = veil.light;
            if edge.y > 0.0 {
                out.fog_light = mix(veil.light, past_edge(out.world_position.xyz, vec4<f32>(layers, 1.0)), edge.y);
            }
        }
    }

    return out;
}

// Octahedral decode of a 0..1 encoded unit vector (2 channels), folded
// around world up as `vt_composite.wesl`'s `oct_encode` writes it.
fn oct_decode(f: vec2<f32>) -> vec3<f32> {
    let e = f * 2.0 - 1.0;
    let up = 1.0 - abs(e.x) - abs(e.y);
    let t = max(-up, 0.0);
    let xz = e + select(vec2(t), vec2(-t), e >= vec2(0.0));
    return normalize(vec3<f32>(xz.x, up, xz.y));
}

// Everything below is fragment shading — compiled only for the pipelines that
// shade (see the WILDERNESS_SHADE import note at the top). Depth-only
// pipelines end at `fn vertex` above.
@if(WILDERNESS_SHADE) {

// Terrain PBR lighting with the ground's sun visibility injected on the directional sun.
// Compact fork of `apply_pbr_lighting`: base layer only, directional + clustered
// point/spot lights + ambient + environment map (no clearcoat / transmission /
// anisotropy — the terrain doesn't use them). `sun_vis` (0..1) attenuates only the
// direct sun, so shadowed valleys still receive sky/ambient light; point and spot
// lights are unaffected by it (it's the sun's occlusion, not theirs).
// Filament GTAO multi-bounce: turns a scalar visibility into a colored occlusion
// that approximates light bouncing back out of the cavity, so occluded albedo
// stays saturated (warm rock stays warm) instead of darkening toward gray.
fn gtao_multi_bounce(visibility: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * albedo - vec3<f32>(0.3324);
    let b = -4.7951 * albedo + vec3<f32>(0.6417);
    let c = 2.7552 * albedo + vec3<f32>(0.6903);
    return max(vec3<f32>(visibility), ((visibility * a + b) * visibility + c) * visibility);
}

// Filament specular occlusion: derive how much the specular (sky reflection) lobe
// is occluded from the diffuse AO, tightened by roughness and view angle. Keeps
// valley/crevice sky reflections from staying bright where the diffuse is dark.
fn specular_occlusion_from_ao(n_dot_v: f32, ao: f32, roughness: f32) -> f32 {
    return saturate(pow(n_dot_v + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
}

// `baked`, when `found`, replaces the environment map's diffuse and the flat
// ambient; the caller has already taken its sun visibility into `sun_vis`.
// `flash` is what the ground's grains mirror to the eye, over the sun's
// illuminance, and `soft` the sun that mist over the ground scatters down on it
// (`sun_under_mist`).
fn terrain_apply_lighting(
    in: pbr_types::PbrInput,
    sun_vis: f32,
    soft: f32,
    baked: BakedSample,
    flash: f32,
) -> vec4<f32> {
    let base_color = in.material.base_color;
    let metallic = in.material.metallic;
    let perceptual_roughness = in.material.perceptual_roughness;
    let roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
    let reflectance = in.material.reflectance;
    let diffuse_color = base_color.rgb * (1.0 - metallic);
    let NdotV = max(dot(in.N, in.V), 0.0001);
    let R = reflect(-in.V, in.N);
    let F_ab = lighting::F_AB(perceptual_roughness, NdotV);
    let F0 = 0.16 * reflectance * reflectance * (1.0 - metallic) + base_color.rgb * metallic;

    var li: lighting::LightingInput;
    li.layers[LAYER_BASE].NdotV = NdotV;
    li.layers[LAYER_BASE].N = in.N;
    li.layers[LAYER_BASE].R = R;
    li.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
    li.layers[LAYER_BASE].roughness = roughness;
    li.P = in.world_position.xyz;
    li.V = in.V;
    li.diffuse_color = diffuse_color;
    li.metallic = metallic;
    li.F0_dielectric = 0.16 * reflectance * reflectance;
    li.F0_metallic = base_color.rgb;
    li.F_ab = F_ab;

    let view_z = dot(vec4<f32>(
        view.view_from_world[0].z,
        view.view_from_world[1].z,
        view.view_from_world[2].z,
        view.view_from_world[3].z,
    ), in.world_position);

    // Rough ground has no sheen. Bevy's BRDF takes grazing Fresnel to 1 at any
    // roughness, so toward a low sun the lobe outshines the ground's own colour
    // several times over and bleaches it, where real ground's relief shadows
    // itself. Faded out by the roughness of grass and soil; wet rock, ice and
    // water keep theirs. `directional_light` with diffuse off is the
    // specular-only lobe, subtracted below so diffuse/shadow/atmosphere stay
    // intact.
    let spec_keep = 1.0 - smoothstep(0.5, 0.9, perceptual_roughness);

    // Directional lights (the sun), attenuated by CSM shadow × baked sun-visibility.
    var direct = vec3<f32>(0.0);
    let n_dir = lights.n_directional_lights;
    for (var i = 0u; i < n_dir; i++) {
        var shadow = 1.0;
        if ((in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u
            && (lights.directional_lights[i].flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = shadows::fetch_directional_shadow(i, in.world_position, in.world_normal, view_z, in.frag_coord.xy);
            shadow *= in.directional_shadow_factor;
        }
        var contrib = lighting::directional_light(i, &li, true);
        if spec_keep < 0.999 {
            contrib -= (1.0 - spec_keep) * lighting::directional_light(i, &li, false);
        }
        if i == 0u {
            contrib += flash * lights.directional_lights[i].color.rgb;
        }
        direct += contrib * shadow * sun_vis;
    }

    // Clusterable lights (point, spot and rect) touching this fragment's cluster. The same
    // `ranges` also feeds the environment-map lookup below.
    let cluster_index = clustering::view_fragment_cluster_index(in.frag_coord.xy, view_z, in.is_orthographic);
    var ranges = clustering::unpack_clusterable_object_index_ranges(cluster_index);

    // Point lights, each attenuated by its own shadow map (if enabled). Not touched
    // by sun_vis — the baked sun occlusion doesn't occlude local lights.
    for (var i = ranges.first_point_light_index_offset; i < ranges.first_spot_light_index_offset; i++) {
        let light_id = clustering::get_clusterable_object_id(i);
        var shadow = 1.0;
        if ((in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u
            && (clustered_lights.data[light_id].flags & mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = shadows::fetch_point_shadow(light_id, in.world_position, in.world_normal, in.frag_coord.xy);
        }
        direct += lighting::point_light(light_id, &li, baked_diffuse(light_id, baked), true) * shadow;
    }

    // Spot lights, likewise shadowed per-light.
    for (var i = ranges.first_spot_light_index_offset; i < ranges.first_rect_light_index_offset; i++) {
        let light_id = clustering::get_clusterable_object_id(i);
        var shadow = 1.0;
        if ((in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u
            && (clustered_lights.data[light_id].flags & mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = shadows::fetch_spot_shadow(
                light_id,
                in.world_position,
                in.world_normal,
                clustered_lights.data[light_id].shadow_map_near_z,
                in.frag_coord.xy,
            );
        }
        direct += lighting::spot_light(light_id, &li, baked_diffuse(light_id, baked)) * shadow;
    }

    // Rect (area) lights, which Bevy only shades with its `area_light_luts`
    // feature. They cast no shadows, and Bevy gives them no way to leave
    // lightmapped diffuse to a bake, so a host drops a rect light once its
    // light is baked rather than leave it here to light the ground twice.
    @if(AREA_LIGHT_LUTS) {
    for (var i = ranges.first_rect_light_index_offset; i < ranges.first_reflection_probe_index_offset; i++) {
        var light = lighting::unpack_clustered_rect_light(clustering::get_clusterable_object_id(i));
        direct += lighting::rect_light(&light, &li, true);
    }
    }

    // Indirect: baked light, else the environment map (the physical-sky IBL)
    // + flat ambient. Colored multi-bounce diffuse occlusion + AO-derived
    // specular occlusion from the detail AO, which is finer than either.
    var indirect = vec3<f32>(0.0);
    let ao_scalar = in.diffuse_occlusion.r;
    let diffuse_occ = gtao_multi_bounce(ao_scalar, diffuse_color);
    var spec_occ = specular_occlusion_from_ao(NdotV, ao_scalar, roughness);
    if baked.found {
        indirect += diffuse_color * baked.light * diffuse_occ;
        // Reflections of the environment map are of the open sky: keep only
        // the share of it the baked light says reaches here.
        if dev.baked.sky_luminance > 0.0 {
            let luminance = dot(baked.light, vec3<f32>(0.2126, 0.7152, 0.0722));
            spec_occ *= saturate(luminance / dev.baked.sky_luminance);
        }
    }
    @if(ENVIRONMENT_MAP) {
    let env = environment_map::environment_map_light(&li, &ranges, false);
    if !baked.found {
        indirect += env.diffuse * diffuse_occ;
    }
    indirect += env.specular * spec_occ * spec_keep;
    }
    if !baked.found {
        // Flat ambient ignores the normal entirely; keep it on the shading normal.
        indirect += ambient::ambient_light(in.world_position, in.N, in.V, NdotV, diffuse_color, F0, perceptual_roughness, in.diffuse_occlusion);
    }

    if soft > 0.0 && n_dir > 0u {
        let sun = lights.directional_lights[0];
        indirect += diffuse_color * diffuse_occ * soft_sun(sun.color.rgb, sun.direction_to_light.y, soft, in.N);
    }

    let emissive = in.material.emissive.rgb * base_color.a;
    var color = view.exposure * (direct + indirect) + emissive;
    if fog.density + fog.molecule_density + fog.aerosol_density > 0.0 {
        let edge = edge_shares(in.world_position.xyz);
        let fog_now = fog_at_edge(edge.x, in.world_position.xyz);
        let layers = fog_layers(fog_now, mist_pool, vt_sampler, view.world_position, in.world_position.xyz);
        var sunlit = fog_sunlit_share(fog_now, fog_shadow_volume, vt_sampler, sun_shadow_copy(), view.world_position, in.world_position.xyz, layers.xyz);
        sunlit = mix(sunlit, 1.0, edge.x);
        color = apply_fog_layers(fog_now, layers, color, view.world_position, in.world_position.xyz, view.exposure, sunlit);
        if edge.y > 0.0 {
            color = mix(color, past_edge(in.world_position.xyz, layers), edge.y);
        }
    }
    return vec4<f32>(color, base_color.a);
}

// Whether clustered light `light_id` lights the ground's diffuse: not where
// baked light holds it already, as Bevy leaves a lightmapped mesh's diffuse
// to its lightmap for a light without `affects_lightmapped_mesh_diffuse`.
fn baked_diffuse(light_id: u32, baked: BakedSample) -> bool {
    return !baked.found
        || (clustered_lights.data[light_id].flags & mesh_view_types::POINT_LIGHT_FLAGS_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE_BIT) != 0u;
}

// The baked light at a point: irradiance / π re-aimed at the shading normal,
// and the sun visibility.
struct BakedSample {
    light: vec3<f32>,
    sun_visibility: f32,
    found: bool,
}

fn no_baked_light() -> BakedSample {
    return BakedSample(vec3<f32>(0.0), 1.0, false);
}

// Region `i`'s colour and direction at world `xz`, clamped half a texel inside
// its tiles so filtering never reads a neighbour's.
fn baked_region_sample(i: u32, xz: vec2<f32>, n: vec3<f32>) -> vec4<f32> {
    let region = dev.baked.regions[i];
    let local = (xz - region.world.xy) / (region.world.zw - region.world.xy);
    let half_texel = 0.5 / vec2<f32>(textureDimensions(baked_light_atlas));
    let size = region.color.zw - region.color.xy;
    let inner = clamp(local * size, half_texel, size - half_texel);
    let color = textureSampleLevel(baked_light_atlas, vt_sampler, region.color.xy + inner, 0.0);
    let direction = textureSampleLevel(baked_light_atlas, vt_sampler, region.direction.xy + inner, 0.0);
    // Mirrors `level_material.wesl`: `(0.5·n·d + 0.5) / w` is 1 at the
    // baked normal and follows the shading normal elsewhere, the less the
    // shorter `d` is: its length is how far the light comes from one way.
    let d = direction.xyz * 2.0 - 1.0;
    let scale = (0.5 * dot(n, d) + 0.5) / max(direction.w, 0.05);
    return vec4<f32>(color.rgb * scale, color.a);
}

fn baked_region_contains(i: u32, xz: vec2<f32>) -> bool {
    let world = dev.baked.regions[i].world;
    return all(xz >= world.xy) && all(xz <= world.zw);
}

// The last region covering `xz` wins, faded in from its edge over `patch_fade`
// against whatever lies beneath. From the last back, so where that is one
// region, only it is read.
fn baked_light_at(xz: vec2<f32>, n: vec3<f32>) -> BakedSample {
    let count = dev.baked.count;
    if count == 0u || !baked_region_contains(0u, xz) {
        return no_baked_light();
    }
    var result = vec4<f32>(0.0);
    var left = 1.0;
    for (var k = count; k > 0u && left > 0.0; k--) {
        let i = k - 1u;
        if !baked_region_contains(i, xz) {
            continue;
        }
        let world = dev.baked.regions[i].world;
        let edge = min(min(xz.x - world.x, world.z - xz.x), min(xz.y - world.y, world.w - xz.y));
        let weight = select(smoothstep(0.0, dev.baked.patch_fade, edge), 1.0, i == 0u);
        result += baked_region_sample(i, xz, n) * (left * weight);
        left *= 1.0 - weight;
    }
    return BakedSample(result.rgb * dev.baked.exposure, result.a, true);
}

// Texel footprint (metres) that picks a clipmap level: the minor axis, widened
// toward the major axis by at most VT_MAX_ANISO, so ground seen at a grazing
// angle keeps some sharpness at the cost of a little aliasing along the view.
const VT_MAX_ANISO: f32 = 4.0;

fn vt_footprint(xz: vec2<f32>) -> f32 {
    let a = length(dpdx(xz));
    let b = length(dpdy(xz));
    return max(min(a, b), max(a, b) / VT_MAX_ANISO);
}

struct VtSample {
    albedo: vec4<f32>,
    normal: vec3<f32>,
    roughness: f32,
    // The finest level that covers this point, for the weights.
    id_level: u32,
    // The texel size (m) of what was read, averaged over the levels blended.
    texel: f32,
}

// Composites the clipmap's levels finest to coarsest. A level contributes where
// it's visible (fading out over its edge band) and fine enough to resolve the
// footprint without aliasing (fading out between one and two texels per
// footprint); what it leaves falls to the next. The last level takes the rest.
// One level in the common case, two across a transition.
fn vt_sample(xz: vec2<f32>, footprint: f32) -> VtSample {
    let looping = (flags & 8u) != 0u;
    var remaining = 1.0;
    var albedo = vec4<f32>(0.0);
    var normal = vec3<f32>(0.0);
    var rough = 0.0;
    var texel = 0.0;
    var id_level = dev.vt.count - 1u;
    var id_found = false;
    // Debug: the whole-world level alone (`TerrainDebugView::OneLevel`).
    let first = select(0u, dev.vt.count - 1u, dev.debug_view == 5u);
    for (var i = first; i < dev.vt.count; i++) {
        let level = dev.vt.levels[i];
        let last = i + 1u == dev.vt.count;
        let r = level.rect;
        let edge = min(min(xz.x - r.x, r.z - xz.x), min(xz.y - r.y, r.w - xz.y));
        let cover = clamp(edge / level.info.z, 0.0, 1.0);
        if !id_found && cover >= 0.5 {
            id_level = i;
            id_found = true;
        }
        let resolves = clamp(2.0 - footprint / level.info.x, 0.0, 1.0);
        let accept = select(cover * resolves, 1.0, last);
        if accept <= 0.0 {
            continue;
        }
        var uv = xz / level.info.y + 0.5;
        if last && !looping {
            uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
        }
        let a = textureSampleLevel(vt_albedo_texture, vt_sampler, uv, i, 0.0);
        let n = textureSampleLevel(vt_normal_texture, vt_sampler, uv, i, 0.0);
        let w = remaining * accept;
        albedo += a * w;
        normal += oct_decode(n.rg) * w;
        rough += n.b * w;
        texel += level.info.x * w;
        remaining -= w;
        if remaining <= 1e-3 {
            break;
        }
    }
    return VtSample(albedo, normalize(normal), rough, id_level, texel);
}

// --- Biplanar projection (near overlay) ---
// The same projection the composite uses (`vt_composite.wesl`): keep the two in
// step, or the overlay's detail won't line up with the surface beneath it.

const BIPLANAR_SHARPNESS: f32 = 4.0;

fn projection_weights(n: vec3<f32>) -> vec3<f32> {
    let w = pow(clamp((abs(n) - 0.5) * 2.0, vec3(0.0), vec3(1.0)), vec3(BIPLANAR_SHARPNESS));
    return w / (w.x + w.y + w.z);
}

fn projection_basis(k: u32) -> mat3x3<f32> {
    if k == 0u {
        return mat3x3<f32>(vec3(0.0, 0.0, 1.0), vec3(0.0, -1.0, 0.0), vec3(1.0, 0.0, 0.0));
    }
    if k == 1u {
        return mat3x3<f32>(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0));
    }
    return mat3x3<f32>(vec3(1.0, 0.0, 0.0), vec3(0.0, -1.0, 0.0), vec3(0.0, 0.0, 1.0));
}

fn whiteout(tn: vec3<f32>, n: vec3<f32>, b: mat3x3<f32>) -> vec3<f32> {
    return b[0] * (tn.x + dot(n, b[0]))
        + b[1] * (dot(n, b[1]) - tn.y)
        + b[2] * (abs(tn.z) * dot(n, b[2]));
}

// The heightmap's normal across one heightmap texel, the step the composite's
// fine levels take, so the projection weights here match the clipmap's.
fn geo_normal_at(xz: vec2<f32>) -> vec3<f32> {
    let h_r = base_height_at(xz + vec2(texel_size, 0.0));
    let h_l = base_height_at(xz - vec2(texel_size, 0.0));
    let h_t = base_height_at(xz + vec2(0.0, texel_size));
    let h_b = base_height_at(xz - vec2(0.0, texel_size));
    return normalize(vec3(h_l - h_r, 2.0 * texel_size, h_b - h_t));
}

// How far below the higher material the other still shows, in height: small is
// a crisp edge, large a soft one. Near the camera, then past the micro tiling.
const DETAIL_BLEND_DEPTH: f32 = 0.08;
const DETAIL_BLEND_DEPTH_FAR: f32 = 0.15;
// How far the near relief moves a boundary, over the clipmap's height blend.
const NEAR_HEIGHT_GAIN: f32 = 1.6;
// Layers further behind than the near relief can make up aren't sampled.
const NEAR_REACH: f32 = 0.6;
// Both match `vt_composite.wesl`.
const COMPOSITE_DEPTH: f32 = 0.2;
const SHARE_DEPTH: f32 = 1.0;
const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

// The layers' weights in a clipmap level, cubic B-spline filtered from four
// bilinear taps: bilinear filtering alone draws the texel grid into every
// boundary.
fn weights_bspline(uv: vec2<f32>, layer: u32) -> vec4<f32> {
    let size = f32(dev.vt.size);
    let pos = uv * size - 0.5;
    let base = floor(pos);
    let f = pos - base;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let p0 = (base - 0.5 + w1 / g0) / size;
    let p1 = (base + 1.5 + w3 / g1) / size;
    let t00 = textureSampleLevel(vt_normal_texture, vt_sampler, vec2(p0.x, p0.y), layer, 0.0);
    let t10 = textureSampleLevel(vt_normal_texture, vt_sampler, vec2(p1.x, p0.y), layer, 0.0);
    let t01 = textureSampleLevel(vt_normal_texture, vt_sampler, vec2(p0.x, p1.y), layer, 0.0);
    let t11 = textureSampleLevel(vt_normal_texture, vt_sampler, vec2(p1.x, p1.y), layer, 0.0);
    return g0.y * (g0.x * t00 + g1.x * t10) + g1.y * (g0.x * t01 + g1.x * t11);
}

// The single-layer detail takes one layer and one projection, whichever leads,
// and is weaker the nearer the runner-up: weak enough at a tie that the cut to
// the other doesn't show, while a wide tie isn't bare.
struct Leader {
    index: u32,
    strength: f32,
}

// How far ahead a leader's detail shows whole, and what's left of it at a tie.
// Two layers can be as unlike as snow and rock, so theirs fades over a wider
// band, or the cut between them is a drawn line.
const LAYER_DEPTH: f32 = 0.15;
const LAYER_TIE: f32 = 0.35;
const AXIS_DEPTH: f32 = 0.05;
const AXIS_TIE: f32 = 0.25;

fn lead_strength(first: f32, second: f32, depth: f32, tie: f32) -> f32 {
    return mix(tie, 1.0, saturate((first - second) / depth));
}

// The projection a surface with unit normal `n` faces most.
fn leading_axis(n: vec3<f32>) -> Leader {
    let a = abs(n);
    let side = max(a.x, a.z);
    let up = a.y >= side;
    let next = select(max(a.y, min(a.x, a.z)), side, up);
    return Leader(select(select(2u, 0u, a.x > a.z), 1u, up), lead_strength(max(a.y, side), next, AXIS_DEPTH, AXIS_TIE));
}

// Ground whose triangles' normals have at least this y, 26 degrees, faces up.
const SIDE_CHECK: f32 = 0.9;

// `v` along `projection_basis(k)`'s u and v.
fn onto_axis(v: vec3<f32>, k: u32) -> vec2<f32> {
    return select(vec2<f32>(select(v.x, v.z, k == 0u), -v.y), v.xz, k == 1u);
}

// Where the clipmap's `level` holds `xz`: repeating, but for the whole-world
// level of finite terrain.
fn level_uv(xz: vec2<f32>, level: u32) -> vec2<f32> {
    let uv = xz / dev.vt.levels[level].info.y + 0.5;
    let whole = (flags & 8u) == 0u && level + 1u == dev.vt.count;
    return select(uv, clamp(uv, vec2(0.0), vec2(1.0)), whole);
}

// The layer that shows most at `xz`, from one filtered read of the weights.
fn leading_layer(xz: vec2<f32>, level: u32) -> Leader {
    let w = textureSampleLevel(vt_normal_texture, vt_sampler, level_uv(xz, level), level + dev.vt.count, 0.0);
    let more = max(w.xz, w.yw);
    let less = min(w.xz, w.yw);
    let top = max(more.x, more.y);
    let next = max(min(more.x, more.y), max(less.x, less.y));
    let id = select(select(3u, 2u, w.z == top), select(1u, 0u, w.x == top), more.x == top);
    return Leader(id, lead_strength(1.0, next / max(top, 1e-4), LAYER_DEPTH, LAYER_TIE));
}

// --- Hex tiling (near field) ---
// The composite's (`vt_composite.wesl`), at the near tiling: each hex cell reads
// the texture at its own offset, so the tile doesn't repeat across the ground.

// In integers, as every cell around a corner works its offset out again: a hash
// that rounds differently in one of them cuts the texture along that cell's edge.
fn hex_hash(corner: vec2<f32>) -> vec2<f32> {
    let c = bitcast<vec2<u32>>(vec2<i32>(corner)) * vec2<u32>(0x8da6b343u, 0xd8163841u);
    var h = c.x ^ c.y;
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h ^= h >> 16u;
    return vec2<f32>(f32(h & 0xffffu), f32(h >> 16u)) / 65536.0;
}

struct HexTaps {
    // Each tap's uv offset (xy) and weight (z). Weights sum to 1.
    taps: array<vec3<f32>, 3>,
}

// Taps below this share are dropped, which leaves one over most of a cell.
const HEX_MIN_WEIGHT: f32 = 0.02;

fn hex_taps(uv: vec2<f32>) -> HexTaps {
    let skewed = vec2<f32>(uv.x - 0.57735027 * uv.y, 1.15470054 * uv.y);
    let base = floor(skewed);
    let f = fract(skewed);
    let fz = 1.0 - f.x - f.y;
    let s = step(0.0, -fz);
    let s2 = 2.0 * s - 1.0;
    var w = pow(vec3<f32>(-fz * s2, s - f.y * s2, s - f.x * s2), vec3<f32>(7.0));
    w /= w.x + w.y + w.z;
    w = max(w - HEX_MIN_WEIGHT, vec3<f32>(0.0));
    w /= w.x + w.y + w.z;
    var out: HexTaps;
    out.taps[0] = vec3<f32>(hex_hash(base + vec2<f32>(s, s)), w.x);
    out.taps[1] = vec3<f32>(hex_hash(base + vec2<f32>(s, 1.0 - s)), w.y);
    out.taps[2] = vec3<f32>(hex_hash(base + vec2<f32>(1.0 - s, s)), w.z);
    return out;
}

struct DetailSample {
    // Unnormalized, already reoriented onto the surface.
    normal: vec3<f32>,
    albedo: vec3<f32>,
    orm: vec3<f32>,
    // The layer's height (albedo alpha), 0..1.
    height: f32,
}

// One material's detail, projected by `pw`. `p` and its derivatives are world
// position over the detail tiling. `hex` hides the tile's repeats for up to
// three times the samples, their cells chosen at `cell`: `p` before any relief
// moved it, so relief can't carry a pixel into another cell's texture.
fn detail_sample(
    layer: u32,
    pw: vec3<f32>,
    p: vec3<f32>,
    cell: vec3<f32>,
    dp_dx: vec3<f32>,
    dp_dy: vec3<f32>,
    base_normal: vec3<f32>,
    strength: f32,
    hex: bool,
) -> DetailSample {
    var s = DetailSample(vec3(0.0), vec3(0.0), vec3(0.0), 0.0);
    for (var k = 0u; k < 3u; k++) {
        if pw[k] <= 0.0 {
            continue;
        }
        let b = projection_basis(k);
        let uv = vec2<f32>(dot(p, b[0]), dot(p, b[1]));
        let ddx = vec2<f32>(dot(dp_dx, b[0]), dot(dp_dx, b[1]));
        let ddy = vec2<f32>(dot(dp_dy, b[0]), dot(dp_dy, b[1]));
        var hexes: HexTaps;
        hexes.taps[0] = vec3<f32>(0.0, 0.0, 1.0);
        if hex {
            hexes = hex_taps(onto_axis(cell, k));
        }
        for (var t = 0u; t < 3u; t++) {
            let w = hexes.taps[t].z * pw[k];
            if w <= 0.0 {
                continue;
            }
            let at = uv + hexes.taps[t].xy;
            let tn = textureSampleGrad(detail_normal_array, detail_albedo_sampler, at, layer, ddx, ddy).xyz * 2.0 - 1.0;
            s.normal += whiteout(vec3<f32>(tn.xy * strength, tn.z), base_normal, b) * w;
            let albedo = textureSampleGrad(detail_albedo_array, detail_albedo_sampler, at, layer, ddx, ddy);
            s.albedo += albedo.rgb * w;
            s.height += albedo.a * w;
            s.orm += textureSampleGrad(detail_orm_array, detail_albedo_sampler, at, layer, ddx, ddy).rgb * w;
        }
    }
    return s;
}

// The micro tiling's grain is what it holds finer than this many of the near
// tiling's texels.
const GRAIN_TEXELS: f32 = 3.0;
const GRAIN_MAX_GAIN: f32 = 2.5;

// The brightness of one material's detail at mip `lod`, projected as
// `detail_sample` does.
fn detail_luma(layer: u32, pw: vec3<f32>, p: vec3<f32>, lod: f32) -> f32 {
    var luma = 0.0;
    for (var k = 0u; k < 3u; k++) {
        if pw[k] > 0.0 {
            luma += dot(textureSampleLevel(detail_albedo_array, detail_albedo_sampler, onto_axis(p, k), layer, lod).rgb, LUMA) * pw[k];
        }
    }
    return luma;
}

// --- Cliffs ---
// The clipmap is drawn from above, so its texels stretch down a face by
// 1/cos(slope): even its finest level blurs there, and where two materials meet
// it draws the boundary as streaks. On steep ground the layers are read again at
// the clipmap's own tiling and hex offsets, projected from the side, once at the
// pixel's footprint and once at the clipmap texel's. Both the colour and the
// layers' height blend are worked out again from the first; the second, which is
// what the clipmap saw, says what to take out of its scores and how much of its
// colour isn't the layers' own.

// The normal's y where that starts and where it's whole: 37 and 53 degrees.
const CLIFF_START: f32 = 0.8;
const CLIFF_FULL: f32 = 0.6;
// Layers scoring further below the winner than their texture could make up
// aren't sampled.
const CLIFF_REACH: f32 = 0.45;
// How crisply the materials meet, in height.
const CLIFF_BLEND_DEPTH: f32 = 0.1;
// Limits on the clipmap's brightness over its layers', which are its tints:
// further apart than this it's a boundary the two place differently.
const CLIFF_MAX_TINT: f32 = 1.4;

fn cliff_weight(normal_y: f32) -> f32 {
    return 1.0 - smoothstep(CLIFF_FULL, CLIFF_START, normal_y);
}

// The ground's rise along one clipmap texel in X and in Z, as world steps.
fn texel_steps(n: vec3<f32>, texel: f32) -> array<vec3<f32>, 2> {
    let fall = n.xz / max(n.y, 0.1);
    return array<vec3<f32>, 2>(vec3(1.0, -fall.x, 0.0) * texel, vec3(0.0, -fall.y, 1.0) * texel);
}

struct CliffSample {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    // The clipmap's scores, with each layer's own height in place of the blur.
    lead: vec4<f32>,
    // The clipmap's brightness over the layers it was drawn from.
    tint: f32,
}

fn cliff_sample(
    clip_albedo: vec3<f32>,
    lead: vec4<f32>,
    shares: vec4<f32>,
    pw: vec3<f32>,
    p: vec3<f32>,
    dp_dx: vec3<f32>,
    dp_dy: vec3<f32>,
    geo: vec3<f32>,
    texel: f32,
) -> CliffSample {
    let steps = texel_steps(geo, texel);
    var colors = array<vec3<f32>, 4>();
    var normals = array<vec3<f32>, 4>();
    var scores = vec4<f32>(-1e9);
    var clip_luma = 0.0;
    for (var i = 0u; i < 4u; i++) {
        if i >= detail.layer_count || lead[i] <= -CLIFF_REACH {
            continue;
        }
        let scale = 1.0 / detail.layer_macro[i];
        var near = vec4<f32>(0.0);
        var far = vec4<f32>(0.0);
        for (var k = 0u; k < 3u; k++) {
            if pw[k] <= 0.0 {
                continue;
            }
            let b = projection_basis(k);
            let to_uv = transpose(mat2x3<f32>(b[0], b[1])) * scale;
            let uv = to_uv * p;
            let hexes = hex_taps(uv);
            for (var t = 0u; t < 3u; t++) {
                let w = hexes.taps[t].z * pw[k];
                if w <= 0.0 {
                    continue;
                }
                let at = uv + hexes.taps[t].xy;
                near += textureSampleGrad(detail_albedo_array, detail_albedo_sampler, at, i, to_uv * dp_dx, to_uv * dp_dy) * w;
                far += textureSampleGrad(detail_albedo_array, detail_albedo_sampler, at, i, to_uv * steps[0], to_uv * steps[1]) * w;
                let tn = textureSampleGrad(detail_normal_array, detail_albedo_sampler, at, i, to_uv * dp_dx, to_uv * dp_dy).xyz * 2.0 - 1.0;
                normals[i] += whiteout(vec3<f32>(tn.xy * detail.layer_normal[i], tn.z), geo, b) * w;
            }
        }
        colors[i] = near.rgb;
        scores[i] = lead[i] + (near.a - far.a) * detail.layer_height_blend[i] * NEAR_HEIGHT_GAIN;
        clip_luma += dot(far.rgb, LUMA) * shares[i];
    }
    let top = max(max(scores.x, scores.y), max(scores.z, scores.w));
    let blend = max(scores - (top - CLIFF_BLEND_DEPTH), vec4<f32>(0.0));
    var albedo = vec3<f32>(0.0);
    var normal = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        albedo += colors[i] * blend[i];
        normal += normals[i] * blend[i];
    }
    let tint = clamp(dot(clip_albedo, LUMA) / max(clip_luma, 1e-4), 1.0 / CLIFF_MAX_TINT, CLIFF_MAX_TINT);
    return CliffSample(
        albedo / dot(blend, vec4<f32>(1.0)) * tint,
        normalize(normal),
        max(scores - top, vec4<f32>(-SHARE_DEPTH)),
        tint,
    );
}

// --- Relief ---
// Close to the viewer a layer's height (albedo alpha) shapes the ground: the
// view ray is followed until it meets the relief, and the materials are read
// where it does. The layer's mean height lies on the mesh, or in stereo the
// whole material hangs behind the surface as if under glass. The mesh stays as
// it was, so an outline against the sky doesn't change and nothing collides with
// the relief.

// Metres over which it fades out.
const RELIEF_START: f32 = 30.0;
const RELIEF_END: f32 = 90.0;
// Along the ray looking straight in and along the face, and halvings of the step
// it meets the relief in.
const RELIEF_STEPS: f32 = 12.0;
const RELIEF_GRAZING_STEPS: f32 = 28.0;
const RELIEF_HALVINGS: u32 = 4u;
const RELIEF_SHADOW_STEPS: u32 = 6u;
// The ray is taken as no nearer grazing than this, or it slides along the face
// for metres and tears the texture.
const RELIEF_MIN_COS: f32 = 0.3;

struct Relief {
    // World metres to move the materials' reads by: toward the eye where the
    // relief stands above the mesh.
    offset: vec3<f32>,
    // The sun reaching the bottom of it, past the rest of the relief.
    sun: f32,
}

// `depth` metres of layer `layer`'s near tiling, seen along unit `ray` at `p` on
// ground of normal `n` and lit from `to_sun`. `footprint` is the pixel's, metres.
fn relief_at(layer: u32, depth: f32, p: vec3<f32>, n: vec3<f32>, ray: vec3<f32>, to_sun: vec3<f32>, footprint: f32) -> Relief {
    let axis = leading_axis(n).index;
    let scale = 1.0 / detail.layer_tiling[layer];
    // The heaviest of the detail's own taps.
    let hexes = hex_taps(onto_axis(p, axis) * scale);
    var cell = hexes.taps[0];
    if hexes.taps[1].z > cell.z { cell = hexes.taps[1]; }
    if hexes.taps[2].z > cell.z { cell = hexes.taps[2]; }

    // Metres along the ray from the relief's top to its floor, and the share of
    // them before the mesh.
    let facing = -dot(ray, n);
    let cut = depth * smoothstep(0.05, RELIEF_MIN_COS, facing);
    let reach = cut / max(facing, RELIEF_MIN_COS);
    let mean_lod = f32(textureNumLevels(detail_albedo_array) - 1u);
    let above = 1.0 - textureSampleLevel(detail_albedo_array, detail_albedo_sampler, vec2(0.5), layer, mean_lod).a;
    let along = onto_axis(ray, axis) * scale * reach;
    let base = onto_axis(p, axis) * scale + cell.xy - along * above;
    let steps = ceil(mix(RELIEF_GRAZING_STEPS, RELIEF_STEPS, saturate(facing)));
    // Read no finer than two steps: one over a crack or a rib it never saw lands
    // in rows of ridges, and a wall steeper than the ray smears into hairs.
    let read = max(footprint * scale, 2.0 * length(along) / steps);
    let lod = max(log2(read * f32(textureDimensions(detail_albedo_array).x)), 0.0);
    var over_it = 0.0;
    var hit = 1.0;
    for (var i = 1.0; i <= steps; i += 1.0) {
        let t = i / steps;
        if 1.0 - textureSampleLevel(detail_albedo_array, detail_albedo_sampler, base + along * t, layer, lod).a <= t {
            hit = t;
            break;
        }
        over_it = t;
    }
    for (var i = 0u; i < RELIEF_HALVINGS; i++) {
        let t = 0.5 * (over_it + hit);
        if 1.0 - textureSampleLevel(detail_albedo_array, detail_albedo_sampler, base + along * t, layer, lod).a <= t {
            hit = t;
        } else {
            over_it = t;
        }
    }

    // Up from there to the sun, darkest where the relief stands highest over
    // the ray.
    var sun = 1.0;
    let rise = dot(to_sun, n);
    if rise > 0.02 {
        let out = onto_axis(to_sun, axis) * scale * cut * hit / max(rise, RELIEF_MIN_COS);
        let foot = base + along * hit;
        var over = 0.0;
        for (var i = 1u; i <= RELIEF_SHADOW_STEPS; i++) {
            let t = (f32(i) - 0.5) / f32(RELIEF_SHADOW_STEPS);
            let ground = 1.0 - textureSampleLevel(detail_albedo_array, detail_albedo_sampler, foot + out * t, layer, lod).a;
            over = max(over, hit * (1.0 - t) - ground);
        }
        sun = 1.0 - smoothstep(0.02, 0.16, over);
    }
    return Relief(ray * reach * (hit - above), sun);
}

// --- Sparkle ---
// Snow's grains are flat crystals: each mirrors the sun to one place, so a few
// of the many in view flash, and others as the eye moves. The ground is laid out
// in cells about a pixel across. A cell holds far more crystals than can be
// tried one by one, so whether one flashes, and where in the cell it lies, is
// drawn from a hash of the cell and of the direction that mirrors the sun at the
// eye. Two sizes of cell a factor of two apart are faded between, so that walking
// up to the snow doesn't change them all at once.

// Smallest cell, metres.
const GRAIN_SIZE: f32 = 0.003;
// How far that direction turns from one crystal's flash to the next's, in
// stereographic units, about half a radian each. The sun is half a degree across
// and small crystals blur it as much again, so most flashes 2 m off are gone when
// the eye has moved 4 cm, and the two eyes see different ones.
const GRAIN_TURN: f32 = 0.007;
// How far crystals lying in the surface tilt off its normal, as a slope, and the
// share of cells with one flashing: of those, over their spread (GGX), and of the
// ones standing at any angle, or there'd be next to no sparkle looking away from
// the sun.
const GRAIN_TILT: f32 = 0.35;
const GRAINS_LYING: f32 = 0.008;
const GRAINS_STANDING: f32 = 0.0028;
// The sun a slope gets, over what level ground does, below which none flash.
const SPARKLE_MIN_SUN: f32 = 0.35;
// Metres over which the sparkle fades out: past it, many crystals share a cell
// and their light is the snow's own.
const SPARKLE_START: f32 = 2.0;
const SPARKLE_END: f32 = 10.0;
// A flash's light, as shares of the sun's illuminance.
const SPARKLE_LIGHT: f32 = 2.0;
// Glints: the flashes of the largest crystals, which lie in the surface and so
// come where the snow best mirrors the sun. How many there are to each flash, and
// their light. Snow is near white already, so what tells them apart is their size.
const GLINT_SHARE: f32 = 0.1;
const GLINT_LIGHT: f32 = 5.0;
// Radius of a flash's dot and of a glint's, pixels.
const FLASH_DOT: f32 = 0.7;
const GLINT_DOT: f32 = 1.5;

// `lit` is the share of cells with a crystal flashing, `mirror` the direction
// that mirrors the sun at the eye, in `GRAIN_TURN`s, `spot` the radius of a
// flash's dot, metres.
fn grain_flash(xz: vec2<f32>, size: f32, lit: f32, mirror: vec2<f32>, spot: f32) -> f32 {
    let at = xz / size;
    let corner = floor(at);
    // Each cell changes crystal at its own moment.
    let turn = mirror + hex_hash(corner);
    let facing = floor(turn);
    let crystal = hex_hash(corner + 7919.0 * facing + vec2<f32>(4099.0, 1031.0));
    if crystal.x >= lit {
        return 0.0;
    }
    let flash = 1.0 - smoothstep(0.15, 0.5, distance(turn - facing, vec2<f32>(0.5)));
    // The dot is kept inside its cell. The fraction makes an even spread of the
    // few values that pass the test above.
    let radius = clamp(spot / size, 0.15, 0.45);
    let where_in = vec2<f32>(fract(crystal.x * 977.0), crystal.y);
    let centre = mix(vec2<f32>(radius), vec2<f32>(1.0 - radius), where_in);
    return flash * (1.0 - smoothstep(0.4 * radius, radius, distance(at - corner, centre)));
}

// The sun's light flashed to the eye, over its illuminance, by snow of shading
// normal `n` on a slope of normal `ground`.
fn sparkle(p: vec3<f32>, n: vec3<f32>, ground: vec3<f32>, to_eye: vec3<f32>, to_sun: vec3<f32>, footprint: f32) -> f32 {
    let half_way = normalize(to_eye + to_sun);
    let facing = max(dot(n, half_way), 0.0);
    let tilt = GRAIN_TILT * GRAIN_TILT;
    let spread = (tilt - 1.0) * facing * facing + 1.0;
    let sunlit = smoothstep(SPARKLE_MIN_SUN, 1.0, dot(ground, to_sun) / max(to_sun.y, 0.05));
    let lying = sunlit * GRAINS_LYING * facing * tilt / (3.1415927 * spread * spread);
    let lit = lying + sunlit * GRAINS_STANDING;
    let mirror = half_way.xz / ((1.0 + max(half_way.y, 0.0)) * GRAIN_TURN);
    let level = max(log2(1.6 * footprint / GRAIN_SIZE), 0.0);
    let size = GRAIN_SIZE * exp2(floor(level));
    let spot = FLASH_DOT * footprint;
    let fine = grain_flash(p.xz, size, lit, mirror, spot);
    let coarse = grain_flash(p.xz, 2.0 * size, lit, mirror, spot);
    // Glints' cells are four times as wide, to hold their dots, and so hold
    // sixteen times the crystals.
    let glints = 16.0 * GLINT_SHARE * lying;
    let glint_spot = GLINT_DOT * footprint;
    let glint_fine = grain_flash(p.xz, 4.0 * size, glints, mirror, glint_spot);
    let glint_coarse = grain_flash(p.xz, 8.0 * size, glints, mirror, glint_spot);
    return mix(
        SPARKLE_LIGHT * fine + GLINT_LIGHT * glint_fine,
        SPARKLE_LIGHT * coarse + GLINT_LIGHT * glint_coarse,
        fract(level),
    );
}

// What the terrain leaves of the ground's sun, and what the clouds do, from the
// field that shadows meshes, tested at the
// ground height the field recorded rather than the rendered one, which the
// distant LODs lower at peaks. `uv` is the world's, which the field covers,
// wrapping with the clipmap's sampler.
fn ground_sun(uv: vec2<f32>, beyond: f32) -> vec2<f32> {
    if dev.sun_shadow.valid < 0.5 {
        return vec2<f32>(1.0, dev.sun_shadow.clouds);
    }
    let looping = (flags & 8u) != 0u;
    if looping {
        return ground_sun_at(sun_shadow_field, vt_sampler, sun_shadow_copy(), uv, 2.0 * MIN_PENUMBRA);
    }
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        // Past the field, a surround's own shadow with the clouds' in it, which
        // the clipmap holds there in place of the cavity.
        return select(vec2<f32>(1.0, dev.sun_shadow.clouds), vec2<f32>(beyond, 1.0), (flags & 128u) != 0u);
    }
    // The sampler repeats, so keep the read on texel centres at the edges, or
    // it blends in the far edge's shadow.
    let half_texel = 0.5 / vec2<f32>(textureDimensions(sun_shadow_field));
    let inside = clamp(uv, half_texel, 1.0 - half_texel);
    return ground_sun_at(sun_shadow_field, vt_sampler, sun_shadow_copy(), inside, 2.0 * MIN_PENUMBRA);
}

// How far over its material's mean Simple's detail may brighten the ground. A
// pale stone in dark soil is many times the mean, and a tighter limit cuts it to
// one flat colour.
const SIMPLE_MAX_GAIN: f32 = 12.0;
// The brightness it stops at on steep ground, but for what is brighter yet: old
// snow's.
const SIMPLE_BRIGHTEST: f32 = 0.6;

// `TerrainShading::Simple`'s light off the ground at `world`, before exposure:
// lit as the Low tier's level meshes are, by the baked light (or the ambient)
// and a diffuse sun in the baked or field shadow, which the clipmap holds
// already applied (`VT_LIT` in `vt_composite.wesl`), per texel of its level.
@if(WILDERNESS_SIMPLE && !PREPASS_PIPELINE)
fn simple_ground(vt: VtSample, world: vec3<f32>) -> vec3<f32> {
    // Near the viewer, the leading material's detail over the clipmap: its
    // colour around its own mean, so the clipmap keeps the ground's.
    let fade = 1.0 - smoothstep(detail.near, detail.far, distance(view.world_position, world));
    let dx = dpdx(world);
    let dy = dpdy(world);
    if fade <= 0.001 {
        return vt.albedo.rgb;
    }
    let layer = leading_layer(world.xz, vt.id_level);
    // The grain alone: the detail's normal map and ORM cost a standalone
    // headset more than the relief they add at this tier.
    let scale = 1.0 / detail.layer_tiling[layer.index];
    // Down a face, projected from its side. The triangle's own slope costs
    // nothing and only says where the smooth normal is worth a read: the
    // projection would change at triangles' edges by it.
    var axis = Leader(1u, 1.0);
    // The clipmap's own brightness unlit, which the same read holds.
    var own = 0.0;
    let face = cross(dx, dy);
    if abs(face.y) < SIDE_CHECK * length(face) {
        let ground = textureSampleLevel(vt_normal_texture, vt_sampler, level_uv(world.xz, vt.id_level), vt.id_level, 0.0);
        axis = leading_axis(oct_decode(ground.rg));
        own = ground.a;
    }
    let at = onto_axis(world, axis.index);
    let at_dx = onto_axis(dx, axis.index);
    let at_dy = onto_axis(dy, axis.index);
    let near = textureSampleGrad(
        detail_albedo_array, detail_albedo_sampler, at * scale, layer.index, at_dx * scale, at_dy * scale,
    ).rgb;
    let lod = f32(textureNumLevels(detail_albedo_array) - 1u);
    let mean = textureSampleLevel(detail_albedo_array, detail_albedo_sampler, at * scale, layer.index, lod).rgb;
    var grain = min(near / max(mean, vec3<f32>(1e-4)), vec3<f32>(SIMPLE_MAX_GAIN));
    // Snow on a ledge is many times its cliff's mean: over snow the clipmap has
    // already drawn, it would come out brighter than any snow.
    let brighter = dot(near, LUMA) / max(dot(mean, LUMA), 1e-4);
    let room = max(max(dot(near, LUMA), SIMPLE_BRIGHTEST) / max(own, 1e-3), 1.0);
    grain *= min(room / max(brighter, 1e-4), 1.0);
    // The micro tiling's brightness alone: its hue is the near tiling's again.
    let micro_fade = (1.0 - smoothstep(detail.micro_near, detail.micro_far, distance(view.world_position, world)))
        * detail.micro_strength;
    let micro_tiling = detail.layer_micro[layer.index];
    if micro_tiling > 0.0 && micro_fade > 0.001 {
        let micro_scale = 1.0 / micro_tiling;
        let micro = textureSampleGrad(
            detail_albedo_array, detail_albedo_sampler,
            at * micro_scale, layer.index, at_dx * micro_scale, at_dy * micro_scale,
        ).rgb;
        let gain = clamp(dot(micro, LUMA) / max(dot(mean, LUMA), 1e-4), 1.0 / GRAIN_MAX_GAIN, GRAIN_MAX_GAIN);
        grain *= mix(1.0, gain, micro_fade);
    }
    return vt.albedo.rgb * mix(vec3<f32>(1.0), grain, detail.albedo_strength * fade * layer.strength * axis.strength);
}

@if(WILDERNESS_SIMPLE && !PREPASS_PIPELINE)
fn simple_output(color: vec3<f32>) -> FragmentOutput {
    var out: FragmentOutput;
    out.color = vec4<f32>(color, 1.0);
    // Without HDR every material tonemaps itself. Untonemapped, fog glowing
    // toward a low sun clips to raw colour beside a sky that doesn't, and the
    // ground at the horizon outshines it.
    @if(TONEMAP_IN_SHADER) {
        out.color = tone_mapping(out.color, view.color_grading);
    }
    return out;
}

@if(WILDERNESS_SIMPLE && WILDERNESS_VERTEX_FOG)
@fragment
fn fragment(in: TerrainVertex) -> FragmentOutput {
    let world = in.world_position.xyz;
    let vt = vt_sample(world.xz, vt_footprint(world.xz));
    let lit = simple_ground(vt, world) * view.exposure;
    @if(WILDERNESS_POOLED_MIST) {
        // At a triangle's edge a pixel can lie outside it, and what runs to 0
        // there run past.
        let submerged = max(vec2<f32>(in.haze.w, in.mist_light.w), vec2<f32>(0.0));
        let through = pool_ray_through(in.pool.xy, in.pool.zw, submerged);
        return simple_output(
            lit * in.haze.rgb * through + in.mist_light.rgb * (1.0 - through) + in.haze_light * (1.0 + through),
        );
    }
    @if(!WILDERNESS_POOLED_MIST)
    return simple_output(lit * in.fog_transmittance + in.fog_light);
}

@if(!WILDERNESS_VERTEX_FOG)
@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    if (flags & 1u) != 0u {
        var out: FragmentOutput;
        out.color = vec4(1.0);
        return out;
    }
    // Debug: flat colour, no texture reads or lighting (`TerrainDebugView::Flat`).
    // WESL drops an `@if` block's braces, so its names share the function's scope.
    @if(WILDERNESS_FLAT) {
        var flat_out: FragmentOutput;
        flat_out.color = vec4(0.35, 0.35, 0.32, 1.0);
        return flat_out;
    }

    var in_modified = in;
    // Derivatives before any branch: the clay early-out below is uniform, but
    // the clipmap's level loop isn't.
    let footprint = vt_footprint(in.world_position.xz);

    let texture_size = vec2<f32>(textureDimensions(heightmap_texture));
    let world_size = texture_size * texel_size;
    let uv = in.world_position.xz / world_size + 0.5;

    // Clay display mode (flags bit4): shading is stale — unbaked edits,
    // or no bake has landed yet — so ignore the baked RVT entirely and render
    // neutral grey clay lit by the real lights, with normals from position
    // derivatives (faceted, deliberately: it reads as sculpting clay and
    // needs nothing baked). The mask overlay stays visible — masking is part
    // of the modeling session clay exists for.
    @if(WILDERNESS_CLAY)
    if (flags & 16u) != 0u {
        var clay_in = in;
        var n = normalize(cross(dpdy(in.world_position.xyz), dpdx(in.world_position.xyz)));
        n = select(n, -n, n.y < 0.0);
        clay_in.world_normal = n;
        var albedo = vec3<f32>(0.5);
        @if(WILDERNESS_EDIT_OVERLAY) {
        let clay_overlay_uv = select(clamp(uv, vec2(0.0), vec2(1.0)), fract(uv), (flags & 8u) != 0u);
        let clay_overlay = textureSample(edit_overlay_texture, heightmap_sampler, clay_overlay_uv).r;
        albedo = mix(albedo, vec3<f32>(1.0, 0.25, 0.05), clay_overlay * 0.5);
        }
        var clay_pbr = pbr_input_from_standard_material(clay_in, is_front);
        clay_pbr.material.base_color = vec4<f32>(albedo, 1.0);
        clay_pbr.material.perceptual_roughness = 0.95;
        clay_pbr.material.metallic = 0.0;
        clay_pbr.diffuse_occlusion = vec3<f32>(1.0);
        @if(PREPASS_PIPELINE)
        let out = deferred_output(clay_in, clay_pbr);
        @if(!PREPASS_PIPELINE)
        var out: FragmentOutput;
        @if(!PREPASS_PIPELINE) {
        // Sun visibility 1.0: there's no valid bake to shadow with.
        out.color = terrain_apply_lighting(clay_pbr, 1.0, 0.0, no_baked_light(), 0.0);
        out.color = main_pass_post_lighting_processing(clay_pbr, out.color);
        }
        return out;
    }

    // The splat, composited into the clipmap instead of blended per fragment.
    let vt = vt_sample(in.world_position.xz, footprint);
    let base_normal = vt.normal;
    // Baked light needs the shading normal, so it's sampled after the detail
    // overlay below; until then the shadow field's sun visibility stands.
    var ground_shade = vec2<f32>(1.0);
    var relief_sun = 1.0;
    var grains = 0.0;
    @if(!WILDERNESS_SIMPLE) {
        ground_shade = ground_sun(uv, vt.albedo.a);
    }

    @if(WILDERNESS_SIMPLE && !PREPASS_PIPELINE) {
        var simple_color = simple_ground(vt, in.world_position.xyz) * view.exposure;
        if fog.density + fog.molecule_density + fog.aerosol_density > 0.0 {
            let simple_edge = edge_shares(in.world_position.xyz);
            let simple_fog = fog_at_edge(simple_edge.x, in.world_position.xyz);
            let simple_layers = fog_layers(simple_fog, mist_pool, vt_sampler, view.world_position, in.world_position.xyz);
            var simple_sunlit = fog_sunlit_share(simple_fog, fog_shadow_volume, vt_sampler, sun_shadow_copy(), view.world_position, in.world_position.xyz, simple_layers.xyz);
            simple_sunlit = mix(simple_sunlit, 1.0, simple_edge.x);
            simple_color = apply_fog_layers(simple_fog, simple_layers, simple_color, view.world_position, in.world_position.xyz, view.exposure, simple_sunlit);
            if simple_edge.y > 0.0 {
                simple_color = mix(simple_color, past_edge(in.world_position.xyz, simple_layers), simple_edge.y);
            }
        }
        return simple_output(simple_color);
    }

    let cam_dist = distance(view.world_position, in.world_position.xyz);

    // Near-range detail overlay, faded with distance. Skipped entirely past the
    // fade range so far terrain pays none of the detail samples. Derivatives are
    // taken outside the branch so the guarded samples keep correct mip selection.
    // Debug: no detail overlay (`TerrainDebugView::NoDetail`).
    let detail_fade = select(1.0 - smoothstep(detail.near, detail.far, cam_dist), 0.0, dev.debug_view == 4u);
    let world_dx = dpdx(in.world_position.xyz);
    let world_dy = dpdy(in.world_position.xyz);

    var macro_normal = base_normal;
    var macro_albedo = vt.albedo.rgb;
    var geo = base_normal;
    var pw = vec3<f32>(0.0);
    var shares = vec4<f32>(0.0);
    var lead = vec4<f32>(-SHARE_DEPTH);
    let layered_near = detail_fade > 0.001 && (flags & 4u) == 0u;
    // By the triangle's own slope and the clipmap's, which cost no reads: a little
    // generous, as the smooth normal decides below. By the triangle's alone, the
    // cliff detail stops short at some triangles' edges.
    let face_y = min(abs(normalize(cross(world_dx, world_dy)).y), base_normal.y);
    let maybe_cliff = face_y < CLIFF_START + 0.05 && dev.debug_view != 4u;
    if layered_near || maybe_cliff {
        // The clipmap supplies the layers' weights, from the finest level
        // covering this point.
        let weights = weights_bspline(level_uv(in.world_position.xz, vt.id_level), vt.id_level + dev.vt.count);
        // Each layer's height-blend score below the winner's, and from that its
        // share of the clipmap's colour.
        let top_weight = max(max(weights.x, weights.y), max(weights.z, weights.w));
        lead = SHARE_DEPTH * (weights / max(top_weight, 1e-4) - 1.0);
        shares = max(lead + COMPOSITE_DEPTH, vec4<f32>(0.0));
        shares /= dot(shares, vec4<f32>(1.0));
        geo = geo_normal_at(in.world_position.xz);
        pw = projection_weights(geo);
    }
    // What the near field's relief is laid over: the bare ground, or a cliff's.
    var relief = geo;
    let steep = cliff_weight(geo.y);
    var cliff_tint = 1.0;
    if maybe_cliff && steep > 0.001 {
        let cliff = cliff_sample(
            vt.albedo.rgb, lead, shares, pw, in.world_position.xyz, world_dx, world_dy, geo, vt.texel,
        );
        macro_albedo = mix(macro_albedo, cliff.albedo, steep);
        macro_normal = normalize(mix(base_normal, cliff.normal, steep));
        relief = normalize(mix(geo, cliff.normal, steep));
        lead = mix(lead, cliff.lead, steep);
        cliff_tint = cliff.tint;
    }

    // Where the materials are read: the surface, or its relief.
    var ground = in.world_position.xyz;
    let to_eye = (view.world_position - in.world_position.xyz) / max(cam_dist, 1e-3);
    let relief_fade = 1.0 - smoothstep(RELIEF_START, RELIEF_END, cam_dist);
    if layered_near && relief_fade > 0.001 && any(detail.layer_relief > vec4<f32>(0.0)) {
        var leader = 0u;
        for (var i = 1u; i < detail.layer_count; i++) {
            if lead[i] > lead[leader] { leader = i; }
        }
        // Shallower toward a layer with less, so a boundary has no step.
        let near_lead = max(lead + SHARE_DEPTH * 0.5, vec4<f32>(0.0));
        let depth = relief_fade * dot(near_lead, detail.layer_relief) / dot(near_lead, vec4<f32>(1.0));
        if depth > 0.004 {
            var to_sun = geo;
            if lights.n_directional_lights > 0u {
                to_sun = lights.directional_lights[0].direction_to_light;
            }
            let cut = relief_at(leader, depth, ground, geo, -to_eye, to_sun, max(length(world_dx), length(world_dy)));
            ground += cut.offset;
            relief_sun = mix(1.0, cut.sun, relief_fade);
        }
    }

    var world_normal = macro_normal;
    var albedo = macro_albedo;
    var rough = vt.roughness;
    var ao = 1.0;
    if detail_fade > 0.001 && (flags & 4u) != 0u {
        // Single-layer detail (standalone): the leading material's grain over the
        // clipmap.
        let leading = leading_layer(in.world_position.xz, vt.id_level);
        let id0 = leading.index;
        let single_fade = detail_fade * leading.strength;

        // The clipmap already holds this albedo array blended at macro tiling, so
        // the detail must contribute *variation*, not colour, or the two multiply
        // into albedo squared. The coarsest mip is the layer's own mean, so the
        // grain is unit-mean by construction.
        let strength = detail.layer_normal[id0] * detail.normal_strength * single_fade;
        let scale = 1.0 / detail.layer_tiling[id0];
        let da_lod = f32(textureNumLevels(detail_albedo_array) - 1u);
        let d = detail_sample(
            id0, projection_weights(base_normal), in.world_position.xyz * scale, in.world_position.xyz * scale,
            world_dx * scale, world_dy * scale,
            base_normal, strength, false,
        );
        let da_avg = textureSampleLevel(detail_albedo_array, detail_albedo_sampler, vec2(0.5), id0, da_lod).rgb;
        world_normal = normalize(d.normal);

        // Grain is the detail's *brightness* around its own mean, capped: a
        // per-channel ratio amplified grass's near-zero blue up to ~6× and tinted
        // rock purple. Brightness can't change hue.
        let grain = min(dot(d.albedo, LUMA) / max(dot(da_avg, LUMA), 1e-4), 3.0);
        albedo *= mix(1.0, grain, detail.albedo_strength * single_fade);
        rough = mix(vt.roughness, d.orm.g * detail.layer_roughness[id0], single_fade);
        ao = mix(1.0, d.orm.r, single_fade);
    } else if detail_fade > 0.001 {
        // The near field, drawn from the materials themselves: each layer's full
        // albedo, normal and roughness at its real-scale tiling, height-blended
        // per pixel, rather than the clipmap's texels. Below, the clipmap's
        // colour supplies the macro variation the near colour carries.
        let mean_lod = f32(textureNumLevels(detail_albedo_array) - 1u);
        let micro_fade = (1.0 - smoothstep(detail.micro_near, detail.micro_far, cam_dist)) * detail.micro_strength;
        let footprint_m = max(length(world_dx), length(world_dy));
        var samples: array<DetailSample, 4>;
        var scores = array<f32, 4>(-1e9, -1e9, -1e9, -1e9);
        var top = -1e9;
        var macro_mean = vec3<f32>(0.0);
        for (var i = 0u; i < 4u; i++) {
            if i >= detail.layer_count || lead[i] <= -NEAR_REACH {
                continue;
            }
            let scale = 1.0 / detail.layer_tiling[i];
            samples[i] = detail_sample(
                i, pw, ground * scale, in.world_position.xyz * scale, world_dx * scale, world_dy * scale, relief,
                detail.layer_normal[i] * detail.normal_strength, true,
            );
            let mean = textureSampleLevel(detail_albedo_array, detail_albedo_sampler, vec2(0.5), i, mean_lod);
            macro_mean += mean.rgb * shares[i];
            // The same material at a much smaller tiling, for its relief and
            // for the grain finer than the texels above. The rest of its colour
            // would lay a second pattern over the material's own.
            if detail.layer_micro[i] > 0.0 && micro_fade > 0.001 {
                let micro_scale = 1.0 / detail.layer_micro[i];
                let micro = detail_sample(
                    i, pw, ground * micro_scale, ground * micro_scale, world_dx * micro_scale, world_dy * micro_scale,
                    normalize(samples[i].normal), detail.layer_normal[i] * detail.normal_strength * micro_fade, false,
                );
                samples[i].normal = micro.normal;
                let texels = f32(textureDimensions(detail_albedo_array).x);
                let coarse = max(GRAIN_TEXELS * detail.layer_tiling[i] / texels, footprint_m);
                let blurred = detail_luma(i, pw, ground * micro_scale, log2(coarse * micro_scale * texels));
                let grain = clamp(dot(micro.albedo, LUMA) / max(blurred, 1e-4), 1.0 / GRAIN_MAX_GAIN, GRAIN_MAX_GAIN);
                samples[i].albedo *= mix(1.0, grain, micro_fade);
                // Blend on the fine relief too: a large tiling's height changes
                // over metres, and an edge that follows it is one smooth cut.
                samples[i].height = mix(samples[i].height, micro.height, 0.5 * micro_fade);
            }
            // Around the layer's mean height, so on average a boundary stays
            // where the clipmap drew it.
            scores[i] = lead[i] + (samples[i].height - mean.a) * detail.layer_height_blend[i] * NEAR_HEIGHT_GAIN;
            top = max(top, scores[i]);
        }
        // Crisp where the fine relief breaks the edge up, softer past it, where
        // only large-scale height is left to shape it.
        let blend_depth = mix(DETAIL_BLEND_DEPTH_FAR, DETAIL_BLEND_DEPTH, micro_fade / max(detail.micro_strength, 1e-3));
        var near_albedo = vec3<f32>(0.0);
        var near_normal = vec3<f32>(0.0);
        var near_rough = 0.0;
        var near_ao = 0.0;
        var total = 0.0;
        for (var i = 0u; i < 4u; i++) {
            let b = max(scores[i] - (top - blend_depth), 0.0);
            if b <= 0.0 {
                continue;
            }
            near_albedo += samples[i].albedo * b;
            near_normal += samples[i].normal * b;
            near_rough += samples[i].orm.g * detail.layer_roughness[i] * b;
            near_ao += samples[i].orm.r * b;
            grains += detail.layer_sparkle[i] * b;
            total += b;
        }
        let inv = 1.0 / max(total, 1e-4);
        // The clipmap's colour over the plain mix of the same layers' means is
        // what it adds at macro scale: mask tints, broad tiling variation. Carried
        // as brightness only, so it can't shift hue.
        // On a cliff the clipmap's smears would come along with it, so only the tints.
        let clip_ratio = clamp(dot(vt.albedo.rgb, LUMA) / max(dot(macro_mean, LUMA), 1e-4), 0.3, 3.0);
        let macro_ratio = mix(clip_ratio, cliff_tint, steep);
        albedo = mix(macro_albedo, near_albedo * inv * macro_ratio, detail_fade);
        world_normal = normalize(mix(macro_normal, normalize(near_normal), detail_fade));
        rough = mix(vt.roughness, near_rough * inv, detail_fade);
        ao = mix(1.0, near_ao * inv, detail_fade);
        grains *= inv;
    }
    in_modified.world_normal = world_normal;

    @if(WILDERNESS_EDIT_OVERLAY) {
    // Editor mask visualization: tint the albedo where the overlay is painted.
    // Applied to albedo (not post-lighting) so it shades plausibly and works in
    // the deferred path too. `fract` wraps the sample on looping terrain.
    let overlay_uv = select(clamp(uv, vec2(0.0), vec2(1.0)), fract(uv), (flags & 8u) != 0u);
    let overlay = textureSample(edit_overlay_texture, heightmap_sampler, overlay_uv).r;
    albedo = mix(albedo, vec3<f32>(1.0, 0.25, 0.05), overlay * 0.5);
    }

    var pbr_input = pbr_input_from_standard_material(in_modified, is_front);
    pbr_input.material.base_color = vec4<f32>(albedo, 1.0);
    pbr_input.material.perceptual_roughness = rough;
    pbr_input.material.metallic = 0.0;
    // The detail AO darkens only ambient/indirect, never the direct sun.
    pbr_input.diffuse_occlusion = vec3<f32>(ao);
    // Debug: no baked light (`TerrainDebugView::NoBakedLight`).
    var baked = no_baked_light();
    if dev.debug_view != 6u {
        baked = baked_light_at(in.world_position.xz, pbr_input.N);
    }
    if baked.found {
        // Past the heightmap a surround's own shadow is finer than the baked one.
        let past = (flags & 128u) != 0u && (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)));
        ground_shade.x = select(baked.sun_visibility, min(baked.sun_visibility, ground_shade.x), past);
    }
    var sun_vis = ground_shade.x * ground_shade.y * relief_sun;
    var soft = 0.0;
    if fog.density > 0.0 && fog.pool_inv_size.x > 0.0 {
        let ground = in.world_position.xyz;
        let here = pool_read(fog.pool_inv_size, fog.pool_reach, mist_pool, vt_sampler, ground.xz);
        let left = sun_under_mist(fog.density, fog.falloff, here, ground.y, fog.sun_direction.y);
        // The mist takes the sun at its top, over what shades the ground.
        var above = ground_shade.x * ground_shade.y;
        if all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) {
            let top = vec3<f32>(ground.x, max(ground.y, here.x), ground.z);
            above = sun_visibility(sun_shadow_field, vt_sampler, sun_shadow_copy(), top);
        }
        soft = left.y * above;
        sun_vis *= left.x;
    }

    @if(PREPASS_PIPELINE)
    let out = deferred_output(in_modified, pbr_input);
    @if(!PREPASS_PIPELINE)
    var out: FragmentOutput;
    // Debug: output one value unlit so the tonemapper shows it as a literal
    // grayscale value.
    @if(!PREPASS_PIPELINE)
    if dev.debug_view == 1u {
        out.color = vec4<f32>(vec3<f32>(vt.albedo.a), 1.0);
    } else if dev.debug_view == 2u {
        out.color = vec4<f32>(vec3<f32>(sun_vis), 1.0);
    } else if dev.debug_view == 7u {
        out.color = vec4<f32>(albedo, 1.0);
    } else {
        var flash = 0.0;
        let sparkle_fade = 1.0 - smoothstep(SPARKLE_START, SPARKLE_END, cam_dist);
        if grains * sparkle_fade > 0.001 && sun_vis > 0.001 && lights.n_directional_lights > 0u {
            flash = grains * sparkle_fade * sparkle(
                in.world_position.xyz, world_normal, geo, to_eye, lights.directional_lights[0].direction_to_light,
                footprint,
            );
        }
        out.color = terrain_apply_lighting(pbr_input, sun_vis, soft, baked, flash);
        out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    }

    return out;
}

}  // @if(WILDERNESS_SHADE)

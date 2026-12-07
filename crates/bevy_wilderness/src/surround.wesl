// Reads of a clipmap's surround (`TerrainSurround`): layers of coarser ground
// around the heightmap, each wider than the one inside it, the last reaching
// the horizon. Shared by the terrain, the composite and the shadow bake, so
// the three agree on the ground to the texel.
//
// A layer's images are arrays, one slice per layer, finest first, and every
// layer covers `texel × size` metres about its centre.

// Matches `SurroundParams`.
struct Surround {
    // The heights' R16 encode range, metres, shared by every layer.
    minmax: vec2<f32>,
    // Width of the band at the heightmap's edge that fades to the surround,
    // metres: inside it for masks and the sun, outside it for heights.
    blend: f32,
    count: u32,
    // Per layer: centre XZ, metres per height texel, width of the band inside
    // its edge that fades to the next layer (masks and the sun; heights come
    // already faded).
    layers: array<vec4<f32>, 4>,
}

// The layers behind a point: one, or two where a layer fades into the next.
struct SurroundPick {
    layer: vec2<u32>,
    weight: vec2<f32>,
}

// A layer's say at `xz`: 1 well inside it, easing to 0 at its edge. The last
// layer has no edge: past it, its border carries on.
fn surround_layer_weight(s: Surround, size: vec2<f32>, xz: vec2<f32>, k: u32) -> f32 {
    if k + 1u >= s.count {
        return 1.0;
    }
    let layer = s.layers[k];
    let inside = 0.5 * layer.z * size - abs(xz - layer.xy);
    return smoothstep(0.0, 1.0, min(inside.x, inside.y) / layer.w);
}

fn surround_pick(s: Surround, size: vec2<f32>, xz: vec2<f32>) -> SurroundPick {
    for (var k = 0u; k < s.count; k++) {
        let w = surround_layer_weight(s, size, xz, k);
        if w >= 1.0 {
            return SurroundPick(vec2<u32>(k, k), vec2<f32>(1.0, 0.0));
        }
        if w > 0.0 {
            return SurroundPick(vec2<u32>(k, k + 1u), vec2<f32>(w, 1.0 - w));
        }
    }
    return SurroundPick(vec2<u32>(0u, 0u), vec2<f32>(1.0, 0.0));
}

// The heightmap's say in the ground's masks and sun at `xz`, `half` being half
// its extent: 1 well inside it, easing to 0 at its edge.
fn surround_detail_weight(s: Surround, half: vec2<f32>, xz: vec2<f32>) -> f32 {
    let inside = half - abs(xz);
    return smoothstep(0.0, 1.0, min(inside.x, inside.y) / s.blend);
}

// One layer of `tex` at `xz`, bilinear, clamped to the layer. `at` is where a
// texel's value sits within it: 0 for heights (texel `i` is `i` texels from
// the corner, as the clipmap's heightmap), 0.5 for images made of whole-texel
// averages.
fn surround_layer_read(tex: texture_2d_array<f32>, s: Surround, size: vec2<f32>, xz: vec2<f32>, k: u32, at: f32) -> vec4<f32> {
    let layer = s.layers[k];
    let dims = vec2<i32>(textureDimensions(tex));
    let uv = (xz - layer.xy) / (layer.z * size) + 0.5;
    let pos = uv * vec2<f32>(dims) - at;
    let p0 = vec2<i32>(floor(pos));
    let f = pos - floor(pos);
    let top = dims - 1;
    let v00 = textureLoad(tex, clamp(p0, vec2(0), top), k, 0);
    let v10 = textureLoad(tex, clamp(p0 + vec2(1, 0), vec2(0), top), k, 0);
    let v01 = textureLoad(tex, clamp(p0 + vec2(0, 1), vec2(0), top), k, 0);
    let v11 = textureLoad(tex, clamp(p0 + vec2(1, 1), vec2(0), top), k, 0);
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

// `tex` at `xz` across the layers behind it. `size` is the height layers' size
// in texels, which sets every layer's extent whatever `tex`'s own size.
fn surround_read(tex: texture_2d_array<f32>, s: Surround, size: vec2<f32>, xz: vec2<f32>, at: f32) -> vec4<f32> {
    let pick = surround_pick(s, size, xz);
    var value = surround_layer_read(tex, s, size, xz, pick.layer.x, at) * pick.weight.x;
    if pick.weight.y > 0.0 {
        value += surround_layer_read(tex, s, size, xz, pick.layer.y, at) * pick.weight.y;
    }
    return value;
}

// Whether a heightmap of half extent `half` and `texel` metres a texel holds
// `xz`: its last texel sits one texel short of its far edge.
fn heightmap_holds(half: vec2<f32>, texel: f32, xz: vec2<f32>) -> bool {
    return all(xz >= -half) && all(xz <= half - texel);
}

// The finest layer whose height texels span `xz`, else the last.
fn surround_layer_at(s: Surround, size: vec2<f32>, xz: vec2<f32>) -> u32 {
    var k = s.count - 1u;
    for (var i = 2; i >= 0; i--) {
        let layer = s.layers[i];
        let pos = (xz - layer.xy) / layer.z + 0.5 * size;
        let holds = u32(i) + 1u < s.count && all(pos >= vec2(0.0)) && all(pos <= size - 1.0);
        k = select(k, u32(i), holds);
    }
    return k;
}

// The surround's height (world Y) at `xz`: one layer's, with no fade between
// layers or to the heightmap. The heights come already faded (each layer to
// the next at its edge, the first to the heightmap around it), so the layers
// meet without a step.
fn surround_height(heights: texture_2d_array<f32>, s: Surround, xz: vec2<f32>) -> f32 {
    let size = vec2<f32>(textureDimensions(heights));
    let h = surround_layer_read(heights, s, size, xz, surround_layer_at(s, size, xz), 0.0).r;
    return h * (s.minmax.y - s.minmax.x) + s.minmax.x;
}

// The spacing of the surround's heights behind `xz`, metres.
fn surround_texel_size(heights: texture_2d_array<f32>, s: Surround, xz: vec2<f32>) -> f32 {
    let size = vec2<f32>(textureDimensions(heights));
    return s.layers[surround_layer_at(s, size, xz)].z;
}

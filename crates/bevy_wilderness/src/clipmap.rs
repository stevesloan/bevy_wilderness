use std::f32::consts::{FRAC_PI_2, PI};

use bevy::{
    camera::{primitives::Aabb, visibility::NoAutoAabb},
    light::NotShadowCaster,
    pbr::ExtendedMaterial,
    prelude::*,
    render::render_resource::TextureFormat,
};

use crate::holes::{HoleBuffer, HoleShape};
use crate::material::{DetailParams, DevParams, GridMaterial};
use crate::mesh::{ClipmapPart, ClipmapParts, build_clipmap_parts};
use crate::height_fog::HeightFogParams;
use crate::quality::{TerrainFog, TerrainQuality};
use crate::rvt::ClipmapRvt;
use crate::texture::looping_rvt_sampler;

/// Maximum number of terrain material layers, blended per pixel by their
/// procedural slope/height weights. Bounded by the `Vec4` lanes in
/// `TerrainParams`; widen those to raise it.
pub const MAX_TERRAIN_LAYERS: usize = 4;

/// Slope-angle band a layer occupies (degrees from horizontal), e.g. grass on
/// flat ground, dirt on mid slopes, rock on cliffs. The layer's weight ramps in
/// over `blend_deg` above `min_deg` and out over `blend_deg` below `max_deg`.
/// Use `min_deg = 0` for "no lower bound" and `max_deg = 90` for "up to vertical".
#[derive(Clone, Debug)]
pub struct SlopeRule {
    pub min_deg: f32,
    pub max_deg: f32,
    /// Angular range (degrees) over which the layer blends in/out at each edge.
    pub blend_deg: f32,
}

/// World-height band a layer occupies (meters), e.g. snow above a snowline. The
/// weight ramps in over `blend` above `min` and out over `blend` below `max`.
/// Use a very negative `min` / very large `max` for an open-ended band.
#[derive(Clone, Debug)]
pub struct HeightRule {
    pub min: f32,
    pub max: f32,
    pub blend: f32,
}

/// Terrain-curvature band a layer occupies, on the baked cavity scale: 0 a
/// deep hollow, 0.5 flat or evenly sloped, 1 a sharp ridge (the depression
/// angle of the surrounding ~16 m ring, ±15° mapped to 0..1 — view it with the
/// `dev-controls` cavity debug view). Same band shape as [`SlopeRule`].
///
/// Places material by *shape*: sediment and scree collect in gullies and
/// hollows, ridges are scoured to rock — what slope and height alone can't
/// express (a gully and a ridge of equal slope look the same to them).
#[derive(Clone, Debug)]
pub struct CavityRule {
    pub min: f32,
    pub max: f32,
    pub blend: f32,
}

/// A single tiling material layer in a [`Clipmap`]'s splat set. Placement is
/// procedural: a layer appears where its optional [`SlopeRule`], [`HeightRule`]
/// and [`CavityRule`] bands overlap (a layer with none is present everywhere).
/// No control map.
#[derive(Clone, Debug)]
pub struct TerrainLayer {
    /// World-space size of one texture tile in the clipmap, in meters: large
    /// enough that repetition doesn't show from a distance.
    pub tiling_scale: f32,
    /// World-space size of one tile up close, where the material is drawn
    /// directly rather than from the clipmap, or grains it (single-layer detail):
    /// the scan's real size, so it shows at the scale it was captured.
    pub detail_tiling: f32,
    /// A much smaller tiling of the same material for the last metres before
    /// the camera, adding its relief to the normal and nothing to the colour
    /// (two-layer detail only): sharpness for a layer whose real scale is
    /// coarse up close.
    /// `None` for a layer already sharp at `detail_tiling`.
    pub micro_tiling: Option<f32>,
    /// Strength of this layer's height relief in height-based blending.
    /// 0 falls back to weight blending; higher lets the layer's alpha-channel
    /// height dominate transitions.
    pub height_blend: f32,
    /// Detail-normal perturbation strength. 0 disables the normal map, 1 is full.
    pub normal_strength: f32,
    /// Multiplier on the layer's ORM roughness channel.
    pub roughness: f32,
    /// Metres its height map spans close to the viewer, its mean on the ground's
    /// surface, as parallax with its own sun shadow; 0 leaves it flat. Per-pixel,
    /// so only under [`TerrainShading::Full`](crate::TerrainShading::Full).
    pub relief: f32,
    /// How strongly its grains glint in the sun, as snow's do: 1 is bright, dry
    /// snow, 0 none. Only under `Full`, as `relief`.
    pub sparkle: f32,
    /// Slope-angle band this layer occupies (none = any slope).
    pub slope: Option<SlopeRule>,
    /// World-height band this layer occupies (none = any height).
    pub height: Option<HeightRule>,
    /// Curvature band this layer occupies (none = any shape).
    pub cavity: Option<CavityRule>,
    /// Band of one [`Clipmap::masks`] channel this layer occupies (none = any).
    pub mask: Option<MaskRule>,
}

/// A layer's band in one channel of [`Clipmap::masks`], shaped like the other
/// rules: full weight inside `min..max`, ramping to zero over `blend` outside.
/// Without masks on the clipmap the rule reads 0.
#[derive(Clone, Debug)]
pub struct MaskRule {
    /// Channel index, 0..4 (R, G, B, A).
    pub channel: u8,
    pub min: f32,
    pub max: f32,
    pub blend: f32,
}

/// Up to four 0..1 channels covering the terrain like the heightmap does, at any
/// resolution: placement inputs for [`MaskRule`]s, and colour for the
/// [`tints`](Self::tints) they drive.
#[derive(Clone, Debug)]
pub struct TerrainMasks {
    /// RGBA image. Load it linear (`is_srgb = false`).
    pub image: Handle<Image>,
    /// One per channel, applied over the blended layers.
    pub tints: [MaskTint; 4],
}

/// An albedo multiplier one mask channel applies, ramping in as the channel
/// rises from `from` to `to`: variation tens of metres across that tiling
/// layers can't give, such as damp hollows or pale scree. The default does
/// nothing.
#[derive(Clone, Copy, Debug)]
pub struct MaskTint {
    /// Albedo multiplier at full effect.
    pub color: Vec3,
    pub strength: f32,
    pub from: f32,
    pub to: f32,
}

impl Default for MaskTint {
    fn default() -> Self {
        Self { color: Vec3::ONE, strength: 0.0, from: 0.0, to: 1.0 }
    }
}

/// The near-range detail overlay: per-material high-frequency textures blended
/// over the RVT near the camera and faded out with distance, for close-up
/// fidelity the RVT's texel density can't hold.
#[derive(Clone, Debug)]
pub struct DetailConfig {
    /// Per-material detail albedo array (`2d_array`, one slice per layer).
    pub albedo_array: Handle<Image>,
    /// Per-material detail normal array (`2d_array`), for close-up relief.
    pub normal_array: Handle<Image>,
    /// Per-material detail ORM array (`2d_array`), for close-up roughness/AO.
    pub orm_array: Handle<Image>,
    /// Unused: each layer's [`detail_tiling`](TerrainLayer::detail_tiling)
    /// sizes its detail.
    pub tiling: f32,
    /// Detail-normal perturbation strength.
    pub normal_strength: f32,
    /// Detail-albedo grain strength.
    pub albedo_strength: f32,
    /// Camera distances (meters) over which the overlay fades out.
    pub near: f32,
    pub far: f32,
    /// Camera distances (meters) over which layers' `micro_tiling` fades out.
    pub micro_near: f32,
    pub micro_far: f32,
    /// How strongly the micro tiling applies, 0..1.
    pub micro_strength: f32,
}

/// The component defining a clipmap.
/// <https://hhoppe.com/gpugcm.pdf>
#[derive(Component)]
pub struct Clipmap {
    /// Half width of the grid
    /// Stored as half because the full width must be even.
    pub half_width: u32,

    /// Number of LOD levels to generate.
    /// Each next level covers 2x area of previous one.
    pub levels: u32,

    /// Base scale of the LOD square in world units.
    pub base_scale: f32,

    /// Physical size of one texel in meters.
    pub texel_size: f32,

    /// The entity to follow.
    pub target: Entity,

    /// Heightmap texture: single-channel `R16Unorm`, `is_srgb = false`.
    ///
    /// A **CPU-resident heightmap is a supported mode**: keep the image
    /// `RenderAssetUsages::MAIN_WORLD | RENDER_WORLD` (the loader default) and
    /// `Heightfield` queries work; an editor may own the image, mutate its texels
    /// (the vertex shader displaces from it, so geometry follows next frame with
    /// no mesh rebuild), and request a `RebakeRequested` re-bake for the shading
    /// (both `editing`-feature API).
    pub heightmap: Handle<Image>,

    /// Albedo texture array (`2d_array`), one slice per layer. The alpha channel
    /// stores per-texel height, used for height-based blending.
    pub albedo_array: Handle<Image>,

    /// Tangent-space normal-map array (`2d_array`), one slice per layer.
    pub normal_array: Handle<Image>,

    /// ORM array (`2d_array`): R = occlusion, G = roughness, B = metallic.
    pub orm_array: Handle<Image>,

    /// Material layers, placed procedurally by slope/height (up to
    /// [`MAX_TERRAIN_LAYERS`]) — see [`TerrainLayer`].
    pub layers: Vec<TerrainLayer>,

    /// Near-range detail overlay (arrays + tiling/strength/fade).
    pub detail: DetailConfig,

    /// Placement masks and the tints they drive (`None` = mask rules read 0).
    pub masks: Option<TerrainMasks>,

    /// Height bounds.
    pub min: f32,
    pub max: f32,

    /// Enable wireframe.
    pub wireframe: bool,

    /// Tile the heightmap toroidally so the terrain repeats
    pub looping: bool,

    /// Coarser ground past the heightmap's edge, out to the horizon. Read at
    /// spawn. Without one, a finite terrain ends at its heightmap.
    pub surround: Option<TerrainSurround>,

    /// Holes cut out of the terrain (world XZ), at most
    /// [`MAX_HOLES`](crate::MAX_HOLES). Visual only — a host cuts the same
    /// shapes from its collider. Mutate any time; the materials follow.
    pub holes: Vec<HoleShape>,

    /// Editor visualization overlay (`editing` feature): a single-channel 0..1
    /// texture covering the terrain like the heightmap does, tinted into the
    /// surface color — the terrain editor writes its paint mask here. `None`
    /// renders nothing. Assign (or swap) it any time; the materials follow.
    #[cfg(feature = "editing")]
    pub edit_overlay: Option<Handle<Image>>,

    /// Clay display mode (`editing` feature): render neutral grey with
    /// screen-derivative normals instead of the baked RVT — the "shading is
    /// stale" look for modeling sessions. An editor sets this while unbaked
    /// edits exist; independent of it, terrain renders clay until its *first*
    /// bake ever completes, so a fresh spawn is grey clay rather than a
    /// chrome mirror (re-bakes don't clay — the previous bake stays on
    /// screen).
    #[cfg(feature = "editing")]
    pub clay: bool,

    /// Stamp floating preview (`editing` feature): while `Some`, the
    /// vertex shader composites this stamp heightfield into the terrain —
    /// live, GPU-side, at any stamp size — without touching the heightmap.
    /// An editor updates it as the cursor moves and sets it back to `None`
    /// when the preview ends; committing the stamp is the editor's job
    /// (write the same math into the heightmap).
    #[cfg(feature = "editing")]
    pub stamp: Option<ClipmapStamp>,
}

/// One floating stamp preview (see [`Clipmap::stamp`]).
#[cfg(feature = "editing")]
#[derive(Clone, Debug, PartialEq)]
pub struct ClipmapStamp {
    /// Grayscale heightfield texture; its red channel (0..1) scales
    /// [`strength`](Self::strength).
    pub image: Handle<Image>,
    /// Stamp center, world XZ meters.
    pub center: Vec2,
    /// Half extents of the stamp footprint, world meters.
    pub half_size: Vec2,
    /// Rotation about +Y, radians.
    pub rotation: f32,
    /// Height added where the stamp is full white, meters (negative carves).
    pub strength: f32,
    /// Weight the preview by the mask overlay (set when a mask is painted,
    /// matching the commit's mask confinement).
    pub masked: bool,
}

#[derive(Component)]
pub(crate) struct ClipmapGrid {
    level: u32,
    trim: Entity,
}

impl ClipmapGrid {
    fn scale(&self, base_scale: f32) -> f32 {
        base_scale * 2u32.pow(self.level) as f32
    }
}

impl Clipmap {
    /// Metres from the target to where the outermost ring ends.
    pub fn reach(&self) -> f32 {
        self.half_width as f32 * self.base_scale * 2f32.powi(self.levels.saturating_sub(1) as i32)
    }
}

/// Most layers a [`TerrainSurround`] can have.
pub const MAX_SURROUND_LAYERS: usize = 4;

/// Ground past a [`Clipmap`]'s heightmap, out to the horizon: layers of
/// coarser heightmap, each covering a wider area than the one inside it. The
/// far rings and the texture clipmap's coarse levels read them where the
/// heightmap stops. The terrain must not be [`looping`](Clipmap::looping).
///
/// The heightmap and the surround meet at the heightmap's edge: beside it the
/// surround is shifted to the heightmap's heights, easing back to its own over
/// [`blend`](Self::blend).
///
/// The surround's images are read once, when they have all loaded, into
/// arrays; the images themselves are then dropped from `Assets<Image>`. Load
/// them with CPU data only (`RenderAssetUsages::MAIN_WORLD`), so they never
/// reach the GPU twice, and grey ones unexpanded
/// (`ImageLoaderSettings::expand_grayscale` off), so they stay one channel.
#[derive(Clone, Debug)]
pub struct TerrainSurround {
    /// Finest first, at most [`MAX_SURROUND_LAYERS`], every image the same
    /// size, and each layer inside the next.
    pub layers: Vec<SurroundLayer>,
    /// The heights the layers' black and white stand for, metres: one range
    /// for all of them, apart from the clipmap's.
    pub min: f32,
    pub max: f32,
    /// Width of the band at the heightmap's edge that eases to the surround,
    /// metres: outside the edge for heights, shifted there to meet the
    /// heightmap's, and inside it for masks and the sun.
    pub blend: f32,
}

/// One layer of a [`TerrainSurround`].
#[derive(Clone, Debug)]
pub struct SurroundLayer {
    /// 16-bit heights, read like the clipmap's heightmap: texel `i` sits `i`
    /// texels from the image's corner.
    pub heightmap: Handle<Image>,
    /// Metres per texel.
    pub texel_size: f32,
    /// World XZ of its middle. The clipmap's heightmap stays centred on the
    /// origin.
    pub center: Vec2,
    /// The sun reaching its ground, 0 to 1 in an 8-bit image the size of
    /// `heightmap` and laid out like it. The crate doesn't bake it: the host
    /// does, for its sun. Used only if every layer has one; otherwise the
    /// surround is in full sun.
    pub sun: Option<Handle<Image>>,
    /// Its landform masks, as [`TerrainMasks::image`], covering the layer at
    /// any size. Used only if every layer has them.
    pub masks: Option<Handle<Image>>,
}

/// A fine layer fades to the next across this many of its own texels.
const SURROUND_LAYER_BAND_TEXELS: f32 = 16.0;

/// A clipmap's surround as its shaders bind it: one array per kind of image,
/// a slice per layer. Stand-ins until [`assemble_surround`] builds them, and
/// for good on a clipmap with no surround.
#[derive(Component)]
pub(crate) struct ClipmapSurround {
    pub(crate) heights: Handle<Image>,
    pub(crate) sun: Handle<Image>,
    pub(crate) masks: Handle<Image>,
    pub(crate) has_sun: bool,
    pub(crate) has_masks: bool,
    /// `count` is 0 until the arrays are built.
    pub(crate) params: crate::material::SurroundParams,
    /// Side of the origin-centred square that holds every layer, metres.
    pub(crate) world_size: f32,
    /// Its ground on the CPU, coarsely, for the mist to settle on.
    pub(crate) country: Option<std::sync::Arc<crate::mist_pool::Country>>,
    /// The layers' images can't make arrays; the terrain stays finite.
    failed: bool,
}

impl ClipmapSurround {
    /// Whether the clipmap is still waiting on its surround's images.
    pub(crate) fn pending(&self, clipmap: &Clipmap) -> bool {
        clipmap.surround.is_some() && !clipmap.looping && self.params.count == 0 && !self.failed
    }

    pub(crate) fn active(&self) -> bool {
        self.params.count > 0
    }
}

/// `layers` slices of `width`×`height`, bound as an array even when there is
/// one.
fn array_image(width: u32, height: u32, layers: u32, format: TextureFormat, data: Vec<u8>) -> Image {
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureViewDescriptor, TextureViewDimension};
    let mut image = Image::new(
        Extent3d { width, height, depth_or_array_layers: layers },
        TextureDimension::D2,
        data,
        format,
        bevy::asset::RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    image
}

/// The layers' images of one kind as an array, if they have all loaded and
/// agree in size. `texel_bytes` is what `format` takes per texel, which the
/// images must hold whatever format they were tagged with on load.
fn surround_array(
    images: &Assets<Image>,
    handles: &[&Handle<Image>],
    format: TextureFormat,
    texel_bytes: usize,
) -> Option<Result<Image, String>> {
    let mut size = None;
    let mut data = Vec::new();
    for handle in handles {
        let image = images.get(*handle)?;
        let this = image.size();
        if *size.get_or_insert(this) != this {
            return Some(Err(format!("layers differ in size: {:?} and {this:?}", size.unwrap())));
        }
        let Some(texels) = image.data.as_deref() else {
            return Some(Err("a layer's image has no CPU data".into()));
        };
        if texels.len() != (this.x * this.y) as usize * texel_bytes {
            return Some(Err(format!(
                "a layer's image is {:?}, not {texel_bytes} bytes a texel",
                image.texture_descriptor.format
            )));
        }
        data.extend_from_slice(texels);
    }
    let size = size?;
    Some(Ok(array_image(size.x, size.y, handles.len() as u32, format, data)))
}

/// A clipmap's own heightmap, for joining a surround to it: R16 texels centred
/// on the origin.
pub struct TileHeights<'a> {
    pub texels: &'a [u8],
    pub size: UVec2,
    /// Metres per texel.
    pub texel: f32,
    /// The heights black and white stand for, metres.
    pub min: f32,
    pub max: f32,
}

impl TileHeights<'_> {
    fn at(&self, xz: Vec2) -> f32 {
        let encoded = bilinear_r16(
            self.texels,
            self.size,
            xz / self.texel + 0.5 * self.size.as_vec2(),
        );
        self.min + encoded * (self.max - self.min)
    }
}

/// How far a surround layer lies from the heightmap's heights at its edge, and
/// so how far to shift the layer beside it. Held straight out from the edge,
/// every bump on it would run on as a ridge; averaged along the edge over as far
/// as a point is from it, only the broad difference carries.
struct EdgeOffset {
    low: Vec2,
    high: Vec2,
    step: f32,
    /// The difference summed along the edge, metres², from its low corner
    /// round through +X, +Z and back.
    sums: Vec<f32>,
}

impl EdgeOffset {
    fn new(low: Vec2, high: Vec2, spacing: f32, difference: impl Fn(Vec2) -> f32) -> Self {
        let round = 2.0 * (high - low).element_sum();
        let count = (round / spacing).ceil().max(4.0) as usize;
        let step = round / count as f32;
        let mut sums = vec![0.0; count + 1];
        for i in 0..count {
            sums[i + 1] =
                sums[i] + difference(Self::point(low, high, (i as f32 + 0.5) * step)) * step;
        }
        Self {
            low,
            high,
            step,
            sums,
        }
    }

    /// The point `along` metres round the edge.
    fn point(low: Vec2, high: Vec2, along: f32) -> Vec2 {
        let side = high - low;
        if along < side.x {
            Vec2::new(low.x + along, low.y)
        } else if along < side.x + side.y {
            Vec2::new(high.x, low.y + along - side.x)
        } else if along < 2.0 * side.x + side.y {
            Vec2::new(high.x - (along - side.x - side.y), high.y)
        } else {
            Vec2::new(low.x, high.y - (along - 2.0 * side.x - side.y))
        }
    }

    /// How far round the edge its nearest point to `xz`, outside it, lies.
    fn along(&self, xz: Vec2) -> f32 {
        let side = self.high - self.low;
        let on = xz.clamp(self.low, self.high) - self.low;
        if xz.y < self.low.y {
            on.x
        } else if xz.x > self.high.x {
            side.x + on.y
        } else if xz.y > self.high.y {
            2.0 * side.x + side.y - on.x
        } else {
            2.0 * (side.x + side.y) - on.y
        }
    }

    fn sum_to(&self, along: f32) -> f32 {
        let count = self.sums.len() - 1;
        let at = along / self.step;
        let whole = at.floor();
        let (rounds, i) = (
            (whole as i64).div_euclid(count as i64),
            (whole as i64).rem_euclid(count as i64) as usize,
        );
        let part = self.sums[i] + (self.sums[i + 1] - self.sums[i]) * (at - whole);
        rounds as f32 * self.sums[count] + part
    }

    /// The offset beside the edge at `xz`, `distance` metres outside it.
    fn at(&self, xz: Vec2, distance: f32) -> f32 {
        let along = self.along(xz);
        let reach = distance.max(0.5 * self.step);
        (self.sum_to(along + reach) - self.sum_to(along - reach)) / (2.0 * reach)
    }
}

fn smoothstep01(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// R16 texels of a `size` image at texel position `pos`, bilinear, clamped,
/// as a 0..1 fraction of the encode range.
fn bilinear_r16(texels: &[u8], size: UVec2, pos: Vec2) -> f32 {
    let top = (size - 1).as_vec2();
    let pos = pos.clamp(Vec2::ZERO, top);
    let p0 = pos.floor();
    let f = pos - p0;
    let at = |x: f32, y: f32| {
        let i = (y.min(top.y) as usize * size.x as usize + x.min(top.x) as usize) * 2;
        u16::from_le_bytes([texels[i], texels[i + 1]]) as f32 / 65535.0
    };
    let near = at(p0.x, p0.y) * (1.0 - f.x) + at(p0.x + 1.0, p0.y) * f.x;
    let far = at(p0.x, p0.y + 1.0) * (1.0 - f.x) + at(p0.x + 1.0, p0.y + 1.0) * f.x;
    near * (1.0 - f.y) + far * f.y
}

/// Joins a surround's heights (`data`, a slice per layer of `size` R16 texels)
/// so its readers can switch between sources without blending them: each layer
/// eases to the next across the band inside its edge, and every layer takes the
/// heightmap's heights where it lies, and beside it is shifted to meet them,
/// easing back to its own across `surround.blend`. Doing this per vertex instead
/// cost the Quest about 2.5 ms a frame near the edge.
///
/// Public for a host that needs the same ground on the CPU, as a light baker
/// does.
pub fn join_surround_heights(
    data: &mut [u8],
    size: UVec2,
    surround: &TerrainSurround,
    tile: Option<TileHeights>,
) {
    let layers = &surround.layers[..surround.layers.len().min(MAX_SURROUND_LAYERS)];
    let (width, height) = (size.x as usize, size.y as usize);
    let slice = width * height * 2;
    let range = (surround.max - surround.min).max(1e-6);
    let blend = surround.blend.max(1e-3);
    let world = |layer: &SurroundLayer, x: usize, y: usize| {
        layer.center + (Vec2::new(x as f32, y as f32) - 0.5 * size.as_vec2()) * layer.texel_size
    };
    // Coarsest first: a layer fades to the finished one outside it.
    for k in (0..layers.len()).rev() {
        let (before, rest) = data.split_at_mut((k + 1) * slice);
        let own = &mut before[k * slice..];
        let layer = &layers[k];
        if let Some(next) = layers.get(k + 1) {
            let next_texels = &rest[..slice];
            for y in 0..height {
                for x in 0..width {
                    let inside = x.min(width - 1 - x).min(y).min(height - 1 - y) as f32;
                    if inside >= SURROUND_LAYER_BAND_TEXELS {
                        continue;
                    }
                    let weight = smoothstep01(inside / SURROUND_LAYER_BAND_TEXELS);
                    let pos = (world(layer, x, y) - next.center) / next.texel_size + 0.5 * size.as_vec2();
                    let beyond = bilinear_r16(next_texels, size, pos);
                    let i = (y * width + x) * 2;
                    let here = u16::from_le_bytes([own[i], own[i + 1]]) as f32 / 65535.0;
                    let faded = beyond + (here - beyond) * weight;
                    own[i..i + 2].copy_from_slice(&((faded * 65535.0).round() as u16).to_le_bytes());
                }
            }
        }
        let Some(tile) = &tile else { continue };
        // The heightmap's texels span one texel short of its far edge
        // (`heightmap_holds` in surround.wesl).
        let half = 0.5 * tile.texel * tile.size.as_vec2();
        let (low, high) = (-half, half - tile.texel);
        let offset = EdgeOffset::new(low, high, layer.texel_size, |edge| {
            let pos = (edge - layer.center) / layer.texel_size + 0.5 * size.as_vec2();
            tile.at(edge) - (surround.min + bilinear_r16(own, size, pos) * range)
        });
        for y in 0..height {
            for x in 0..width {
                let at = world(layer, x, y);
                let outside = at.distance(at.clamp(low, high));
                if outside >= blend {
                    continue;
                }
                let i = (y * width + x) * 2;
                let joined = if outside > 0.0 {
                    let here = u16::from_le_bytes([own[i], own[i + 1]]) as f32 / 65535.0;
                    let weight = 1.0 - smoothstep01(outside / blend);
                    here + offset.at(at, outside) * weight / range
                } else {
                    (tile.at(at) - surround.min) / range
                };
                own[i..i + 2].copy_from_slice(
                    &((joined.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes(),
                );
            }
        }
    }
}

/// The ground of a surround whose heights have been through `join_surround_heights`.
fn country(
    data: &[u8],
    size: UVec2,
    surround: &TerrainSurround,
    clipmap: &Clipmap,
    images: &Assets<Image>,
) -> Option<crate::mist_pool::Country> {
    let layers = &surround.layers[..surround.layers.len().min(MAX_SURROUND_LAYERS)];
    let slice = (size.x * size.y * 2) as usize;
    let half = |layer: &SurroundLayer| 0.5 * layer.texel_size * size.min_element() as f32;
    let height = |at: Vec2| {
        let k = layers
            .iter()
            .position(|layer| (at - layer.center).abs().max_element() < half(layer))
            .unwrap_or(layers.len() - 1);
        let pos = (at - layers[k].center) / layers[k].texel_size + 0.5 * size.as_vec2();
        surround.min + bilinear_r16(&data[k * slice..][..slice], size, pos) * (surround.max - surround.min)
    };
    let tile = images.get(&clipmap.heightmap)?.size().as_vec2() * clipmap.texel_size * 0.5;
    let edge = layers
        .iter()
        .map(|layer| half(layer) - layer.center.abs().max_element())
        .fold(0.0, f32::max);
    crate::mist_pool::Country::new(tile, edge, height)
}

/// Builds each clipmap's surround arrays once its layers' images have loaded,
/// and points the materials at them.
pub(crate) fn assemble_surround(
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
    mut clipmaps: Query<(Entity, &Clipmap, &ClipmapMaterials, &mut ClipmapSurround)>,
) {
    for (entity, clipmap, mats, mut bound) in &mut clipmaps {
        if !bound.pending(clipmap) {
            continue;
        }
        let surround = clipmap.surround.as_ref().expect("pending");
        let layers = &surround.layers[..surround.layers.len().min(MAX_SURROUND_LAYERS)];
        if layers.is_empty() {
            continue;
        }
        let all = |pick: fn(&SurroundLayer) -> Option<&Handle<Image>>| {
            layers.iter().map(pick).collect::<Option<Vec<_>>>()
        };
        let heights: Vec<_> = layers.iter().map(|layer| &layer.heightmap).collect();
        let sun = all(|layer| layer.sun.as_ref());
        let masks = all(|layer| layer.masks.as_ref());
        // Wait for every image before building any, so the surround appears whole.
        let wanted = heights.iter().chain(sun.iter().flatten()).chain(masks.iter().flatten());
        if !wanted.clone().all(|handle| images.contains(*handle)) || !images.contains(&clipmap.heightmap) {
            continue;
        }
        let build = |handles: &[&Handle<Image>], format, bytes| {
            surround_array(&images, handles, format, bytes).expect("every image is loaded")
        };
        let built = (|| {
            Ok::<_, String>((
                build(&heights, TextureFormat::R16Unorm, 2)?,
                sun.as_deref().map(|sun| build(sun, TextureFormat::R8Unorm, 1)).transpose()?,
                masks.as_deref().map(|masks| build(masks, TextureFormat::Rgba8Unorm, 4)).transpose()?,
            ))
        })();
        let (height_array, sun_array, mask_array) = match built {
            Ok(built) => built,
            Err(error) => {
                warn!("terrain surround of {entity} dropped: {error}");
                bound.failed = true;
                continue;
            }
        };
        let size = height_array.size();
        let mut height_array = height_array;
        let tile = images.get(&clipmap.heightmap).and_then(|image| {
            let texels = image.data.as_deref()?;
            // A PNG heightmap is R16Uint until `retag_png_heightmaps` has run.
            matches!(image.texture_descriptor.format, TextureFormat::R16Unorm | TextureFormat::R16Uint).then_some(TileHeights {
                texels,
                size: image.size(),
                texel: clipmap.texel_size,
                min: clipmap.min,
                max: clipmap.max,
            })
        });
        if tile.is_none() {
            warn!("terrain surround of {entity}: the heightmap has no R16 data to fade to, so its edge will step");
        }
        if let Some(data) = height_array.data.as_mut() {
            join_surround_heights(data, size, surround, tile);
            bound.country = country(data, size, surround, clipmap, &images).map(std::sync::Arc::new);
        }
        let handles: Vec<Handle<Image>> = wanted.map(|handle| (*handle).clone()).collect();
        bound.heights = images.add(height_array);
        if let Some(array) = sun_array {
            bound.sun = images.add(array);
            bound.has_sun = true;
        }
        if let Some(array) = mask_array {
            bound.masks = images.add(array);
            bound.has_masks = true;
        }
        // The arrays hold everything now.
        for handle in handles {
            images.remove(&handle);
        }

        let mut params = crate::material::SurroundParams {
            minmax: Vec2::new(surround.min, surround.max),
            blend: surround.blend.max(1e-3),
            count: layers.len() as u32,
            ..default()
        };
        let mut world_size = 0.0f32;
        for (slot, layer) in params.layers.iter_mut().zip(layers) {
            *slot = layer.center.extend(layer.texel_size).extend(SURROUND_LAYER_BAND_TEXELS * layer.texel_size);
            let half = 0.5 * layer.texel_size * size.max_element() as f32;
            world_size = world_size.max(2.0 * (layer.center.abs().max_element() + half));
        }
        bound.params = params;
        bound.world_size = world_size;
        for handle in [&mats.solid, &mats.wireframe] {
            if let Some(mut material) = materials.get_mut(handle) {
                material.extension.surround = bound.heights.clone();
                material.extension.dev.surround = params;
                material.extension.flags |= GridMaterial::FLAG_SURROUND;
            }
        }
    }
}

/// The clipmap's terrain material, solid + wireframe. Identical across all LOD
/// levels (nothing per-level survives in `GridMaterial`), so it's built once per
/// clipmap and shared by every grid, not rebuilt per level.
#[derive(Component)]
pub(crate) struct ClipmapMaterials {
    pub(crate) solid: Handle<ExtendedMaterial<StandardMaterial, GridMaterial>>,
    pub(crate) wireframe: Handle<ExtendedMaterial<StandardMaterial, GridMaterial>>,
}

/// Marker inserted on a [`Clipmap`] entity once its RVT bake has finished — the
/// terrain's material + self-shadowing are baked and the main pass will render
/// it fully. Callers can gate a loading screen on this so the (one-time) bake
/// pipeline compilation + bake render land before gameplay starts rather than
/// stalling the first live frame.
#[derive(Component)]
pub struct ClipmapReady;

/// Request a re-run of a [`Clipmap`]'s RVT bake (`editing` feature): insert this
/// on the clipmap entity after mutating its heightmap (or moving the sun) and the
/// baked material splat / self-shadow / AO re-bake to match. The bake re-runs the
/// same sentinel-gated pipeline as the initial one; [`ClipmapReady`] is removed
/// while it's in flight and re-inserted when it completes (observe
/// `Added<ClipmapReady>` for the finish signal). The previous bake stays on
/// screen until the new one lands — no unbaked flash.
///
/// A request made while a bake is already in flight is deferred, not dropped: it
/// processes when the in-flight bake finishes.
#[cfg(feature = "editing")]
#[derive(Component)]
pub struct RebakeRequested;

/// Replace a [`Clipmap`]'s surround sun (`editing` feature), as after moving the
/// sun: insert on the clipmap entity with one image per surround layer, as
/// [`SurroundLayer::sun`] takes them. Once they have loaded, the surround's sun
/// is built from them, the terrain's surface composited again, and this
/// removed. Waits for the surround itself to be built first.
#[cfg(feature = "editing")]
#[derive(Component)]
pub struct ReplaceSurroundSun(pub Vec<Handle<Image>>);

#[cfg(feature = "editing")]
pub(crate) fn replace_surround_sun(
    mut images: ResMut<Assets<Image>>,
    mut clipmaps: Query<(Entity, &Clipmap, &mut ClipmapSurround, &ReplaceSurroundSun)>,
    mut commands: Commands,
) {
    for (entity, clipmap, mut bound, replace) in &mut clipmaps {
        if bound.pending(clipmap) {
            continue;
        }
        if !replace.0.iter().all(|handle| images.contains(handle)) {
            continue;
        }
        commands.entity(entity).remove::<ReplaceSurroundSun>();
        if !bound.active() {
            continue;
        }
        if replace.0.len() != bound.params.count as usize {
            warn!(
                "terrain surround of {entity}: {} sun images for {} layers; the sun is unchanged",
                replace.0.len(),
                bound.params.count
            );
            continue;
        }
        let handles: Vec<&Handle<Image>> = replace.0.iter().collect();
        match surround_array(&images, &handles, TextureFormat::R8Unorm, 1) {
            Some(Ok(array)) => {
                bound.sun = images.add(array);
                bound.has_sun = true;
                for handle in &replace.0 {
                    images.remove(handle);
                }
            }
            Some(Err(error)) => warn!("terrain surround of {entity}: the new sun is unusable: {error}"),
            None => {}
        }
    }
}

/// Flip an `R16Uint` tag to `R16Unorm` in place. The two formats share a
/// byte-identical texel layout — one 16-bit value per texel — differing only
/// in how samplers interpret it, so this is a relabel, not a transcode.
/// Returns whether the image was retagged.
fn retag_r16uint(image: &mut Image) -> bool {
    if image.texture_descriptor.format == TextureFormat::R16Uint {
        image.texture_descriptor.format = TextureFormat::R16Unorm;
        true
    } else {
        false
    }
}

/// bevy decodes a 16-bit grayscale PNG heightmap as `R16Uint`, which would
/// break every terrain binding (they want Float-filterable samplers) and the
/// CPU readers (`Heightfield` requires `R16Unorm`). Retag it in `PreUpdate`,
/// before `init_clipmaps` or the render world's extraction consume the image
/// — so a PNG heightmap is a first-class asset and a host can ship one file
/// for both terrain and physics (e.g. an Avian collision heightfield reads
/// the same PNG through a standard image decoder).
pub(crate) fn retag_png_heightmaps(mut images: ResMut<Assets<Image>>, clipmaps: Query<&Clipmap>) {
    for clipmap in &clipmaps {
        // `get_mut` only on a mismatch — it marks the asset modified, which
        // would re-upload every heightmap every frame otherwise.
        let needs_retag = images
            .get(&clipmap.heightmap)
            .is_some_and(|image| image.texture_descriptor.format == TextureFormat::R16Uint);
        if needs_retag && let Some(mut image) = images.get_mut(&clipmap.heightmap) {
            retag_r16uint(&mut image);
        }
    }
}

pub(crate) fn init_clipmaps(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
    fog: Res<TerrainFog>,
    fog_shadow: Res<crate::FogShadowVolume>,
    mist_pool: Res<crate::MistPoolMap>,
    quality: Res<TerrainQuality>,
    clipmaps: Query<(Entity, &Clipmap), Added<Clipmap>>,
) {
    // Born with the current inline fog so terrain spawned after startup (when
    // `apply_terrain_quality` won't re-fire) still matches the active tier.
    let initial_fog = HeightFogParams::pooled(&fog.0, mist_pool.surface());
    for (entity, clipmap) in clipmaps {
        let parts = build_clipmap_parts(&mut meshes, clipmap.half_width);

        let vt = crate::vt::ClipmapVt::new(&mut images);
        // A looping clipmap tiles the shadow field toroidally, so it samples with
        // a Repeat address mode; finite terrain keeps the default clamp.
        let mut make_rvt_target = |w: u32, h: u32, format: TextureFormat| {
            let mut image = Image::new_target_texture(w, h, format, None);
            if clipmap.looping {
                image.sampler = looping_rvt_sampler();
            }
            images.add(image)
        };

        // Sun shadow ceiling (R, biased) + occluder distance (G). `Rgba16Float`
        // rather than the `Rg16Float` the data wants: it is bevy's own HDR
        // target format, so the 3d pipeline renders to it without any
        // format-specialization surprises, and this field is a fraction of the
        // RVT's size either way.
        let sun_shadow_size = quality.sun_shadow_size.max(1);
        let rvt_sun_shadow =
            make_rvt_target(sun_shadow_size, sun_shadow_size, TextureFormat::Rgba16Float);

        // Editor overlay: the clipmap's texture, or a 1×1 zero stub so the
        // binding is always valid (an editor typically assigns the real one
        // after the heightmap loads; `sync_edit_overlay` picks that up).
        #[cfg(feature = "editing")]
        let edit_overlay = clipmap.edit_overlay.clone().unwrap_or_else(|| {
            images.add(Image::new(
                bevy::render::render_resource::Extent3d::default(),
                bevy::render::render_resource::TextureDimension::D2,
                vec![0],
                TextureFormat::R8Unorm,
                bevy::asset::RenderAssetUsages::RENDER_WORLD,
            ))
        });

        if clipmap.looping && clipmap.surround.is_some() {
            warn!("a looping clipmap has no edge for a surround to carry on from; ignoring the surround");
        }
        // Stand-ins until `assemble_surround` has the real arrays, which sets
        // `FLAG_SURROUND` with them.
        let surround = ClipmapSurround {
            heights: images.add(array_image(1, 1, 1, TextureFormat::R16Unorm, vec![0; 2])),
            sun: images.add(array_image(1, 1, 1, TextureFormat::R8Unorm, vec![255])),
            masks: images.add(array_image(1, 1, 1, TextureFormat::Rgba8Unorm, vec![0; 4])),
            has_sun: false,
            has_masks: false,
            params: default(),
            world_size: 0.0,
            country: None,
            failed: false,
        };
        // Quality bits packed into `flags` alongside the per-material wireframe bit
        // (bit2 = single-layer detail, bit3 = looping).
        let quality_bits =
            ((quality.detail_layers <= 1) as u32) << 2 | (clipmap.looping as u32) << 3;
        // One material per clipmap, shared by every LOD grid (identical across
        // levels). `wireframe` is the only per-material variant.
        let mut make_material = |wireframe: u32| {
            materials.add(ExtendedMaterial {
                base: StandardMaterial::default(),
                extension: GridMaterial {
                    heightmap: clipmap.heightmap.clone(),
                    surround: surround.heights.clone(),
                    vt_albedo: vt.albedo.clone(),
                    vt_normal: vt.normal.clone(),
                    sun_shadow_field: rvt_sun_shadow.clone(),
                    baked_light: Handle::default(),
                    fog_shadow_volume: fog_shadow.image.clone(),
                    mist_pool: mist_pool.image.clone(),
                    dev: {
                        let (holes, hole_count) = HoleBuffer::pack(&clipmap.holes);
                        DevParams {
                            holes,
                            hole_count,
                            ring_half_cells: clipmap.half_width as f32,
                            reach: clipmap.reach(),
                            edge: fog.0.edge_light(),
                            ..DevParams::default()
                        }
                    },
                    fog: initial_fog.clone(),
                    detail_albedo_array: clipmap.detail.albedo_array.clone(),
                    detail_normal_array: clipmap.detail.normal_array.clone(),
                    detail: DetailParams::from_clipmap(clipmap),
                    detail_orm_array: clipmap.detail.orm_array.clone(),
                    #[cfg(feature = "editing")]
                    edit_overlay: edit_overlay.clone(),
                    // Any valid texture works while the stamp flag is off;
                    // `sync_stamp_preview` swaps in the real stamp.
                    #[cfg(feature = "editing")]
                    stamp: edit_overlay.clone(),
                    texel_size: clipmap.texel_size,
                    minmax: Vec2::new(clipmap.min, clipmap.max),
                    flags: wireframe | quality_bits,
                    simple_shading: false,
                    #[cfg(feature = "editing")]
                    editor: clipmap.edit_overlay.is_some(),
                },
            })
        };
        let clipmap_materials = ClipmapMaterials {
            solid: make_material(0),
            wireframe: make_material(1),
        };

        commands.entity(entity).insert((
            Transform::default(),
            Visibility::default(),
            clipmap_materials,
            surround,
            crate::TerrainSunShadow {
                field: rvt_sun_shadow.clone(),
                params: crate::SunShadowParams::unbaked(),
            },
            vt,
            ClipmapRvt {
                sun_shadow: rvt_sun_shadow,
                initialized: false,
                shadow_done: false,
                ever_baked: false,
                pending_bakes: 0,
                bake_stamp: 0,
                quality: *quality,
                stall_secs: 0.0,
                stall_warned: false,
            },
            parts,
        ));

        for level in 0..clipmap.levels {
            commands.entity(entity).with_child(ClipmapGrid {
                level,
                trim: Entity::PLACEHOLDER,
            });
        }
    }
}

pub(crate) fn init_grids(
    mut commands: Commands,
    clipmaps: Query<(&Clipmap, &ClipmapParts, &ClipmapMaterials)>,
    mut grids: Query<(Entity, &mut ClipmapGrid, &ChildOf), Added<ClipmapGrid>>,
) {
    for (entity, mut grid, child_of) in &mut grids {
        let (clipmap, parts, mats) = clipmaps.get(child_of.parent()).unwrap();

        let filler_width = 2 - clipmap.half_width as i32 % 2;
        let square_width = (clipmap.half_width as i32 - filler_width) / 2;

        commands.entity(entity).insert((
            Transform::from_scale(Vec3::splat(grid.scale(clipmap.base_scale))),
            Visibility::default(),
        ));

        // Height-corrected AABB for frustum culling (the mesh is flat; the vertex
        // shader displaces it). Constant per level, so set once — not per frame.
        let aabb_scale = 2u32.pow(1 + grid.level) as f32;
        let cy = (clipmap.max + clipmap.min) / aabb_scale;
        let hy = (clipmap.max - clipmap.min) / aabb_scale;
        let fix_aabb = |base: &Aabb| {
            let mut a = *base;
            a.center.y = cy;
            a.half_extents.y = hy;
            a
        };

        // Spawn one clipmap part as a child grid mesh (+ a wireframe overlay when
        // enabled), returning its entity. Shares the clipmap's materials.
        let spawn_part = |commands: &mut Commands, part: &ClipmapPart, transform: Transform| {
            let aabb = fix_aabb(&part.aabb);
            let mut e = commands.spawn((
                Mesh3d(part.handle.clone()),
                MeshMaterial3d(mats.solid.clone()),
                NotShadowCaster,
                transform,
                NoAutoAabb,
                aabb,
                ChildOf(entity),
            ));
            if clipmap.wireframe {
                e.with_child((
                    Mesh3d(part.handle.clone()),
                    MeshMaterial3d(mats.wireframe.clone()),
                    NoAutoAabb,
                    aabb,
                ));
            }
            e.id()
        };

        for xy in 0..4 * 4 {
            let x = xy % 4;
            let y = xy / 4;
            if grid.level != 0 && (x == 1 || x == 2) && (y == 1 || y == 2) {
                continue;
            }
            let offset_x = if x >= 2 { filler_width as f32 } else { 0.0 };
            let offset_y = if y >= 2 { filler_width as f32 } else { 0.0 };
            spawn_part(
                &mut commands,
                &parts.square,
                Transform::from_xyz(
                    (x - 2) as f32 * square_width as f32 + offset_x,
                    0.0,
                    (y - 2) as f32 * square_width as f32 + offset_y,
                ),
            );
        }

        let corner =
            Transform::from_xyz(-2.0 * square_width as f32, 0.0, -2.0 * square_width as f32);
        if grid.level == 0 {
            spawn_part(&mut commands, &parts.center, corner);
        } else {
            spawn_part(&mut commands, &parts.filler, corner);
            spawn_part(
                &mut commands,
                &parts.stitch,
                Transform::from_xyz(-square_width as f32, 0.0, -square_width as f32)
                    .with_scale(Vec3::splat(0.5)),
            );
        }

        grid.trim = spawn_part(&mut commands, &parts.trim, corner);
    }
}

/// On a [`Clipmap::target`] that isn't where the camera is: who a long lens
/// films, say. The rings then blend into each other by how far they are from it;
/// without this it's by how far they are from the camera, and they'd tear apart.
/// It costs an update of the terrain's material whenever the target moves.
#[derive(Component, Clone, Copy, Debug, Default, Reflect)]
#[reflect(Component)]
pub struct AwayFromCamera;

/// Tells the vertex shader where the rings are, when the camera isn't there.
pub(crate) fn sync_rings_at(
    away: Query<&Transform, With<AwayFromCamera>>,
    clipmaps: Query<(&Clipmap, &ClipmapMaterials)>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
) {
    for (clipmap, mats) in &clipmaps {
        let target = away.get(clipmap.target).ok();
        let rings_at = target.map_or(Vec3::ZERO, |target| target.translation.xz().extend(1.0));
        for handle in [&mats.solid, &mats.wireframe] {
            // Check before `get_mut`, which alone marks the material modified.
            if materials
                .get(handle)
                .is_some_and(|m| m.extension.dev.rings_at != rings_at)
                && let Some(mut material) = materials.get_mut(handle)
            {
                material.extension.dev.rings_at = rings_at;
            }
        }
    }
}

/// Per-frame: snap each LOD grid (and its trim) to the target's toroidal grid.
/// The RVT samples by world position, so nothing per-material updates here.
pub(crate) fn update_grids(
    mut transforms: Query<&mut Transform>,
    clipmaps: Query<&Clipmap>,
    grids: Query<(Entity, &ClipmapGrid, &ChildOf), With<Transform>>,
) {
    for (entity, grid, child_of) in grids {
        // A grid can outlive the entities it references (parent clipmap, its
        // `target`, or `trim`) for a frame during despawn. Skip it rather than panic.
        let Ok(clipmap) = clipmaps.get(child_of.parent()) else {
            continue;
        };
        let filler_width = 2 - clipmap.half_width as i32 % 2;
        let snap_scale = grid.scale(clipmap.base_scale) * filler_width as f32;
        let Ok(target_pos) = transforms.get(clipmap.target).map(|t| t.translation) else {
            continue;
        };
        let snap_factor = (target_pos / snap_scale).floor().as_ivec3().xz();
        let snap_pos = snap_factor.as_vec2() * snap_scale;
        // Snap positions only change when the camera crosses a `snap_scale`
        // boundary. Writing unconditionally marks every grid + trim `Transform`
        // changed each frame, forcing GlobalTransform propagation and render
        // re-extraction over the whole terrain subtree while the camera is still.
        // Guard each write so an idle frame dirties nothing.
        let grid_pos = snap_pos.extend(0.0).xzy();
        if let Ok(mut grid_transform) = transforms.get_mut(entity)
            && grid_transform.translation != grid_pos
        {
            grid_transform.translation = grid_pos;
        }

        let snap_mod2 = ((snap_factor % 2) + 2) % 2;
        let trim_translation = {
            let offset_0 = filler_width as f32 - clipmap.half_width as f32;
            let offset_1 = clipmap.half_width as f32;
            Vec3 {
                x: if snap_mod2.x == 0 { offset_0 } else { offset_1 },
                y: 0.0,
                z: if snap_mod2.y == 0 { offset_0 } else { offset_1 },
            }
        };
        let trim_rotation = Quat::from_rotation_y(match snap_mod2 {
            IVec2 { x: 0, y: 0 } => 0.0,
            IVec2 { x: 0, y: 1 } => FRAC_PI_2,
            IVec2 { x: 1, y: 0 } => -FRAC_PI_2,
            IVec2 { x: 1, y: 1 } => PI,
            _ => unreachable!(),
        });
        let Ok(mut trim_transform) = transforms.get_mut(grid.trim) else {
            continue;
        };
        if trim_transform.translation != trim_translation {
            trim_transform.translation = trim_translation;
        }
        if trim_transform.rotation != trim_rotation {
            trim_transform.rotation = trim_rotation;
        }
    }
}

/// Applies editor-driven [`Clipmap`] changes to the clipmap's materials
/// (`editing` feature). The materials are built once at spawn, so anything an
/// editor mutates afterward must be re-synced here: the `edit_overlay`
/// assignment (created after the heightmap loads — it needs its dimensions),
/// and the `texel_size` / `min`/`max` swap a runtime new/load performs. The
/// heightmap itself follows in `sync_height_source`.
#[cfg(feature = "editing")]
pub(crate) fn sync_editable_materials(
    clipmaps: Query<(&Clipmap, &ClipmapMaterials), Changed<Clipmap>>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
) {
    for (clipmap, mats) in &clipmaps {
        let minmax = Vec2::new(clipmap.min, clipmap.max);
        for handle in [&mats.solid, &mats.wireframe] {
            // Check before `get_mut`: mutable access alone marks the material
            // modified and rebuilds its bind group.
            let in_sync = materials.get(handle).is_some_and(|m| {
                m.extension.texel_size == clipmap.texel_size
                    && m.extension.minmax == minmax
                    && clipmap
                        .edit_overlay
                        .as_ref()
                        .is_none_or(|overlay| m.extension.edit_overlay == *overlay)
                    && m.extension.editor == clipmap.edit_overlay.is_some()
            });
            if !in_sync && let Some(mut material) = materials.get_mut(handle) {
                material.extension.texel_size = clipmap.texel_size;
                material.extension.minmax = minmax;
                material.extension.editor = clipmap.edit_overlay.is_some();
                // `None` keeps the current binding (spawn's stub or a previous
                // overlay) — an editor resets it right before re-creating.
                if let Some(overlay) = &clipmap.edit_overlay {
                    material.extension.edit_overlay = overlay.clone();
                }
            }
        }
    }
}

/// Keeps the clay-mode flag bit in the materials matching its two
/// sources: `Clipmap::clay` (editor-driven staleness) and a bake never having
/// *completed* (`ClipmapRvt::ever_baked` — replacing the chrome-mirror spawn
/// look). Deliberately not `ClipmapReady`: that's also absent during every
/// auto-mode *re*-bake, which keeps the previous bake on screen — gating clay
/// on it would strobe grey on every stroke. Runs unfiltered — the RVT state
/// changes without touching `Clipmap`, so a `Changed` filter would miss it;
/// the check-before-`get_mut` keeps the steady state free.
#[cfg(feature = "editing")]
pub(crate) fn sync_clay_flag(
    clipmaps: Query<(&Clipmap, &ClipmapMaterials, &ClipmapRvt)>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
) {
    for (clipmap, mats, rvt) in &clipmaps {
        let clay = clipmap.clay || !rvt.ever_baked;
        for handle in [&mats.solid, &mats.wireframe] {
            let in_sync = materials
                .get(handle)
                .is_none_or(|m| (m.extension.flags & GridMaterial::FLAG_CLAY != 0) == clay);
            if !in_sync && let Some(mut material) = materials.get_mut(handle) {
                if clay {
                    material.extension.flags |= GridMaterial::FLAG_CLAY;
                } else {
                    material.extension.flags &= !GridMaterial::FLAG_CLAY;
                }
            }
        }
    }
}

/// Mirrors [`Clipmap::stamp`] into the materials: the stamp texture
/// binding, its transform in the `DevParams` uniform, and flags bit5/bit6.
/// Runs unfiltered — the preview moves every frame while floating — with the
/// check-before-`get_mut` keeping the no-stamp steady state free.
#[cfg(feature = "editing")]
pub(crate) fn sync_stamp_preview(
    clipmaps: Query<(&Clipmap, &ClipmapMaterials)>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
) {
    for (clipmap, mats) in &clipmaps {
        for handle in [&mats.solid, &mats.wireframe] {
            let Some(material) = materials.get(handle) else {
                continue;
            };
            let mut dev = material.extension.dev;
            let mut flags = material.extension.flags
                & !(GridMaterial::FLAG_STAMP | GridMaterial::FLAG_STAMP_MASKED);
            let mut texture = None;
            if let Some(stamp) = &clipmap.stamp {
                dev.stamp_center = stamp.center;
                dev.stamp_half_size = stamp.half_size;
                dev.stamp_rotation = stamp.rotation;
                dev.stamp_strength = stamp.strength;
                flags |= GridMaterial::FLAG_STAMP;
                if stamp.masked {
                    flags |= GridMaterial::FLAG_STAMP_MASKED;
                }
                if material.extension.stamp != stamp.image {
                    texture = Some(stamp.image.clone());
                }
            }
            if (dev != material.extension.dev
                || flags != material.extension.flags
                || texture.is_some())
                && let Some(mut material) = materials.get_mut(handle)
            {
                material.extension.dev = dev;
                material.extension.flags = flags;
                if let Some(texture) = texture {
                    material.extension.stamp = texture;
                }
            }
        }
    }
}

/// Push a changed [`Clipmap::holes`] into both materials. `init_grids` packs the
/// initial list, so this only runs on change; crossing zero re-specializes the
/// pipeline via `GridMaterialKey`.
pub(crate) fn sync_holes(
    clipmaps: Query<(&Clipmap, &ClipmapMaterials), Changed<Clipmap>>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
) {
    for (clipmap, mats) in &clipmaps {
        let (holes, hole_count) = HoleBuffer::pack(&clipmap.holes);
        for handle in [&mats.solid, &mats.wireframe] {
            let Some(material) = materials.get(handle) else {
                continue;
            };
            if material.extension.dev.holes == holes
                && material.extension.dev.hole_count == hole_count
            {
                continue;
            }
            if let Some(mut material) = materials.get_mut(handle) {
                material.extension.dev.holes = holes;
                material.extension.dev.hole_count = hole_count;
            }
        }
    }
}

/// Push a changed [`Clipmap::layers`] or [`Clipmap::detail`] into both
/// materials' near field, so an editor tunes them live.
pub(crate) fn sync_detail(
    clipmaps: Query<(&Clipmap, &ClipmapMaterials), Changed<Clipmap>>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
) {
    for (clipmap, mats) in &clipmaps {
        let detail = DetailParams::from_clipmap(clipmap);
        let d = &clipmap.detail;
        for handle in [&mats.solid, &mats.wireframe] {
            let Some(material) = materials.get(handle) else {
                continue;
            };
            let m = &material.extension;
            if m.detail == detail
                && m.detail_albedo_array == d.albedo_array
                && m.detail_normal_array == d.normal_array
                && m.detail_orm_array == d.orm_array
            {
                continue;
            }
            if let Some(mut material) = materials.get_mut(handle) {
                let m = &mut material.extension;
                m.detail = detail;
                m.detail_albedo_array = d.albedo_array.clone();
                m.detail_normal_array = d.normal_array.clone();
                m.detail_orm_array = d.orm_array.clone();
            }
        }
    }
}

/// Copy the clipmap's [`TerrainSunShadow`](crate::TerrainSunShadow) params into
/// both materials, so the ground reads its own shadow from the field as soon
/// as the bake marks it valid.
pub(crate) fn sync_sun_shadow_params(
    clipmaps: Query<
        (&crate::TerrainSunShadow, &ClipmapMaterials),
        Changed<crate::TerrainSunShadow>,
    >,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
) {
    for (sun_shadow, mats) in &clipmaps {
        for handle in [&mats.solid, &mats.wireframe] {
            if materials
                .get(handle)
                .is_some_and(|m| m.extension.dev.sun_shadow == sun_shadow.params)
            {
                continue;
            }
            if let Some(mut material) = materials.get_mut(handle) {
                material.extension.dev.sun_shadow = sun_shadow.params;
            }
        }
    }
}

/// Keep both materials on the current
/// [`FogShadowVolume`](crate::FogShadowVolume), whose image is replaced when it
/// changes size.
pub(crate) fn sync_fog_shadow_volume(
    volume: Res<crate::FogShadowVolume>,
    clipmaps: Query<&ClipmapMaterials>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
) {
    if !volume.is_changed() {
        return;
    }
    for mats in &clipmaps {
        for handle in [&mats.solid, &mats.wireframe] {
            if let Some(mut material) = materials.get_mut(handle) {
                material.extension.fog_shadow_volume = volume.image.clone();
            }
        }
    }
}

/// Point the terrain's materials at the current
/// [`MistPoolMap`](crate::MistPoolMap), whose image is replaced when the pool
/// changes.
pub(crate) fn sync_mist_pool(
    pool: Res<crate::MistPoolMap>,
    clipmaps: Query<&ClipmapMaterials>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
) {
    if !pool.is_changed() {
        return;
    }
    for mats in &clipmaps {
        for handle in [&mats.solid, &mats.wireframe] {
            if let Some(mut material) = materials.get_mut(handle) {
                material.extension.mist_pool = pool.image.clone();
            }
        }
    }
}

/// Push the clipmap's [`TerrainBakedLight`](crate::TerrainBakedLight) into both
/// materials, or clear it once the host removes it. Every frame, but writes
/// only on a difference.
pub(crate) fn sync_baked_light(
    clipmaps: Query<(&ClipmapMaterials, Option<&crate::TerrainBakedLight>)>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
) {
    for (mats, baked) in &clipmaps {
        let (atlas, params) = baked.map_or_else(
            || {
                (
                    Handle::default(),
                    crate::baked_light::BakedLightParams::default(),
                )
            },
            |baked| {
                (
                    baked.atlas.clone(),
                    crate::baked_light::BakedLightParams::from_baked(baked),
                )
            },
        );
        for handle in [&mats.solid, &mats.wireframe] {
            if materials.get(handle).is_some_and(|m| {
                m.extension.baked_light == atlas && m.extension.dev.baked == params
            }) {
                continue;
            }
            if let Some(mut material) = materials.get_mut(handle) {
                material.extension.baked_light = atlas.clone();
                material.extension.dev.baked = params;
            }
        }
    }
}

/// Remembers what `sync_clay_shadows` changed so leaving clay restores the
/// host's own light configuration instead of stomping it.
#[cfg(feature = "editing")]
#[derive(Resource, Default)]
pub(crate) struct ClayShadowState {
    /// Whether clay-mode dynamic shadows are currently forced on.
    forced: bool,
    /// Each directional light's `shadow_maps_enabled` and cascade config
    /// before we forced them.
    prev: Vec<(Entity, bool, bevy::light::CascadeShadowConfig)>,
}

/// Dynamic shadows while clay, baked shadows otherwise. Clay renders
/// with sun-visibility 1.0 — the baked self-shadow is stale or absent — so
/// while any terrain is clay this enables the directional lights' CSM and
/// lets the *solid* terrain parts cast (their material's prepass vertex
/// shader displaces, so the cast silhouette is the real terrain; wireframe
/// overlays stay non-casters — a line-rasterized shadow is noise). Leaving
/// clay restores each light's previous setting and re-marks the parts
/// `NotShadowCaster` — the baked sun-visibility resumes and the scene pays
/// no shadow-map cost, per the renderer's static-shadows design.
///
/// The caster toggle runs continuously against the current `forced` state
/// (not only on transitions): grid parts spawn over several frames, so a
/// part appearing mid-clay must still be swept in.
///
/// While forced, the solid material's base `alpha_mode` flips to
/// `Mask(0.0)` (nothing discards at cutoff 0 — visually identical). This is
/// what makes the displaced shadow *possible*: bevy renders opaque shadow
/// casters through a depth-only path whose pipeline layout **omits the
/// material bind group entirely**, so the prepass vertex shader couldn't
/// read the heightmap (pipeline validation fails). `MAY_DISCARD` (any
/// alpha-masked material) is what routes a caster through the
/// material-bound shadow path instead — the `PREPASS_READS_MATERIAL` key
/// bit would say exactly what we mean, but bevy 0.19 has no API that sets
/// it. Restored to `Opaque` on exit, so shipped scenes keep the sorted
/// opaque path.
#[cfg(feature = "editing")]
#[allow(clippy::type_complexity)]
pub(crate) fn sync_clay_shadows(
    mut state: ResMut<ClayShadowState>,
    mut commands: Commands,
    images: Res<Assets<Image>>,
    clipmaps: Query<(&Clipmap, &ClipmapRvt, &ClipmapMaterials)>,
    mut suns: Query<(
        Entity,
        &mut DirectionalLight,
        &mut bevy::light::CascadeShadowConfig,
    )>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, GridMaterial>>>,
    parts: Query<(
        Entity,
        &MeshMaterial3d<ExtendedMaterial<StandardMaterial, GridMaterial>>,
        Has<NotShadowCaster>,
    )>,
) {
    let any_clay = clipmaps
        .iter()
        .any(|(clipmap, rvt, _)| clipmap.clay || !rvt.ever_baked);
    if any_clay != state.forced {
        state.forced = any_clay;
        let alpha_mode = if any_clay {
            AlphaMode::Mask(0.0)
        } else {
            AlphaMode::Opaque
        };
        for (_, _, mats) in &clipmaps {
            if let Some(mut material) = materials.get_mut(&mats.solid) {
                material.base.alpha_mode = alpha_mode;
            }
        }
        if any_clay {
            // Terrain-scale cascades: bevy's default config tops out ~1 km —
            // character scale — and editing happens from much further. The
            // same 4 cascade renders stretched over the terrain's footprint
            // costs the same per frame; far shadows just get coarser texels,
            // the right trade for a modeling aid. Sized from the largest
            // terrain's world extent (fallback if its heightmap hasn't
            // decoded on the first forced frame).
            let world = clipmaps
                .iter()
                .filter_map(|(clipmap, _, _)| {
                    let image = images.get(&clipmap.heightmap)?;
                    Some(image.width() as f32 * clipmap.texel_size)
                })
                .fold(0.0, f32::max);
            let max_distance = if world > 0.0 { world } else { 8192.0 };
            let clay_cascades: bevy::light::CascadeShadowConfig =
                bevy::light::CascadeShadowConfigBuilder {
                    num_cascades: 4,
                    minimum_distance: 0.1,
                    maximum_distance: max_distance,
                    // Geometric splits from ~max/64: hovering hundreds of
                    // meters up shouldn't waste a cascade on the first 5 m.
                    first_cascade_far_bound: max_distance / 64.0,
                    overlap_proportion: 0.2,
                }
                .into();
            state.prev = suns
                .iter()
                .map(|(entity, light, cascades)| {
                    (entity, light.shadow_maps_enabled, cascades.clone())
                })
                .collect();
            for (_, mut light, mut cascades) in &mut suns {
                light.shadow_maps_enabled = true;
                *cascades = clay_cascades.clone();
            }
        } else {
            for (entity, mut light, mut cascades) in &mut suns {
                let prev = state
                    .prev
                    .iter()
                    .find(|(prev_entity, ..)| *prev_entity == entity);
                let (enabled, config) = match prev {
                    Some((_, enabled, config)) => (*enabled, config.clone()),
                    None => (false, Default::default()),
                };
                if light.shadow_maps_enabled != enabled {
                    light.shadow_maps_enabled = enabled;
                }
                *cascades = config;
            }
            state.prev.clear();
        }
    }
    // Solid terrain parts cast exactly while forced; late-spawned parts catch
    // up here. Wireframe-material parts keep `NotShadowCaster` always.
    let solid: Vec<_> = clipmaps
        .iter()
        .map(|(_, _, mats)| mats.solid.id())
        .collect();
    for (entity, material, not_caster) in &parts {
        if !solid.contains(&material.0.id()) {
            continue;
        }
        if state.forced && not_caster {
            commands.entity(entity).remove::<NotShadowCaster>();
        } else if !state.forced && !not_caster {
            commands.entity(entity).insert(NotShadowCaster);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::asset::RenderAssetUsages;
    use bevy::render::render_resource::{Extent3d, TextureDimension};

    #[test]
    fn r16uint_heightmap_retags_to_unorm() {
        // Simulate what bevy's PNG decoder produces: R16 bytes tagged R16Uint.
        let mut image = Image::new(
            Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            vec![0; 32],
            TextureFormat::R16Uint,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        let data_before = image.data.clone();
        assert!(retag_r16uint(&mut image));
        assert_eq!(image.texture_descriptor.format, TextureFormat::R16Unorm);
        assert_eq!(image.data, data_before, "a relabel, not a transcode");
        // Already-Unorm images are left untouched (no spurious re-upload).
        assert!(!retag_r16uint(&mut image));
    }

    /// A surround 40 m under a heightmap whose edge is ridged: it meets the
    /// edge, the ridges end within a few widths of it, and it's back on its own
    /// heights past the blend.
    #[test]
    fn a_surround_meets_the_edge_without_running_it_on() {
        const SIDE: usize = 64;
        let encode = |metres: f32| ((metres / 200.0 * 65535.0).round() as u16).to_le_bytes();
        // 128 m across, ridged every 16 m along Z.
        let ridge = |z: f32| 100.0 + 10.0 * (z * std::f32::consts::TAU / 16.0).cos();
        let tile: Vec<u8> = (0..SIDE * SIDE)
            .flat_map(|i| encode(ridge((i / SIDE) as f32 * 2.0 - 64.0)))
            .collect();
        let mut data: Vec<u8> = (0..SIDE * SIDE).flat_map(|_| encode(60.0)).collect();
        let size = UVec2::splat(SIDE as u32);
        let surround = TerrainSurround {
            layers: vec![SurroundLayer {
                heightmap: Handle::default(),
                texel_size: 8.0,
                center: Vec2::ZERO,
                sun: None,
                masks: None,
            }],
            min: 0.0,
            max: 200.0,
            blend: 100.0,
        };
        let heights = TileHeights {
            texels: &tile,
            size,
            texel: 2.0,
            min: 0.0,
            max: 200.0,
        };
        join_surround_heights(&mut data, size, &surround, Some(heights));
        let at = |x: f32, z: f32| 200.0 * bilinear_r16(&data, size, Vec2::new(x, z) / 8.0 + 32.0);
        assert!(
            (at(-64.0, 0.0) - ridge(0.0)).abs() < 0.1,
            "{} at the edge",
            at(-64.0, 0.0)
        );
        assert!(
            (at(-64.0, 8.0) - ridge(8.0)).abs() < 0.1,
            "{} between ridges",
            at(-64.0, 8.0)
        );
        let beside = [at(-88.0, 0.0), at(-88.0, 8.0)];
        assert!(
            (beside[0] - beside[1]).abs() < 3.0,
            "the ridges run on: {beside:?}"
        );
        assert!(
            beside[0] > 85.0,
            "24 m out it's still up by the edge: {beside:?}"
        );
        assert!(
            (at(-176.0, 0.0) - 60.0).abs() < 0.1,
            "{} past the blend",
            at(-176.0, 0.0)
        );
        assert!(
            (at(-120.0, -120.0) - at(120.0, 120.0)).abs() < 3.0,
            "every corner alike"
        );
    }
}

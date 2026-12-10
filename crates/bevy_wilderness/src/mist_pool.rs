//! Mist that pools in the terrain's gullies ([`HeightFog::pool`]) where one
//! flat level would drown whatever lies lower: a map of the surface it fills
//! to, the ground smoothed until dips of the gully's size are gone, over the
//! clipmap's heightmap. Under the surface the mist is even, and above it thins
//! as an unpooled mist does above its base (`fog_functions.wesl`).
//!
//! The map is made here, on the CPU, from the heightmap and two numbers, so a
//! level holds no file for it. Past the heightmap there's no mist.
//!
//! [`HeightFog::pool`]: crate::HeightFog::pool

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use crate::heightfield::Heightfield;
use crate::{Clipmap, TerrainFog};

/// Mist pooled in the gullies of the terrain: see [`crate::HeightFog::pool`].
#[derive(Clone, Copy, PartialEq, Debug, Reflect)]
pub struct MistPool {
    /// Metres across: a dip narrower than this holds mist, and ground that's
    /// level over more than this is open.
    pub gully_size: f32,
    /// Metres the pool stands above the smoothed ground, or below it,
    /// negative: 0 leaves open ground at the mist's full density, and under 0
    /// only dips deeper than that hold any.
    pub level: f32,
}

/// The map's cells, each way.
const CELLS: usize = 256;
/// Heights averaged into a cell, each way.
const TAPS: usize = 4;
/// Narrowest smoothing, in cells: under it the map can't hold the surface.
const NARROWEST: f32 = 1.0;

/// The surface the mist pools to and how much of it there is, over the
/// heightmap.
#[derive(Clone, PartialEq, Debug)]
pub struct PoolSurface {
    half_extent: Vec2,
    /// `CELLS` × `CELLS`, rows along z: the surface's world height, and the
    /// mist's share, 1 but for the fade to nothing at the heightmap's edge.
    cells: Vec<[f32; 2]>,
}

impl PoolSurface {
    fn new(field: &Heightfield, pool: MistPool) -> Self {
        let half_extent = field.half_extent();
        let cell = half_extent * 2.0 / CELLS as f32;
        let mut heights = vec![0.0f32; CELLS * CELLS];
        for row in 0..CELLS {
            for column in 0..CELLS {
                let mut sum = 0.0;
                for tap in 0..TAPS * TAPS {
                    let within =
                        (Vec2::new((tap % TAPS) as f32, (tap / TAPS) as f32) + 0.5) / TAPS as f32;
                    sum += field.height(
                        -half_extent + (Vec2::new(column as f32, row as f32) + within) * cell,
                    );
                }
                heights[row * CELLS + column] = sum / (TAPS * TAPS) as f32;
            }
        }
        // A Gaussian whose width at half height is the gully's: one axis, then
        // the other.
        let widths = (pool.gully_size.max(0.0) / 2.355 / cell).max(Vec2::splat(NARROWEST));
        let smoothed = blur(&blur(&heights, widths.x, 1), widths.y, CELLS);
        // The mist fades out over a gully's width from the edge.
        let fade = (pool.gully_size / cell.min_element()).max(2.0);
        let cells = smoothed
            .iter()
            .enumerate()
            .map(|(index, height)| {
                let (column, row) = (index % CELLS, index / CELLS);
                let from_edge = column.min(row).min(CELLS - 1 - column).min(CELLS - 1 - row) as f32;
                let share = (from_edge / fade).clamp(0.0, 1.0);
                [height + pool.level, share * share * (3.0 - 2.0 * share)]
            })
            .collect();
        Self { half_extent, cells }
    }

    /// The surface's height and the mist's share over `xz`: none past the map.
    pub fn at(&self, xz: Vec2) -> (f32, f32) {
        let uv = xz / (self.half_extent * 2.0) + 0.5;
        if uv.cmplt(Vec2::ZERO).any() || uv.cmpgt(Vec2::ONE).any() {
            return (0.0, 0.0);
        }
        let position = (uv * CELLS as f32 - 0.5).clamp(Vec2::ZERO, Vec2::splat(CELLS as f32 - 1.0));
        let base = position.floor();
        let f = position - base;
        let cell = |dx: usize, dy: usize| {
            let x = (base.x as usize + dx).min(CELLS - 1);
            let y = (base.y as usize + dy).min(CELLS - 1);
            Vec2::from(self.cells[y * CELLS + x])
        };
        let value = cell(0, 0)
            .lerp(cell(1, 0), f.x)
            .lerp(cell(0, 1).lerp(cell(1, 1), f.x), f.y);
        (value.x, value.y)
    }

    /// The mist's density at `height` over `xz`, as a share of the pool's:
    /// even under the surface, thinning by `falloff` per metre above it.
    pub fn density(&self, xz: Vec2, height: f32, falloff: f32) -> f32 {
        let (surface, share) = self.at(xz);
        share * (-falloff * (height - surface).max(0.0)).max(-60.0).exp()
    }

    /// World XZ to the map's UV, as `uv = xz * scale + 0.5`.
    pub fn inv_size(&self) -> Vec2 {
        0.5 / self.half_extent.max(Vec2::splat(1e-4))
    }

    fn image(&self) -> Image {
        let data = self
            .cells
            .iter()
            .flat_map(|[surface, share]| [half_float(*surface), half_float(*share)])
            .flat_map(u16::to_le_bytes)
            .collect();
        let mut image = Image::new(
            Extent3d {
                width: CELLS as u32,
                height: CELLS as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rg16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.sampler = linear_clamp();
        image
    }
}

/// `value` as a half float's bits, nearest; under its smallest normal, 0.
fn half_float(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exponent <= 0 {
        return sign;
    }
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    let mantissa = bits & 0x7f_ffff;
    // A carry out of the mantissa lands in the exponent, as it should.
    (sign | ((exponent as u16) << 10) | (mantissa >> 13) as u16) + ((mantissa >> 12) & 1) as u16
}

fn linear_clamp() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..default()
    })
}

/// `values`, a `CELLS`-square grid, blurred along the axis whose neighbours are
/// `stride` apart by a Gaussian of `sigma` cells, the edge's value held past it.
fn blur(values: &[f32], sigma: f32, stride: usize) -> Vec<f32> {
    let reach = (sigma * 3.0).ceil() as isize;
    let weights: Vec<f32> = (-reach..=reach)
        .map(|offset| (-0.5 * (offset as f32 / sigma).powi(2)).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    let last = CELLS as isize - 1;
    (0..values.len())
        .map(|index| {
            let along = (index / stride % CELLS) as isize;
            let start = index as isize - along * stride as isize;
            let sum: f32 = weights
                .iter()
                .zip(-reach..=reach)
                .map(|(weight, offset)| {
                    let at = (along + offset).clamp(0, last);
                    weight * values[(start + at * stride as isize) as usize]
                })
                .sum();
            sum / total
        })
        .collect()
}

/// What a [`PoolSurface`] was worked out from.
#[derive(Clone, Copy, PartialEq)]
struct Source {
    heightmap: AssetId<Image>,
    texel_size: f32,
    min: f32,
    max: f32,
    pool: MistPool,
}

/// The pool's map for materials that fog themselves, as
/// [`FogShadowVolume`](crate::FogShadowVolume) is: bind [`image`](Self::image)
/// and pass it to `fog_functions.wesl`'s `fog_layers`. Always bindable; its
/// placeholder is never read, [`HeightFogParams`](crate::HeightFogParams)
/// saying whether the mist is pooled.
#[derive(Resource, Clone)]
pub struct MistPoolMap {
    /// Rg16Float: the surface's world height, the mist's share.
    pub image: Handle<Image>,
    placeholder: Handle<Image>,
    surface: Option<PoolSurface>,
    source: Option<Source>,
}

impl FromWorld for MistPoolMap {
    fn from_world(world: &mut World) -> Self {
        let mut image = Image::new_fill(
            Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            &[0; 4],
            TextureFormat::Rg16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.sampler = linear_clamp();
        let placeholder = world.resource_mut::<Assets<Image>>().add(image);
        Self {
            image: placeholder.clone(),
            placeholder,
            surface: None,
            source: None,
        }
    }
}

impl MistPoolMap {
    /// The pool, once there's a heightmap to make it from.
    pub fn surface(&self) -> Option<&PoolSurface> {
        self.surface.as_ref()
    }
}

/// Keeps [`MistPoolMap`] the pool of the fog and the terrain there are.
pub(crate) fn update_mist_pool(
    fog: Res<TerrainFog>,
    clipmaps: Query<&Clipmap>,
    mut image_events: MessageReader<AssetEvent<Image>>,
    mut images: ResMut<Assets<Image>>,
    mut map: ResMut<MistPoolMap>,
) {
    let edited = image_events.read().any(|event| {
        map.source
            .is_some_and(|source| event.is_modified(source.heightmap))
    });
    let wanted = fog.0.pool.filter(|_| fog.0.density > 0.0).and_then(|pool| {
        let clipmap = clipmaps.iter().next()?;
        Some((
            clipmap,
            Source {
                heightmap: clipmap.heightmap.id(),
                texel_size: clipmap.texel_size,
                min: clipmap.min,
                max: clipmap.max,
                pool,
            },
        ))
    });
    let Some((clipmap, source)) = wanted else {
        if map.source.is_some() {
            map.source = None;
            map.surface = None;
            map.image = map.placeholder.clone();
        }
        return;
    };
    if map.source == Some(source) && !edited {
        return;
    }
    let Some(surface) = images
        .get(&clipmap.heightmap)
        .and_then(|image| Heightfield::new(image, source.texel_size, source.min, source.max))
        .map(|field| PoolSurface::new(&field, source.pool))
    else {
        return;
    };
    map.image = images.add(surface.image());
    map.surface = Some(surface);
    map.source = Some(source);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain 100 m up with a trench 40 m deep and 96 m wide down its middle.
    fn trenched() -> Image {
        let size = 512usize;
        let mut data = Vec::with_capacity(size * size * 2);
        for _row in 0..size {
            for column in 0..size {
                let metres: f32 = if column.abs_diff(size / 2) < 24 {
                    60.0
                } else {
                    100.0
                };
                data.extend_from_slice(&((metres / 200.0 * 65535.0) as u16).to_le_bytes());
            }
        }
        Image::new(
            Extent3d {
                width: size as u32,
                height: size as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::R16Unorm,
            RenderAssetUsages::MAIN_WORLD,
        )
    }

    fn surface(pool: MistPool) -> PoolSurface {
        let image = trenched();
        PoolSurface::new(&Heightfield::new(&image, 2.0, 0.0, 200.0).unwrap(), pool)
    }

    #[test]
    fn mist_fills_the_trench_and_leaves_the_plain() {
        let pool = surface(MistPool {
            gully_size: 300.0,
            level: -10.0,
        });
        let falloff = std::f32::consts::LN_10 / 10.0;
        // The trench's floor is under the surface: the pool's full density.
        assert!((pool.density(Vec2::ZERO, 60.0, falloff) - 1.0).abs() < 1e-3);
        // The plain, 200 m from the trench, stands 10 m over it: a tenth.
        let plain = pool.density(Vec2::new(200.0, 0.0), 100.0, falloff);
        assert!(plain < 0.2, "{plain}");
    }

    #[test]
    fn there_is_no_mist_at_the_edge_or_past_it() {
        let pool = surface(MistPool {
            gully_size: 100.0,
            level: 50.0,
        });
        assert_eq!(pool.density(Vec2::new(0.0, 511.9), 0.0, 0.1), 0.0);
        assert_eq!(pool.density(Vec2::new(0.0, 600.0), 0.0, 0.1), 0.0);
        assert!(pool.density(Vec2::new(0.0, 0.0), 0.0, 0.1) > 0.99);
    }

    #[test]
    fn half_floats_hold_heights() {
        assert_eq!(half_float(0.0), 0);
        assert_eq!(half_float(1.0), 0x3c00);
        assert_eq!(half_float(-2.0), 0xc000);
        assert_eq!(half_float(1312.0), 0x6520);
    }

    #[test]
    fn a_wider_gully_size_smooths_further() {
        let narrow = surface(MistPool {
            gully_size: 40.0,
            level: 0.0,
        });
        let wide = surface(MistPool {
            gully_size: 400.0,
            level: 0.0,
        });
        // Over the trench the narrow surface has followed it down.
        assert!(narrow.at(Vec2::ZERO).0 < wide.at(Vec2::ZERO).0 - 10.0);
    }
}

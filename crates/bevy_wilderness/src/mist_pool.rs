//! Mist that pools in the terrain's gullies ([`HeightFog::pool`]) where one
//! flat level would drown whatever lies lower: a map of the surface it fills to
//! and of the sun it gets, over the clipmap's heightmap. Under the surface the
//! mist is even, and above it thins as an unpooled mist does above its base
//! (`fog_functions.wesl`).
//!
//! On a still night air cools against the ground, and the cold air runs downhill
//! and collects. The pools are where that settles: air made evenly over all of the
//! terrain, flowing down its own slope the faster the deeper it lies, and mixing
//! away as it goes. So a valley floor fills nearly level from side to side, a
//! gully feeds it a thin stream, and slopes and crests run dry.
//!
//! The map is made here, on the CPU and off the main thread, from the heightmap and
//! one number, so a level holds no file for it. It runs on over the clipmap's
//! surround, whose valleys feed the heightmap's and carry the mist out of sight;
//! without one there's no mist past the heightmap.
//!
//! [`HeightFog::pool`]: crate::HeightFog::pool

use std::sync::Arc;

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    tasks::{block_on, poll_once, AsyncComputeTaskPool, Task, TaskPool},
};

use crate::clipmap::ClipmapSurround;
use crate::heightfield::Heightfield;
use crate::{Clipmap, TerrainFog};

/// Mist pooled in the gullies of the terrain: see [`crate::HeightFog::pool`].
#[derive(Clone, Copy, PartialEq, Debug, Reflect)]
pub struct MistPool {
    /// Metres deep it lies along the floor of a main valley, about: less in the
    /// gullies that feed it, more where valleys meet or one is dammed.
    pub depth: f32,
}

/// Cells the air is settled on, each way: a power of two.
pub(crate) const CELLS: usize = 256;
/// Heights averaged into a cell, each way.
const TAPS: usize = 4;
/// The map's cells each way with a surround: `CELLS` of them over the heightmap, and
/// the rest, wider, over the country round it. `pool_uv` in fog_functions.wesl has
/// the same share.
const WIDE_CELLS: usize = CELLS * 3 / 2;
/// How many times further than the heightmap the map can reach.
const FURTHEST: f32 = 4.0;
/// Cells over which the mist gives out at the map's edge, and over which the
/// heightmap's gives way to the surround's.
const FADE: f32 = 8.0;
/// How many times deeper a main valley fills than open, level ground does.
const GATHERED: f32 = 5.0;
/// Metres the air runs down a slope of 1 in 1 before it has mixed away.
const RUN: f32 = 2_000.0;
/// Passes over the grid at 16 cells a side and at each doubling: a pass carries the
/// air right across, so the coarse grids place it and the fine ones shape it.
const PASSES: [usize; 5] = [32, 32, 24, 16, 8];
/// The same for the heightmap inside a surround, which has placed the air already.
const PASSES_WITHIN: [usize; 2] = [16, 10];
/// Metres across the patches where more or less air cools, the billows of the mist's
/// top, and its thicker and thinner banks.
const PATCHES: f32 = 450.0;
const BILLOWS: f32 = 140.0;
const BANKS: f32 = 260.0;
/// How much a patch adds or takes, how high a billow stands, and how much thicker a
/// bank is, as shares of the mist's own there.
const PATCHY: f32 = 0.6;
const BILLOWY: f32 = 0.2;
const BANKED: f32 = 0.45;
/// The share of light a droplet turns aside enough to count as scattered: past
/// Henyey-Greenstein's g of 0.85, the rest goes on as sunlight. Also in
/// fog_functions.wesl.
const TURNED: f32 = 0.15;
/// Half as wide as a pool is told apart from a wider one, cells.
const WIDEST: f32 = 16.0;

/// The ground a clipmap's surround has, coarsely: a square about the origin,
/// `reach` times as wide as the heightmap each way.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Country {
    reach: f32,
    /// `CELLS` × `CELLS`, rows along z.
    ground: Vec<f32>,
}

impl Country {
    /// Of a surround that holds the ground `edge` metres each way from the origin,
    /// about a heightmap `half_extent` that way. `None` for a surround too small to
    /// matter.
    pub(crate) fn new(half_extent: Vec2, edge: f32, height: impl Fn(Vec2) -> f32) -> Option<Self> {
        let reach = (edge / half_extent.max_element()).min(FURTHEST);
        (reach > 1.25).then(|| Self {
            reach,
            ground: averaged(half_extent * reach, height),
        })
    }
}

/// The mean height of each of `CELLS` × `CELLS` over `half_extent` each way.
fn averaged(half_extent: Vec2, height: impl Fn(Vec2) -> f32) -> Vec<f32> {
    let cell = half_extent * 2.0 / CELLS as f32;
    (0..CELLS * CELLS)
        .map(|index| {
            let corner = Vec2::new((index % CELLS) as f32, (index / CELLS) as f32);
            let sum: f32 = (0..TAPS * TAPS)
                .map(|tap| {
                    let within = Vec2::new((tap % TAPS) as f32, (tap / TAPS) as f32) + 0.5;
                    height(-half_extent + (corner + within / TAPS as f32) * cell)
                })
                .sum();
            sum / (TAPS * TAPS) as f32
        })
        .collect()
}

/// The surface the mist pools to, how much of it there is and the sun on it.
#[derive(Clone, PartialEq, Debug)]
pub struct PoolSurface {
    /// The heightmap's.
    half_extent: Vec2,
    /// How many times as far the map goes: 1 without a surround.
    reach: f32,
    /// The map's cells each way.
    side: usize,
    /// `side` × `side`, rows along z, as all of these are: the ground.
    ground: Vec<f32>,
    /// The surface's world height, and the mist's share: about 1, more in its banks,
    /// fading to nothing at the map's edge.
    cells: Vec<[f32; 2]>,
    /// Metres each way the mist lies like this: about as far as its pool is wide.
    widths: Vec<f32>,
    /// The sun on the mist, over what a thin wisp in the open has.
    lit: Vec<f32>,
}

/// What lights a pool.
#[derive(Clone, Copy, PartialEq, Debug)]
struct PoolSun {
    to_sun: Vec3,
    /// The mist's extinction under its surface, per metre.
    extinction: f32,
}

impl PoolSurface {
    fn new(field: &Heightfield, country: Option<&Country>, pool: MistPool) -> Self {
        let half_extent = field.half_extent();
        let near = averaged(half_extent, |at| field.height(at));
        let far = country.map(|country| {
            Pools::settle(half_extent * country.reach, country.ground.clone(), pool, None)
        });
        let near = Pools::settle(half_extent, near, pool, far.as_ref());

        let side = if country.is_some() { WIDE_CELLS } else { CELLS };
        let mut surface = Self {
            half_extent,
            reach: country.map_or(1.0, |country| country.reach),
            side,
            ground: Vec::new(),
            cells: Vec::new(),
            widths: Vec::with_capacity(side * side),
            lit: Vec::new(),
        };
        let cells = surface.side * surface.side;
        let (mut ground, mut held) = (Vec::with_capacity(cells), Vec::with_capacity(cells));
        for index in 0..cells {
            let at = surface.position(index);
            let from_edge = (half_extent - at.abs()) / (half_extent * 2.0 / CELLS as f32);
            let within = smoothstep(0.0, FADE, from_edge.min_element());
            let value = match &far {
                Some(far) if within <= 0.0 => far.at(at),
                Some(far) if within < 1.0 => far.at(at).lerp(near.at(at), within),
                _ => near.at(at),
            };
            let (column, row) = (index % surface.side, index / surface.side);
            let last = surface.side - 1;
            let from_edge = column.min(row).min(last - column).min(last - row);
            let bank = 1.0 + BANKED * noise((at + bend(at)) / BANKS, 3, 3);
            ground.push(value.x);
            surface.widths.push(value.z);
            held.push([
                value.y,
                smoothstep(0.0, FADE, from_edge as f32) * bank.max(0.2),
            ]);
        }
        surface.ground = ground;
        surface.lit = vec![1.0; cells];
        surface.cells = held;
        surface
    }

    /// Works out the sun on the mist: what's left of it a third of the way down each
    /// column, past the terrain and the mist on its way there. Thin mist takes it
    /// alike whichever way its top leans, and thick mist as ground does.
    fn light(&mut self, sun: PoolSun) {
        let across = sun.to_sun.xz();
        let flat = across.length().max(1e-4);
        let (toward, rise) = (across / flat, sun.to_sun.y / flat);
        let slant = (1.0 + rise * rise).sqrt();
        let cell = (self.half_extent * 2.0 / CELLS as f32).min_element();
        let furthest = self.half_extent * self.reach;
        let highest = self.ground.iter().fold(f32::MIN, |high, ground| high.max(*ground));
        let scattered = TURNED * sun.extinction;
        self.lit = (0..self.cells.len())
            .map(|index| {
                if rise <= 0.0 {
                    return 0.0;
                }
                let (surface, ground) = (self.cells[index][0], self.ground[index]);
                let depth = surface - ground;
                // Dry, and no reading of mist beside it takes this in.
                if self.widths[index] <= 0.0 {
                    return 1.0;
                }
                let at = self.position(index);
                let from = (surface - depth.max(0.0) / 3.0).max(ground + 2.0);
                let (mut through, mut open) = (0.0, 1.0f32);
                let (mut before, mut step) = (0.0, cell * 0.5);
                while from + before * rise < highest.max(surface) && open > 0.0 {
                    let distance = before + step * 0.5;
                    let point = at + toward * distance;
                    if point.abs().cmpgt(furthest).any() {
                        break;
                    }
                    let height = from + distance * rise;
                    let (ground, surface, share) = self.column(point);
                    through += share * step * smoothstep(-2.0, 2.0, surface - height);
                    open = open.min(smoothstep(-1.0, 1.0, (height - ground) / (0.02 * distance + 4.0)));
                    before += step;
                    step *= 1.15;
                }
                let past = (-scattered * through * slant).exp();
                let thick = 1.0 - (-2.0 * scattered * depth.max(0.0)).exp();
                let facing = self.normal(at, cell).dot(sun.to_sun.normalize());
                open * past.lerp(4.0 * facing.max(0.0), thick)
            })
            .collect();
    }

    /// The mist's top about `xz`, up.
    fn normal(&self, xz: Vec2, cell: f32) -> Vec3 {
        let slope = |along: Vec2| self.at(xz + along).0 - self.at(xz - along).0;
        Vec3::new(-slope(Vec2::X * cell), 2.0 * cell, -slope(Vec2::Y * cell)).normalize()
    }

    /// The share of the map the heightmap takes.
    fn within(&self) -> f32 {
        CELLS as f32 / self.side as f32
    }

    /// World XZ of a cell's middle.
    fn position(&self, index: usize) -> Vec2 {
        let cell = Vec2::new((index % self.side) as f32, (index / self.side) as f32);
        let from_middle = (cell + 0.5) / self.side as f32 - 0.5;
        let within = self.within();
        let beyond = (from_middle.abs() - within * 0.5).max(Vec2::ZERO);
        let far = beyond * (self.reach - 1.0) / (1.0 - within).max(1e-4);
        let near = from_middle.abs().min(Vec2::splat(within * 0.5)) / within;
        (near + far) * from_middle.signum() * self.half_extent * 2.0
    }

    /// The four cells about `xz` and how far it is between them; `None` past the map.
    /// Matches `pool_uv` in fog_functions.wesl.
    fn about(&self, xz: Vec2) -> Option<([usize; 4], Vec2)> {
        let from_middle = xz / (self.half_extent * 2.0);
        if from_middle.abs().max_element() > 0.5 * self.reach {
            return None;
        }
        let within = self.within();
        let near = from_middle.abs() * within;
        let far = within * 0.5
            + (from_middle.abs() - 0.5) * (1.0 - within) / (self.reach - 1.0).max(1e-4);
        let uv = near.min(if self.reach > 1.0 { far } else { near }) * from_middle.signum() + 0.5;
        Some(about(uv, self.side))
    }

    /// The surface's height and the mist's share over `xz`: none past the map.
    pub fn at(&self, xz: Vec2) -> (f32, f32) {
        let (_, surface, share) = self.column(xz);
        (surface, share)
    }

    /// The ground too, before them.
    fn column(&self, xz: Vec2) -> (f32, f32, f32) {
        let Some((cells, f)) = self.about(xz) else {
            return (0.0, 0.0, 0.0);
        };
        let value = bilinear(cells, f, |i| {
            Vec3::new(self.ground[i], self.cells[i][0], self.cells[i][1])
        });
        value.into()
    }

    /// The mist's density at `height` over `xz`, as a share of the pool's:
    /// even under the surface, thinning by `falloff` per metre above it.
    pub fn density(&self, xz: Vec2, height: f32, falloff: f32) -> f32 {
        let (surface, share) = self.at(xz);
        share * (-falloff * (height - surface).max(0.0)).max(-60.0).exp()
    }

    /// The mist straight up from `height` over `xz`, as metres of the pool's own.
    pub fn overhead(&self, xz: Vec2, height: f32, falloff: f32) -> f32 {
        let (surface, share) = self.at(xz);
        let over = height - surface;
        share * ((-over).max(0.0) + (-falloff * over.max(0.0)).exp() / falloff)
    }

    /// World XZ to the heightmap's own UV, as `uv = xz * scale + 0.5`.
    pub fn inv_size(&self) -> Vec2 {
        0.5 / self.half_extent.max(Vec2::splat(1e-4))
    }

    /// How many times as far as the heightmap the map goes, each way.
    pub fn reach(&self) -> f32 {
        self.reach
    }

    fn image(&self) -> Image {
        let data = self
            .cells
            .iter()
            .zip(self.lit.iter().zip(&self.widths))
            .flat_map(|([surface, share], (lit, width))| [*surface, *share, *lit, *width])
            .flat_map(|value| half_float(value).to_le_bytes())
            .collect();
        let mut image = Image::new(
            Extent3d {
                width: self.side as u32,
                height: self.side as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.sampler = linear_clamp();
        image
    }
}

/// The four cells about `uv` of a grid `side` a side, and how far it is between them.
fn about(uv: Vec2, side: usize) -> ([usize; 4], Vec2) {
    let position = (uv * side as f32 - 0.5).clamp(Vec2::ZERO, Vec2::splat(side as f32 - 1.0));
    let base = position.floor();
    let (x, y) = (base.x as usize, base.y as usize);
    let (right, down) = ((x + 1).min(side - 1), (y + 1).min(side - 1));
    (
        [y * side + x, y * side + right, down * side + x, down * side + right],
        position - base,
    )
}

fn bilinear(cells: [usize; 4], f: Vec2, value: impl Fn(usize) -> Vec3) -> Vec3 {
    let [a, b, c, d] = cells.map(value);
    a.lerp(b, f.x).lerp(c.lerp(d, f.x), f.y)
}

/// Noise that bends whatever it's added to, so nothing lines up with the axes.
fn bend(at: Vec2) -> Vec2 {
    Vec2::new(noise(at / 500.0, 11, 2), noise(at / 500.0, 12, 2)) * 200.0
}

/// The air settled over a square about the origin, `CELLS` × `CELLS`, rows along z.
struct Pools {
    half_extent: Vec2,
    ground: Vec<f32>,
    depths: Vec<f32>,
    /// The mist's top: over dry ground, under it.
    heights: Vec<f32>,
    /// How wide the pool is, metres, and a little way past its shore.
    widths: Vec<f32>,
}

impl Pools {
    /// `around` it, more of the same.
    fn settle(half_extent: Vec2, ground: Vec<f32>, pool: MistPool, around: Option<&Pools>) -> Self {
        let cell = half_extent * 2.0 / CELLS as f32;
        let at = |index: usize| {
            -half_extent + (Vec2::new((index % CELLS) as f32, (index / CELLS) as f32) + 0.5) * cell
        };
        let level = (pool.depth / GATHERED).max(0.1);
        let made: Vec<f32> = (0..CELLS * CELLS)
            .map(|index| {
                let at = at(index);
                level * (1.0 + PATCHY * noise((at + bend(at)) / PATCHES, 1, 3)).max(0.05)
            })
            .collect();
        let depths = settle(&ground, &made, half_extent, around);

        // Air this thin is a film on the slopes, not a pool. The pools' own surface
        // carries on under the ground beside them, so that it's the ground that
        // draws their shore and not the cells.
        let pooled: Vec<f32> = depths
            .iter()
            .map(|depth| smoothstep(level, 2.0 * level, *depth))
            .collect();
        let near = |values: Vec<f32>| blur(&blur(&values, 2.0, 1), 2.0, CELLS);
        let weights = near(pooled.clone());
        let surfaces = near(
            (0..CELLS * CELLS)
                .map(|i| pooled[i] * (ground[i] + depths[i]))
                .collect(),
        );
        let wide = widths(&pooled.iter().map(|share| *share > 0.5).collect::<Vec<_>>());
        let beside = near((0..CELLS * CELLS).map(|i| pooled[i] * wide[i]).collect());
        let widths = (0..CELLS * CELLS)
            .map(|i| wide[i].max(beside[i] / weights[i].max(0.02)) * cell.min_element())
            .collect();
        let heights = (0..CELLS * CELLS)
            .map(|i| {
                let surface = ground[i] + depths[i];
                let dry = surface - (2.0 * level).max(pool.depth);
                let beside = surfaces[i] / weights[i].max(1e-4);
                let beside = dry + (beside - dry) * smoothstep(0.0, 0.12, weights[i]);
                let at = at(i);
                let billow = noise((at + bend(at) * 0.5) / BILLOWS, 2, 3);
                surface * pooled[i]
                    + beside.min(surface) * (1.0 - pooled[i])
                    + BILLOWY * depths[i].min(60.0) * billow * pooled[i]
            })
            .collect();
        Self {
            half_extent,
            ground,
            depths,
            heights,
            widths,
        }
    }

    fn sample(&self, xz: Vec2, value: impl Fn(usize) -> Vec3) -> Vec3 {
        let (cells, f) = about(xz / (self.half_extent * 2.0) + 0.5, CELLS);
        bilinear(cells, f, value)
    }

    /// The ground, the mist's top and its pool's width over `xz`.
    fn at(&self, xz: Vec2) -> Vec3 {
        self.sample(xz, |i| {
            Vec3::new(self.ground[i], self.heights[i], self.widths[i])
        })
    }

    /// The ground and the air's depth over `xz`.
    fn air_at(&self, xz: Vec2) -> Vec2 {
        self.sample(xz, |i| Vec3::new(self.ground[i], self.depths[i], 0.0))
            .truncate()
    }
}

/// How wide the pool each cell is in is there, in cells: across the widest disc of
/// `wet` cells that takes the cell in. 0 for a dry one. `CELLS` × `CELLS`.
fn widths(wet: &[bool]) -> Vec<f32> {
    // How far each cell is from a dry one, by steps to its neighbours.
    let mut from_shore: Vec<f32> = wet.iter().map(|wet| if *wet { f32::MAX } else { 0.0 }).collect();
    let step = |from_shore: &mut [f32], i: usize, back: bool| {
        let (x, y) = ((i % CELLS) as isize, (i / CELLS) as isize);
        let sign = if back { -1 } else { 1 };
        for (dx, dy, far) in [(1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.41), (-1, 1, 1.41)] {
            let (x, y) = (x + sign * dx, y + sign * dy);
            if (0..CELLS as isize).contains(&x) && (0..CELLS as isize).contains(&y) {
                let there = from_shore[y as usize * CELLS + x as usize] + far;
                from_shore[i] = from_shore[i].min(there);
            }
        }
    };
    (0..CELLS * CELLS).for_each(|i| step(&mut from_shore, i, true));
    (0..CELLS * CELLS).rev().for_each(|i| step(&mut from_shore, i, false));

    let mut widths = vec![0.0f32; CELLS * CELLS];
    for y in 0..CELLS {
        for x in 0..CELLS {
            let radius = from_shore[y * CELLS + x].min(WIDEST);
            // The discs of the cells beside it take its own in, but along the middle.
            let within = |x: usize, y: usize| from_shore[y * CELLS + x] >= radius + 0.9;
            let covered = x > 0 && within(x - 1, y)
                || x + 1 < CELLS && within(x + 1, y)
                || y > 0 && within(x, y - 1)
                || y + 1 < CELLS && within(x, y + 1);
            if radius <= 0.0 || covered && radius < WIDEST {
                continue;
            }
            let reach = radius as usize;
            for v in y.saturating_sub(reach)..=(y + reach).min(CELLS - 1) {
                for u in x.saturating_sub(reach)..=(x + reach).min(CELLS - 1) {
                    let off = Vec2::new(u as f32 - x as f32, v as f32 - y as f32);
                    if off.length() < radius {
                        let width = &mut widths[v * CELLS + u];
                        *width = width.max(2.0 * radius);
                    }
                }
            }
        }
    }
    widths
}

fn smoothstep(from: f32, to: f32, value: f32) -> f32 {
    let share = ((value - from) / (to - from)).clamp(0.0, 1.0);
    share * share * (3.0 - 2.0 * share)
}

/// Smooth noise about 0, within about ±1, of `octaves` each half as wide and as
/// strong as the last, the first a unit across.
fn noise(at: Vec2, seed: u32, octaves: u32) -> f32 {
    let lattice = |x: i32, y: i32, seed: u32| {
        let mut h = (x as u32).wrapping_mul(0x9e37_79b1)
            ^ (y as u32).wrapping_mul(0x85eb_ca77)
            ^ seed.wrapping_mul(0xc2b2_ae3d);
        h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
        h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
        (h ^ (h >> 15)) as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    let (mut sum, mut strength, mut at) = (0.0, 1.0, at);
    for octave in 0..octaves {
        let base = at.floor();
        let f = at - base;
        let f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
        let (x, y) = (base.x as i32, base.y as i32);
        let of = |dx: i32, dy: i32| lattice(x + dx, y + dy, seed.wrapping_add(octave * 101));
        sum += strength
            * of(0, 0)
                .lerp(of(1, 0), f.x)
                .lerp(of(0, 1).lerp(of(1, 1), f.x), f.y);
        strength *= 0.5;
        at *= 2.0;
    }
    sum
}

/// How deep cold air lies over `ground` once it has settled, `made` being its depth
/// where it doesn't move: both `CELLS` square, over `half_extent` each way.
///
/// Solved from a coarse grid to the fine one, each starting from the last, or from
/// the air `around`, which then runs in and out at the edge. With none, the ground
/// falls on past the edge as it does inside it, and nothing runs in.
fn settle(ground: &[f32], made: &[f32], half_extent: Vec2, around: Option<&Pools>) -> Vec<f32> {
    let passes = if around.is_some() { &PASSES_WITHIN[..] } else { &PASSES[..] };
    let mut grids = vec![Grid::new(ground, made, CELLS, half_extent)];
    while grids.len() < passes.len() {
        grids.push(grids.last().unwrap().halved(half_extent));
    }
    grids.reverse();
    match around {
        Some(around) => grids[0].start(|at| around.air_at(at)),
        None => grids[0].depths = grids[0].made.clone(),
    }
    let mut coarser: Option<Grid> = None;
    for (mut grid, passes) in grids.into_iter().zip(passes) {
        if let Some(coarser) = &coarser {
            grid.start(|at| coarser.air_at(at));
        }
        if let Some(around) = around {
            grid.surround(|at| around.air_at(at));
        }
        grid.relax(*passes, around.is_none());
        coarser = Some(grid);
    }
    let grid = coarser.unwrap();
    (0..CELLS * CELLS).map(|i| grid.depths[grid.cell(i)]).collect()
}

/// The ground and the air on it at one size, `size` cells a side and one more all
/// round for what's past the edge.
struct Grid {
    size: usize,
    half_extent: Vec2,
    ground: Vec<f32>,
    made: Vec<f32>,
    depths: Vec<f32>,
}

impl Grid {
    fn new(ground: &[f32], made: &[f32], size: usize, half_extent: Vec2) -> Self {
        let wide = size + 2;
        let ringed = |values: &[f32]| {
            (0..wide * wide)
                .map(|i| {
                    let (x, y) = (i % wide, i / wide);
                    let (x, y) = (x.clamp(1, size) - 1, y.clamp(1, size) - 1);
                    values[y * size + x]
                })
                .collect::<Vec<f32>>()
        };
        let made = ringed(made);
        let mut grid = Self {
            size,
            half_extent,
            ground: ringed(ground),
            depths: made.clone(),
            made,
        };
        for (ring, edge, inner) in grid.ring() {
            grid.ground[ring] += (grid.ground[edge] - grid.ground[inner]).min(0.0);
        }
        grid
    }

    fn halved(&self, half_extent: Vec2) -> Self {
        let (size, wide) = (self.size / 2, self.size + 2);
        let halve = |values: &[f32]| -> Vec<f32> {
            (0..size * size)
                .map(|i| {
                    let at = (i / size * 2 + 1) * wide + i % size * 2 + 1;
                    (values[at] + values[at + 1] + values[at + wide] + values[at + wide + 1]) * 0.25
                })
                .collect()
        };
        Self::new(&halve(&self.ground), &halve(&self.made), size, half_extent)
    }

    /// Where the `i`th cell inside the ring is.
    fn cell(&self, i: usize) -> usize {
        (i / self.size + 1) * (self.size + 2) + i % self.size + 1
    }

    /// Each cell of the ring but its corners, the one it lies beside, and the next in.
    fn ring(&self) -> Vec<(usize, usize, usize)> {
        let (size, wide) = (self.size, self.size + 2);
        (1..=size)
            .flat_map(|i| {
                [
                    (i, i + wide, i + 2 * wide),
                    ((size + 1) * wide + i, size * wide + i, (size - 1) * wide + i),
                    (i * wide, i * wide + 1, i * wide + 2),
                    (i * wide + size + 1, i * wide + size, i * wide + size - 1),
                ]
            })
            .collect()
    }

    fn position(&self, cell: usize) -> Vec2 {
        let wide = self.size + 2;
        let at = Vec2::new((cell % wide) as f32, (cell / wide) as f32) - 0.5;
        (at / self.size as f32 - 0.5) * self.half_extent * 2.0
    }

    /// Takes the surface `air` has, a ground and a depth over world XZ, as its own.
    fn start(&mut self, air: impl Fn(Vec2) -> Vec2) {
        for cell in 0..self.depths.len() {
            let air = air(self.position(cell));
            self.depths[cell] = (air.x + air.y - self.ground[cell]).max(0.05 * self.made[cell]);
        }
    }

    /// Takes `air` past the edge as it is.
    fn surround(&mut self, air: impl Fn(Vec2) -> Vec2) {
        for (ring, ..) in self.ring() {
            let air = air(self.position(ring));
            (self.ground[ring], self.depths[ring]) = (air.x, air.y);
        }
    }

    /// The ground and the air's depth over `xz`.
    fn air_at(&self, xz: Vec2) -> Vec2 {
        let wide = self.size + 2;
        let from_corner = (xz / (self.half_extent * 2.0) + 0.5) * self.size as f32 + 1.0;
        let (cells, f) = about(from_corner / wide as f32, wide);
        bilinear(cells, f, |i| {
            Vec3::new(self.ground[i], self.depths[i], 0.0)
        })
        .truncate()
    }

    fn relax(&mut self, passes: usize, open: bool) {
        let (size, wide) = (self.size, self.size + 2);
        let across = (self.half_extent * 2.0 / size as f32).min_element();
        let flow = RUN / (across * across);
        let ring = self.ring();
        for pass in 0..passes {
            if open {
                for &(ring, edge, _) in &ring {
                    self.depths[ring] = self.depths[edge];
                }
            }
            for row in 1..=size {
                let y = if pass & 2 == 0 { row } else { size + 1 - row };
                for column in 1..=size {
                    let x = if pass & 1 == 0 { column } else { size + 1 - column };
                    self.balance(y * wide + x, flow);
                }
            }
        }
    }

    /// Gives a cell the depth at which it loses as much air as it gets, its
    /// neighbours as they are: air runs from the higher surface to the lower, as much
    /// as the higher has.
    fn balance(&mut self, at: usize, flow: f32) {
        let wide = self.size + 2;
        let (ground, made) = (self.ground[at], self.made[at]);
        let beside = [at - 1, at + 1, at - wide, at + wide]
            .map(|i| (self.ground[i] + self.depths[i], self.depths[i]));
        let mut depth = self.depths[at];
        for _ in 0..6 {
            let (mut surplus, mut slope) = (depth - made, 1.0);
            for (surface, there) in beside {
                let down = ground + depth - surface;
                if down > 0.0 {
                    surplus += flow * depth * down;
                    slope += flow * (down + depth);
                } else {
                    surplus += flow * there * down;
                    slope += flow * there;
                }
            }
            let next = depth - surplus / slope;
            let next = if next < 0.0 { depth * 0.25 } else { next };
            let settled = (next - depth).abs() < 1e-3;
            depth = next;
            if settled {
                break;
            }
        }
        self.depths[at] = depth;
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

/// Radians the sun turns before the mist is lit again.
const RECHECK_ANGLE: f32 = 1e-3;

/// What a [`PoolSurface`] was worked out from.
#[derive(Clone, Copy, PartialEq)]
struct Source {
    heightmap: AssetId<Image>,
    texel_size: f32,
    min: f32,
    max: f32,
    /// The surround's heights, if there's one.
    surround: Option<AssetId<Image>>,
    pool: MistPool,
}

/// The pool's map for materials that fog themselves, as
/// [`FogShadowVolume`](crate::FogShadowVolume) is: bind [`image`](Self::image)
/// and pass it to `fog_functions.wesl`'s `fog_layers`. Always bindable; its
/// placeholder is never read, [`HeightFogParams`](crate::HeightFogParams)
/// saying whether the mist is pooled.
#[derive(Resource)]
pub struct MistPoolMap {
    /// Rgba16Float: the surface's world height, the mist's share, the sun on it.
    pub image: Handle<Image>,
    placeholder: Handle<Image>,
    surface: Option<Arc<PoolSurface>>,
    /// What `surface` is of, or will be once `making` is done.
    source: Option<Source>,
    sun: Option<PoolSun>,
    making: Option<Task<(PoolSurface, Image)>>,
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
            &[0; 8],
            TextureFormat::Rgba16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.sampler = linear_clamp();
        let placeholder = world.resource_mut::<Assets<Image>>().add(image);
        Self {
            image: placeholder.clone(),
            placeholder,
            surface: None,
            source: None,
            sun: None,
            making: None,
        }
    }
}

impl MistPoolMap {
    /// The pool, once there's a heightmap to make it from.
    pub fn surface(&self) -> Option<&PoolSurface> {
        self.surface.as_deref()
    }

    /// Whether the map is being made, or made again: until it's done, `image` and
    /// `surface` are the last there was.
    pub fn is_pending(&self) -> bool {
        self.making.is_some()
    }
}

/// Keeps [`MistPoolMap`] the pool of the fog and the terrain there are.
pub(crate) fn update_mist_pool(
    fog: Res<TerrainFog>,
    clipmaps: Query<(&Clipmap, Option<&ClipmapSurround>)>,
    mut image_events: MessageReader<AssetEvent<Image>>,
    mut images: ResMut<Assets<Image>>,
    mut map: ResMut<MistPoolMap>,
    mut edited: Local<bool>,
) {
    let heightmap = map.source.map(|source| source.heightmap);
    *edited |= image_events
        .read()
        .any(|event| heightmap.is_some_and(|heightmap| event.is_modified(heightmap)));

    let done = map
        .bypass_change_detection()
        .making
        .as_mut()
        .and_then(|making| block_on(poll_once(making)));
    if let Some((surface, image)) = done {
        map.making = None;
        map.image = images.add(image);
        map.surface = Some(Arc::new(surface));
    }
    let wanted = fog.0.pool.filter(|_| fog.0.density > 0.0).and_then(|pool| {
        let (clipmap, surround) = clipmaps.iter().next()?;
        if surround.is_some_and(|surround| surround.pending(clipmap)) {
            return None;
        }
        let country = surround.and_then(|surround| surround.country.as_ref());
        Some((
            clipmap,
            Source {
                heightmap: clipmap.heightmap.id(),
                texel_size: clipmap.texel_size,
                min: clipmap.min,
                max: clipmap.max,
                surround: surround
                    .filter(|_| country.is_some())
                    .map(|surround| surround.heights.id()),
                pool,
            },
            country,
        ))
    });
    let Some((clipmap, source, country)) = wanted else {
        if map.source.is_some() {
            map.source = None;
            map.sun = None;
            map.surface = None;
            map.making = None;
            map.image = map.placeholder.clone();
        }
        return;
    };
    let sun = PoolSun {
        to_sun: fog.0.sun_direction,
        extinction: fog.0.density * fog.0.extinction.y,
    };
    let settled = map.source == Some(source) && !*edited;
    let lit = map.sun.is_some_and(|last| {
        last.extinction == sun.extinction
            && last.to_sun.angle_between(sun.to_sun) < RECHECK_ANGLE
    });
    if settled && lit || map.making.is_some() {
        return;
    }
    let settled = map.surface.clone().filter(|_| settled);
    // The task's own: the asset can change under it.
    let heights = if settled.is_none() {
        let Some(image) = images.get(&clipmap.heightmap) else {
            return;
        };
        if Heightfield::new(image, source.texel_size, source.min, source.max).is_none() {
            return;
        }
        Some((image.clone(), country.cloned()))
    } else {
        None
    };
    let task = async move {
        let mut surface = match (heights, settled) {
            (Some((image, country)), _) => {
                let field = Heightfield::new(&image, source.texel_size, source.min, source.max)
                    .expect("checked before the task began");
                PoolSurface::new(&field, country.as_deref(), source.pool)
            }
            (None, Some(settled)) => (*settled).clone(),
            (None, None) => unreachable!("one or the other is there"),
        };
        surface.light(sun);
        let image = surface.image();
        (surface, image)
    };
    let map = map.bypass_change_detection();
    map.making = Some(AsyncComputeTaskPool::get_or_init(TaskPool::default).spawn(task));
    map.source = Some(source);
    map.sun = Some(sun);
    *edited = false;
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: usize = 512;

    /// 1024 m square, `height` over world XZ, between 0 and 400 m.
    fn terrain(height: impl Fn(Vec2) -> f32) -> Image {
        let data = (0..SIZE * SIZE)
            .flat_map(|i| {
                let at = (Vec2::new((i % SIZE) as f32, (i / SIZE) as f32) + 0.5) * 2.0 - 512.0;
                ((height(at) / 400.0 * 65535.0) as u16).to_le_bytes()
            })
            .collect();
        Image::new(
            Extent3d {
                width: SIZE as u32,
                height: SIZE as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::R16Unorm,
            RenderAssetUsages::MAIN_WORLD,
        )
    }

    fn pool(height: impl Fn(Vec2) -> f32, depth: f32) -> PoolSurface {
        let image = terrain(height);
        let field = Heightfield::new(&image, 2.0, 0.0, 400.0).unwrap();
        PoolSurface::new(&field, None, MistPool { depth })
    }

    /// Runs down to the south, 1 in 20, with walls of 1 in 2 past 60 m either side.
    fn valley(at: Vec2) -> f32 {
        100.0 - at.y * 0.05 + ((at.x.abs() - 60.0) * 0.5).max(0.0)
    }

    #[test]
    fn a_valley_fills_level_across_and_its_walls_run_dry() {
        let pool = pool(valley, 40.0);
        let falloff = std::f32::consts::LN_10 / 10.0;
        let floor = Vec2::new(0.0, 0.0);
        let deep = pool.at(floor).0 - valley(floor);
        assert!((15.0..80.0).contains(&deep), "{deep}");
        // Side to side the surface differs by its billows, not by the ground's rise.
        for x in [-100.0, -50.0, 50.0, 100.0] {
            let tilt = pool.at(Vec2::new(x, 0.0)).0 - pool.at(floor).0;
            assert!(tilt.abs() < 0.4 * deep, "{x}: {tilt} of {deep}");
        }
        for x in [-300.0, 300.0] {
            let at = Vec2::new(x, 0.0);
            assert!(pool.density(at, valley(at), falloff) < 0.05, "{x}");
        }
        // Down the valley it runs with the floor.
        assert!(pool.at(Vec2::new(0.0, 300.0)).0 < pool.at(Vec2::new(0.0, -300.0)).0 - 10.0);
    }

    /// The same whatever the numbers: no cell is left short of its neighbours' air.
    #[test]
    fn a_hollow_fills_and_the_rise_beside_it_does_not() {
        let hills = |at: Vec2| 200.0 + 60.0 * (at.x / 120.0).sin();
        let pool = pool(hills, 30.0);
        let hollow = Vec2::new(-120.0 * std::f32::consts::FRAC_PI_2, 0.0);
        let crest = -hollow;
        assert!(pool.at(hollow).0 > hills(hollow) + 10.0);
        assert!(pool.at(crest).0 < hills(crest) - 10.0);
    }

    #[test]
    fn deeper_mist_stands_higher() {
        let [thin, thick] = [15.0, 60.0].map(|depth| pool(valley, depth).at(Vec2::ZERO).0);
        assert!(thick > thin + 15.0, "{thin} {thick}");
    }

    #[test]
    fn there_is_no_mist_at_the_edge_or_past_it() {
        let pool = pool(|_| 100.0, 50.0);
        assert_eq!(pool.density(Vec2::new(0.0, 511.9), 0.0, 0.1), 0.0);
        assert_eq!(pool.density(Vec2::new(0.0, 600.0), 0.0, 0.1), 0.0);
        assert!(pool.density(Vec2::ZERO, 0.0, 0.1) > 0.5);
    }

    #[test]
    fn mist_overhead_is_the_depth_and_the_thin_top() {
        let pool = pool(valley, 60.0);
        let (surface, share) = pool.at(Vec2::ZERO);
        let over = |height: f32| pool.overhead(Vec2::ZERO, surface + height, 0.1);
        assert!((over(0.0) - share * 10.0).abs() < 1e-3);
        assert!((over(-40.0) - over(0.0) - share * 40.0).abs() < 1e-3);
        assert!(over(100.0) < 1e-2);
    }

    /// A low sun from the east crosses more of the mist than a high one, and the
    /// valley's own wall stops a lower one still.
    #[test]
    fn the_sun_fades_through_the_mist_and_stops_at_the_terrain() {
        let mut pool = pool(valley, 60.0);
        let middle = CELLS / 2 * CELLS + CELLS / 2;
        let mut lit = |height: f32| {
            pool.light(PoolSun {
                to_sun: Vec3::new(1.0, height, 0.0).normalize(),
                extinction: 0.01,
            });
            pool.lit[middle]
        };
        let (high, low) = (lit(2.0), lit(0.65));
        assert!(high > 0.8 && low < high && low > 0.3, "{high} {low}");
        assert!(lit(0.1) < 0.05);
        assert_eq!(lit(-0.1), 0.0);
    }

    /// A valley that comes in from the surround and leaves for it again: the mist
    /// runs through the heightmap's edge as though it weren't there.
    #[test]
    fn mist_carries_on_over_the_surround() {
        let image = terrain(valley);
        let field = Heightfield::new(&image, 2.0, 0.0, 400.0).unwrap();
        let country = Country::new(Vec2::splat(512.0), 3000.0, valley).unwrap();
        assert_eq!(country.reach, FURTHEST);
        let pool = PoolSurface::new(&field, Some(&country), MistPool { depth: 40.0 });
        for index in [0, 17, WIDE_CELLS * 100 + 3, WIDE_CELLS * 200 + 190] {
            let (cells, f) = pool.about(pool.position(index)).unwrap();
            let nearest = cells[(f.x > 0.5) as usize + 2 * (f.y > 0.5) as usize];
            assert_eq!(nearest, index, "{f}");
        }
        let over = |z: f32| pool.at(Vec2::new(0.0, z)).0 - valley(Vec2::new(0.0, z));
        for z in [-900.0, -520.0, -500.0, 500.0, 520.0, 900.0] {
            let deep = over(z);
            assert!((10.0..90.0).contains(&deep), "{z}: {deep}");
        }
        for z in [-512.0, 512.0] {
            assert!((over(z - 12.0) - over(z + 12.0)).abs() < 6.0, "{z}");
        }
        assert_eq!(pool.density(Vec2::new(0.0, 2100.0), 0.0, 0.1), 0.0);
    }

    /// Where the ground falls away past the edge the mist runs off it, rather than
    /// banking up as against a wall.
    #[test]
    fn a_valley_does_not_dam_at_the_edge() {
        let pool = pool(valley, 40.0);
        let over = |z: f32| pool.at(Vec2::new(0.0, z)).0 - valley(Vec2::new(0.0, z));
        assert!(over(490.0) < 1.5 * over(200.0), "{} {}", over(490.0), over(200.0));
    }

    #[test]
    fn half_floats_hold_heights() {
        assert_eq!(half_float(0.0), 0);
        assert_eq!(half_float(1.0), 0x3c00);
        assert_eq!(half_float(-2.0), 0xc000);
        assert_eq!(half_float(1312.0), 0x6520);
    }
}

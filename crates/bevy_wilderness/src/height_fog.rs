//! Height fog: analytic, applied per pixel in the terrain's shader and in any
//! material that imports `bevy_wilderness::fog_functions`, with no pass of its
//! own. It sits in the lit colour before tonemapping, so MSAA, tiled GPUs and
//! transparent materials all take it as they are. `HeightFog` is how it looks,
//! and [`InlineFog`](crate::InlineFog) publishes it for your own materials.

use bevy::{
    color::{Color, ColorToComponents},
    math::{Vec2, Vec3, Vec4},
    reflect::Reflect,
    render::render_resource::ShaderType,
};

/// The share of sunlight scattered evenly that goes any one way: 1 / 4π, as
/// `fog_functions.wesl`'s `EVEN_SHARE`.
const EVEN_SHARE: f32 = 0.079_577_47;

const EDGE_TEXELS: usize = EdgeLight::COLUMNS * EdgeLight::ROWS;

/// The sky about the horizon, for the end of the ground to fade into: whatever
/// the sky shows in a direction, the last of the ground there takes.
#[derive(ShaderType, Clone, Copy, PartialEq, Reflect, Debug)]
pub struct EdgeLight {
    /// Radiance in cd/m², a row for each height from [`DOWN`](Self::DOWN) under
    /// the horizon up, of a column for each turn from the sun. `w` is unused.
    sky: [Vec4; EDGE_TEXELS],
    /// Sine of the sky's horizon, under level for an eye high up.
    horizon: f32,
    /// Radians from +X toward +Z.
    sun_azimuth: f32,
}

// The table's layout matches `sky_at_edge` in `terrain.wesl`.
impl EdgeLight {
    /// Closest together toward the sun, where the sky changes fastest. The first
    /// lies opposite it.
    pub const COLUMNS: usize = 32;
    /// Closest together at the horizon, for the same reason. Two meet there, one
    /// from either side, so a sharp horizon stays sharp.
    pub const ROWS: usize = Self::ROWS_UNDER + 4;
    const ROWS_UNDER: usize = 8;
    /// Sines from the horizon to the lowest row and the highest.
    pub const DOWN: f32 = 0.22;
    pub const UP: f32 = 0.12;
    /// How far off the horizon the two rows that meet there are read.
    const BESIDE: f32 = 0.002;

    /// Read from `radiance_toward` a row's height and a world direction at it, for
    /// a sky whose horizon lies at sine `horizon`.
    pub fn read(
        horizon: f32,
        toward_sun: Vec3,
        radiance_toward: impl Fn(usize, Vec3) -> Vec3,
    ) -> Self {
        let sun_azimuth = toward_sun.z.atan2(toward_sun.x);
        let mut sky = [Vec4::ZERO; EDGE_TEXELS];
        for (i, texel) in sky.iter_mut().enumerate() {
            let across = (i % Self::COLUMNS) as f32 / (Self::COLUMNS / 2) as f32 - 1.0;
            let azimuth = sun_azimuth + across * across.abs() * std::f32::consts::PI;
            let y = (horizon + Self::rise(i / Self::COLUMNS)).clamp(-1.0, 1.0);
            let flat = (1.0 - y * y).sqrt();
            *texel = radiance_toward(
                i / Self::COLUMNS,
                Vec3::new(flat * azimuth.cos(), y, flat * azimuth.sin()),
            )
            .extend(0.0);
        }
        Self {
            sky,
            horizon,
            sun_azimuth,
        }
    }

    /// Sine from the horizon to `row`.
    pub fn rise(row: usize) -> f32 {
        let square = |k: usize, of: usize| (k as f32 / of as f32).powi(2);
        if row < Self::ROWS_UNDER {
            let last = Self::ROWS_UNDER - 1;
            -(Self::DOWN * square(last - row, last)).max(Self::BESIDE)
        } else {
            let above = Self::ROWS - Self::ROWS_UNDER - 1;
            (Self::UP * square(row - Self::ROWS_UNDER, above)).max(Self::BESIDE)
        }
    }

    /// What the end of the ground takes toward `direction`, as the shader reads
    /// it.
    pub fn toward(&self, direction: Vec3) -> Vec3 {
        let turn = direction.z.atan2(direction.x) - self.sun_azimuth;
        let turn = turn - std::f32::consts::TAU * (turn / std::f32::consts::TAU).round();
        let across = (1.0 + turn.signum() * (turn.abs() / std::f32::consts::PI).sqrt())
            * (Self::COLUMNS / 2) as f32;
        let rise = direction.y - self.horizon;
        let last = Self::ROWS_UNDER - 1;
        let (row, top) = if rise < 0.0 {
            (
                last as f32 * (1.0 - (-rise / Self::DOWN).min(1.0).sqrt()),
                last,
            )
        } else {
            let above = (Self::ROWS - Self::ROWS_UNDER - 1) as f32;
            (
                Self::ROWS_UNDER as f32 + above * (rise / Self::UP).min(1.0).sqrt(),
                Self::ROWS - 1,
            )
        };
        let at = |column: usize, row: usize| {
            self.sky[row.min(top) * Self::COLUMNS + column % Self::COLUMNS]
        };
        let (c, r) = (across as usize, row as usize);
        let along = |r: usize| at(c, r).lerp(at(c + 1, r), across.fract());
        along(r).lerp(along(r + 1), row.fract()).truncate()
    }
}

impl Default for EdgeLight {
    fn default() -> Self {
        Self {
            sky: [Vec4::ZERO; EDGE_TEXELS],
            horizon: 0.0,
            sun_azimuth: 0.0,
        }
    }
}

/// Height-fog parameters.
#[derive(Clone)]
pub struct HeightFog {
    /// The light the mist scatters toward the eye, linear, in cd/m² as the
    /// scene's lights are: the camera's exposure applies to it like anything
    /// else. The sun's even share of it, `sun_color / 4π`, is what `shadow`
    /// takes out where the terrain hides the sun.
    pub color: Color,
    /// Mist's density at `base_height`. 0 for none.
    pub density: f32,
    /// World-Y every layer is measured from; the mist isn't, with a `pool`.
    pub base_height: f32,
    /// 1/m: how fast density drops with altitude (bigger = a thinner layer that
    /// pools in deep valleys; smaller = mist climbs higher up the slopes).
    pub falloff: f32,
    /// Distance at which fog saturates; also the distance used for sky pixels.
    pub max_distance: f32,
    /// `density`'s share per channel. Equal shares fade distance toward
    /// `color` alone, as water droplets do; blue highest also lets it drift
    /// blue, as air does.
    pub extinction: Vec3,
    /// Metres from the eye with no fog in them.
    pub start: f32,
    /// The sunlight reaching the mist, lux. Light scatters mostly onward, so
    /// mist brightens toward the sun; `color` carries what it scatters evenly.
    /// Black for none.
    pub sun_color: Color,
    /// Unit, toward the sun.
    pub sun_direction: Vec3,
    /// Henyey-Greenstein's g: how much of that sunlight goes straight on, from
    /// 0, evenly, toward 1. Droplets sit around 0.8.
    pub sun_forward: f32,
    /// The light the haze, molecules and aerosols, scatters toward the eye in
    /// every direction, as `color`. With `haze_back` and `haze_glow` it should
    /// make the sky's horizon all the way round, so distant terrain fades into
    /// the sky behind it.
    pub haze_color: Color,
    /// The haze's sunlight past `haze_color` in a direction at cosine `c` from
    /// the sun: `haze_back·c² + haze_glow·HG(c, haze_glow_width) / (1/4π)`,
    /// per channel, Henyey-Greenstein's phase over its even share. The sun's,
    /// so the fog's shadow takes it out. Linear, cd/m².
    pub haze_back: Vec3,
    /// See `haze_back`.
    pub haze_glow: Vec3,
    /// See `haze_back`: per channel, 0 to below 1.
    pub haze_glow_width: Vec3,
    /// Molecules' density at `base_height`, a layer for distance at every
    /// altitude, which a `falloff` steep enough to pool in valleys can't give.
    /// They scatter close to evenly. 0 for none.
    pub molecule_density: f32,
    /// `molecule_density`'s share per channel, as `extinction`: blue highest
    /// lets distance drift blue, as air does.
    pub molecule_extinction: Vec3,
    /// 1/m, as `falloff`, for the molecules. 0 is even through the air.
    pub molecule_falloff: f32,
    /// Aerosols' density at `base_height`, every channel alike: a layer nearer
    /// the ground than the molecules'. 0 for none.
    pub aerosol_density: f32,
    /// 1/m, as `falloff`, for the aerosols.
    pub aerosol_falloff: f32,
    /// The sky's light about the horizon, which is what's behind the end of the
    /// ground. The haze's own won't do: it's the air's near the eye, and the
    /// sky down there is lit through all the air beyond. `None` keeps the haze's.
    pub edge: Option<EdgeLight>,
    /// The fog shadow volume's size ([`crate::FogShadowVolume`]): with one,
    /// mist in a shaded valley loses the sun it can't see, and a ridge between
    /// the eye and the sun cuts a dark shaft into the haze. `None` shades the
    /// fog as a whole on the CPU instead ([`seen_from`](Self::seen_from)): the
    /// sun's light in the haze and the mist's glow go when the eye is in shade, and the mist takes
    /// the colour of however much of it is, but a shaft across lit air doesn't
    /// show, nor one bank of mist lit beside another shaded.
    pub shadow: Option<crate::FogShadowSize>,
    /// Pools the mist in the terrain's gullies and leaves `base_height` to the
    /// haze: `density` is the pool's, even under its surface, and `falloff`
    /// thins it above. One level for the whole world drowns whatever lies
    /// under it, which a level with high and low ground can't avoid. Needs a
    /// clipmap whose heightmap is on the CPU; there's no mist until then, nor
    /// past the heightmap. Materials that fog themselves without
    /// [`MistPoolMap`](crate::MistPoolMap) get none.
    pub pool: Option<crate::MistPool>,
    /// Points along a sight line the pool is read at, its two ends and evenly
    /// between: a texture fetch each, per fogged pixel, and one more for the sun
    /// where the far end is in the mist. Each speaks for the pool it's in. Two find
    /// nearly all of the mist; more, what a sight line only brushes on its way. At
    /// least 2.
    pub pool_steps: u32,
}

impl HeightFog {
    pub(crate) fn edge_light(&self) -> EdgeLight {
        self.edge.unwrap_or_else(|| {
            let color = self.haze_color.to_linear().to_vec3();
            let g = self.haze_glow_width.clamp(Vec3::ZERO, Vec3::splat(0.99));
            EdgeLight::read(0.0, self.sun_direction, |_, toward| {
                // `haze_light` in fog_functions.wesl.
                let cos_sun = toward.dot(self.sun_direction);
                let glow = (Vec3::ONE - g * g) / (Vec3::ONE + g * g - 2.0 * g * cos_sun).powf(1.5);
                color + self.haze_back * cos_sun * cos_sun + self.haze_glow * glow
            })
        })
    }

    /// Whether any layer has density.
    pub fn is_on(&self) -> bool {
        self.density + self.molecule_density + self.aerosol_density > 0.0
    }

    /// The fog where the viewer sees `eye` of the sun and the mist around them
    /// `mist` of it ([`MistSunlight`](crate::MistSunlight)), for when there's no
    /// shadow volume to shade it point by point. The sun's glow is scaled by
    /// `eye`, and its even share of the mist's colour by `mist`, as the shader
    /// does for shaded fog. The colour doesn't follow `eye`: the sun lights the
    /// mist alike from every side, so that would shift the fog's colour in
    /// every direction as the viewer steps into shade, while the glow changes
    /// only toward the sun. Nor does the haze past the viewer's shade, which is
    /// most of it but in thick air. Pooled mist keeps all of its sun, which its
    /// map shades place by place.
    pub fn seen_from(&self, eye: crate::EyeSunlight, mist: f32) -> Self {
        let sun = self.sun_color.to_linear().to_vec3();
        let (mist, seen) = if self.pool.is_some() { (1.0, 1.0) } else { (mist, eye.share) };
        let color = (self.color.to_linear().to_vec3() - (1.0 - mist) * sun * EVEN_SHARE).max(Vec3::ZERO);
        let glow = sun * seen;
        let haze = self.molecule_density * self.molecule_extinction + Vec3::splat(self.aerosol_density);
        let past_shade = (-haze * eye.shade).exp();
        Self {
            color: Color::linear_rgb(color.x, color.y, color.z),
            sun_color: Color::linear_rgb(glow.x, glow.y, glow.z),
            haze_back: self.haze_back * past_shade.lerp(Vec3::ONE, eye.share),
            haze_glow: self.haze_glow * eye.share,
            ..self.clone()
        }
    }
}

impl Default for HeightFog {
    fn default() -> Self {
        Self {
            // Mist at `Exposure::SUNLIGHT`.
            color: Color::linear_rgb(19_700.0, 22_800.0, 27_500.0),
            density: 0.0008,
            base_height: 0.0,
            falloff: 0.0128,
            max_distance: 30000.0,
            extinction: Vec3::ONE,
            start: 0.0,
            sun_color: Color::BLACK,
            sun_direction: Vec3::Y,
            sun_forward: 0.8,
            haze_color: Color::linear_rgb(19_700.0, 22_800.0, 27_500.0),
            molecule_density: 0.0,
            molecule_extinction: Vec3::ONE,
            molecule_falloff: 0.0,
            aerosol_density: 0.0,
            aerosol_falloff: 0.0,
            edge: None,
            shadow: None,
            haze_back: Vec3::ZERO,
            haze_glow: Vec3::ZERO,
            haze_glow_width: Vec3::ZERO,
            pool: None,
            pool_steps: 4,
        }
    }
}

/// GPU form of [`HeightFog`], matching the WGSL `HeightFog`.
#[derive(ShaderType, Clone, PartialEq, Reflect, Debug, Default)]
pub struct HeightFogParams {
    color: Vec3,
    density: f32,
    extinction: Vec3,
    base_height: f32,
    sun_color: Vec3,
    falloff: f32,
    sun_direction: Vec3,
    max_distance: f32,
    haze_color: Vec3,
    molecule_density: f32,
    molecule_extinction: Vec3,
    molecule_falloff: f32,
    start: f32,
    sun_forward: f32,
    aerosol_density: f32,
    aerosol_falloff: f32,
    shadowed: u32,
    haze_back: Vec3,
    haze_glow: Vec3,
    haze_glow_width: Vec3,
    pool_inv_size: Vec2,
    pool_steps: u32,
    pool_reach: f32,
}

impl HeightFogParams {
    /// `fog` with its mist pooled over `pool`, if it asks for one: without the
    /// map there's no mist at all.
    pub fn pooled(fog: &HeightFog, pool: Option<&crate::PoolSurface>) -> Self {
        let mut params = Self::from(fog);
        if fog.pool.is_some() {
            match pool {
                Some(pool) => {
                    params.pool_inv_size = pool.inv_size();
                    params.pool_reach = pool.reach();
                }
                None => params.density = 0.0,
            }
        }
        params
    }

    /// Whether the terrain's shadow in the fog is read from
    /// [`FogShadowVolume`](crate::FogShadowVolume).
    pub fn is_shadowed(&self) -> bool {
        self.shadowed != 0
    }

    /// Points a sight line reads the pooled mist at, `None` with it unpooled.
    pub fn pool_steps(&self) -> Option<u32> {
        self.is_pooled().then_some(self.pool_steps)
    }

    /// Whether the mist is pooled: [`MistPoolMap`](crate::MistPoolMap) is read.
    pub fn is_pooled(&self) -> bool {
        self.pool_inv_size.x > 0.0
    }
}

impl HeightFogParams {
    /// Disabled fog (density 0) — the terrain shader skips the effect entirely.
    pub fn disabled() -> Self {
        Self {
            color: Vec3::ZERO,
            density: 0.0,
            extinction: Vec3::ONE,
            base_height: 0.0,
            sun_color: Vec3::ZERO,
            falloff: 0.0,
            sun_direction: Vec3::Y,
            max_distance: 1.0,
            haze_color: Vec3::ZERO,
            molecule_density: 0.0,
            molecule_extinction: Vec3::ONE,
            molecule_falloff: 0.0,
            start: 0.0,
            sun_forward: 0.0,
            aerosol_density: 0.0,
            aerosol_falloff: 0.0,
            shadowed: 0,
            haze_back: Vec3::ZERO,
            haze_glow: Vec3::ZERO,
            haze_glow_width: Vec3::ZERO,
            pool_inv_size: Vec2::ZERO,
            pool_steps: 0,
            pool_reach: 1.0,
        }
    }
}

/// Unpooled: [`HeightFogParams::pooled`] takes the pool's map.
impl From<&HeightFog> for HeightFogParams {
    fn from(fog: &HeightFog) -> Self {
        Self {
            color: fog.color.to_linear().to_vec3(),
            density: fog.density,
            extinction: fog.extinction,
            base_height: fog.base_height,
            sun_color: fog.sun_color.to_linear().to_vec3(),
            falloff: fog.falloff,
            sun_direction: fog.sun_direction,
            max_distance: fog.max_distance,
            haze_color: fog.haze_color.to_linear().to_vec3(),
            molecule_density: fog.molecule_density,
            molecule_extinction: fog.molecule_extinction,
            molecule_falloff: fog.molecule_falloff,
            start: fog.start,
            sun_forward: fog.sun_forward,
            aerosol_density: fog.aerosol_density,
            aerosol_falloff: fog.aerosol_falloff,
            shadowed: fog.shadow.is_some() as u32,
            haze_back: fog.haze_back,
            haze_glow: fog.haze_glow,
            // Below 1, where the glow's peak would be infinite.
            haze_glow_width: fog.haze_glow_width.clamp(Vec3::ZERO, Vec3::splat(0.99)),
            pool_inv_size: Vec2::ZERO,
            pool_steps: fog.pool_steps.clamp(2, 16),
            pool_reach: 1.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sunrise seen from high up: a glow round the sun that widens as it
    /// fades, over a horizon the ground under it cuts off sharply. The table
    /// gives back each direction's light.
    #[test]
    fn the_edge_takes_the_sky_behind_it() {
        let sun = Vec3::new(-0.6, -0.03, 0.8).normalize();
        let horizon = -0.037;
        let sky = |toward: Vec3| {
            let glow = 2000.0 * (-toward.angle_between(sun) * 6.0).exp();
            let down = ((horizon - toward.y) * 5.0).max(0.0);
            let ground = if toward.y < horizon { 0.5 } else { 1.0 };
            (Vec3::new(400.0, 500.0, 700.0) + Vec3::new(1.0, 0.7, 0.4) * glow)
                * ground
                * (1.0 - down).max(0.2)
        };
        let edge = EdgeLight::read(horizon, sun, |_, toward| sky(toward));
        for degrees in [
            0.0f32, 1.0, 4.0, 9.0, 20.0, 45.0, 90.0, 179.0, 181.0, 300.0, 355.0,
        ] {
            for y in [-0.2, -0.12, -0.06, -0.045, -0.04, -0.034, -0.02, 0.03] {
                let azimuth = sun.z.atan2(sun.x) + degrees.to_radians();
                let flat = f32::sqrt(1.0 - y * y);
                let toward = Vec3::new(flat * azimuth.cos(), y, flat * azimuth.sin());
                let (want, got) = (sky(toward), edge.toward(toward));
                let off = ((got - want) / want).abs().max_element();
                assert!(
                    off < 0.06,
                    "{degrees} degrees round at {y}: {got} for {want}"
                );
            }
        }
    }

    /// With no sky read, the edge is the haze's own light.
    #[test]
    fn without_a_sky_the_edge_is_the_haze() {
        let fog = HeightFog {
            haze_color: Color::linear_rgb(300.0, 400.0, 500.0),
            ..Default::default()
        };
        let got = fog.edge_light().toward(Vec3::new(0.7, -0.05, 0.7));
        assert!(
            (got - Vec3::new(300.0, 400.0, 500.0)).abs().max_element() < 0.01,
            "{got}"
        );
    }
}

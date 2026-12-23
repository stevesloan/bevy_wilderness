//! How much of the sun the viewer sees past the terrain: the fog's sun share
//! where there's no fog shadow volume ([`HeightFog::shadow`] `None`).
//!
//! Without the volume the fog shader takes all of the fog as sunlit. Scaling
//! the fog's glow toward the sun by the viewer's own share on the CPU instead
//! ([`HeightFog::seen_from`]) costs the GPU nothing: an eye in a ridge's shade
//! looking toward a sun it can't see sees no glowing haze in front of the
//! ridge. The haze's even light past that shade stays lit, so far ground
//! doesn't darken as the viewer steps into it. What it can't show is shade the
//! eye isn't in: a shaded valley seen from the sun keeps its glow.
//!
//! [`HeightFog::shadow`]: crate::HeightFog::shadow
//! [`HeightFog::seen_from`]: crate::HeightFog::seen_from

use bevy::prelude::*;

use crate::heightfield::Heightfield;
use crate::{Clipmap, FogShadowViewer, TerrainFog};

/// The sun's angular radius, radians: its shadow's edge is this soft.
const SUN_RADIUS: f32 = 0.00465;
/// Metres toward the sun the terrain is searched for what hides it.
const REACH: f32 = 20_000.0;
/// Each step is this share of the distance so far, at least a texel: near
/// ground is searched finely and far ridges, which subtend less, coarsely.
const STEP_GROWTH: f32 = 0.01;
/// Metres the viewer moves, or radians the sun turns, before looking again.
const RECHECK: f32 = 0.05;
const RECHECK_ANGLE: f32 = 1e-4;
/// The sunlight moves in steps this size, too small to see: every change is
/// written to every fogged material.
const STEP: f32 = 1.0 / 64.0;
/// The shade's length moves in steps of this share of it: what the fog takes
/// from it, `exp(-haze * shade)`, then moves by about [`STEP`] at most, however
/// thick the haze.
const SHADE_STEP: f32 = 0.04;
/// The least step of the shade's length, metres.
const MIN_SHADE_STEP: f32 = 1.0;

/// The sun the viewer sees past the terrain. All of it without a CPU-side
/// heightmap or a sun.
#[derive(Resource, Clone, Copy, PartialEq, Debug)]
pub struct EyeSunlight {
    /// The share of the sun's disc, 0..1.
    pub share: f32,
    /// How long the shadow the viewer stands in is, metres: from the ground
    /// that casts it to its end. 0 in full sun.
    pub shade: f32,
}

impl Default for EyeSunlight {
    fn default() -> Self {
        Self { share: 1.0, shade: 0.0 }
    }
}

impl EyeSunlight {
    /// Whether it differs from what's `shown` by enough to see. Full sun and
    /// none are always shown as they are.
    fn shows_against(self, shown: Self) -> bool {
        let whole = self.share == 0.0 || self.share == 1.0;
        (whole && self.share != shown.share)
            || (self.share - shown.share).abs() >= STEP
            || (self.shade - shown.shade).abs() >= (shown.shade * SHADE_STEP).max(MIN_SHADE_STEP)
    }
}

/// No sun, and no end to the shade.
const NIGHT: EyeSunlight = EyeSunlight {
    share: 0.0,
    shade: f32::MAX,
};

/// Where and toward what the last look was taken.
#[derive(Default)]
pub(crate) struct LastLook(Option<(Vec3, Vec3)>);

#[allow(clippy::too_many_arguments)]
pub(crate) fn update_eye_sunlight(
    fog: Res<TerrainFog>,
    clipmaps: Query<&Clipmap>,
    images: Res<Assets<Image>>,
    suns: Query<&GlobalTransform, With<DirectionalLight>>,
    viewers: Query<&GlobalTransform, With<FogShadowViewer>>,
    cameras: Query<(&GlobalTransform, &Camera), With<Camera3d>>,
    mut last: Local<LastLook>,
    mut eye: ResMut<EyeSunlight>,
) {
    if fog.0.shadow.is_some() {
        // Looked at afresh once the volume is gone, wherever the viewer is.
        last.0 = None;
        return;
    }
    let viewer = viewers.iter().next().or_else(|| {
        cameras
            .iter()
            .filter(|(_, camera)| camera.is_active)
            .max_by_key(|(_, camera)| camera.order)
            .map(|(transform, _)| transform)
    });
    let (Some(viewer), Some(sun)) = (viewer, suns.iter().next()) else {
        return;
    };
    let (at, to_sun) = (viewer.translation(), sun.back().as_vec3());
    if let Some((was_at, was_to_sun)) = last.0
        && at.distance(was_at) < RECHECK
        && to_sun.angle_between(was_to_sun) < RECHECK_ANGLE
    {
        return;
    }
    let field = clipmaps.iter().next().and_then(|clipmap| {
        Heightfield::new(
            images.get(&clipmap.heightmap)?,
            clipmap.texel_size,
            clipmap.min,
            clipmap.max,
        )
        .map(|field| (field, clipmap.texel_size))
    });
    let Some((field, texel)) = field else {
        eye.set_if_neq(EyeSunlight::default());
        return;
    };
    last.0 = Some((at, to_sun));
    let seen = sunlight(&field, texel, at, to_sun);
    if seen.shows_against(*eye) {
        *eye = seen;
    }
}

/// The share of the sun's disc seen from `eye` toward `to_sun` (unit) over
/// `field`: how far the sun stands above the highest ground in its direction,
/// across its disc's width. A flat world, as the shadow field is.
fn sunlight(field: &Heightfield, texel: f32, eye: Vec3, to_sun: Vec3) -> EyeSunlight {
    let across = Vec2::new(to_sun.x, to_sun.z);
    let flat = across.length();
    if flat < 1e-4 {
        return if to_sun.y > 0.0 { EyeSunlight::default() } else { NIGHT };
    }
    let direction = across / flat;
    let sun = to_sun.y.atan2(flat);
    if sun < -SUN_RADIUS {
        return NIGHT;
    }
    let mut horizon = f32::NEG_INFINITY;
    let mut shade = 0.0f32;
    let mut distance = texel.max(0.1);
    while distance < REACH {
        let point = eye.xz() + direction * distance;
        if !field.contains(Vec3::new(point.x, 0.0, point.y)) {
            break;
        }
        let above = field.height(point) - eye.y;
        let angle = above.atan2(distance);
        horizon = horizon.max(angle);
        // How far its shadow falls over level ground, by how much of the sun it
        // hides, so the shade doesn't jump where another ridge's begins.
        let hides = (0.5 + 0.5 * (angle - sun) / SUN_RADIUS).clamp(0.0, 1.0);
        shade = shade.max(hides * above / sun.max(SUN_RADIUS).tan());
        distance += (distance * STEP_GROWTH).max(texel);
    }
    let edge = ((sun - horizon) / SUN_RADIUS).clamp(-1.0, 1.0);
    // The disc's area above the horizon, taken as a ramp: soft as the eye
    // crosses the shadow's edge, which is all it's for.
    let share = 0.5 + 0.5 * edge;
    EyeSunlight {
        share,
        shade: if share < 1.0 { shade.min(REACH) } else { 0.0 },
    }
}

#[cfg(test)]
mod tests {
    use bevy::asset::RenderAssetUsages;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

    use super::*;

    /// 64 m square at 1 m a texel: flat at 0 but for a 20 m wall along x = 10.
    fn walled() -> Image {
        const N: usize = 64;
        let mut data = Vec::with_capacity(N * N * 2);
        for _y in 0..N {
            for x in 0..N {
                let height = if x == 42 { 20.0 / 100.0 } else { 0.0 };
                data.extend_from_slice(&((height * 65535.0) as u16).to_le_bytes());
            }
        }
        Image::new(
            Extent3d {
                width: N as u32,
                height: N as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::R16Unorm,
            RenderAssetUsages::MAIN_WORLD,
        )
    }

    #[test]
    fn a_wall_between_the_eye_and_a_low_sun_hides_it() {
        let image = walled();
        let field = Heightfield::new(&image, 1.0, 0.0, 100.0).unwrap();
        let eye = Vec3::new(0.0, 2.0, 0.0);
        let low_east = Vec3::new(1.0, 0.2, 0.0).normalize();
        let low_west = Vec3::new(-1.0, 0.2, 0.0).normalize();
        let high_east = Vec3::new(1.0, 5.0, 0.0).normalize();
        assert_eq!(sunlight(&field, 1.0, eye, low_east).share, 0.0);
        assert_eq!(sunlight(&field, 1.0, eye, low_west), EyeSunlight::default());
        assert_eq!(sunlight(&field, 1.0, eye, high_east), EyeSunlight::default());
    }

    #[test]
    fn the_shade_is_as_long_as_the_wall_casts_it() {
        let image = walled();
        let field = Heightfield::new(&image, 1.0, 0.0, 100.0).unwrap();
        let eye = Vec3::new(0.0, 2.0, 0.0);
        let shade = |rise: f32| sunlight(&field, 1.0, eye, Vec3::new(1.0, rise, 0.0).normalize()).shade;
        // The wall stands 18 m over the eye.
        assert!((shade(0.2) - 90.0).abs() < 1.0, "{}", shade(0.2));
        assert!(shade(0.1) > shade(0.2));
    }

    #[test]
    fn moving_in_shade_shows_only_now_and_then() {
        let image = walled();
        let field = Heightfield::new(&image, 1.0, 0.0, 100.0).unwrap();
        let to_sun = Vec3::new(1.0, 0.2, 0.0).normalize();
        let mut shown = EyeSunlight::default();
        let mut changes = 0;
        // Down 5 m, a centimetre at a time: 25 m of shade.
        for step in 0..500 {
            let seen = sunlight(&field, 1.0, Vec3::new(0.0, 7.0 - step as f32 * 0.01, 0.0), to_sun);
            if seen.shows_against(shown) {
                shown = seen;
                changes += 1;
            }
            assert!((seen.shade - shown.shade).abs() < 4.0, "{seen:?} shown as {shown:?}");
        }
        assert!((2..20).contains(&changes), "{changes} changes");
    }

    #[test]
    fn leaving_the_shade_leaves_none_of_it() {
        let nearly = EyeSunlight { share: 0.995, shade: 0.5 };
        assert!(EyeSunlight::default().shows_against(nearly));
        assert!(!EyeSunlight::default().shows_against(EyeSunlight::default()));
        assert!(!NIGHT.shows_against(NIGHT));
    }

    #[test]
    fn night_has_no_sun() {
        let image = walled();
        let field = Heightfield::new(&image, 1.0, 0.0, 100.0).unwrap();
        assert_eq!(
            sunlight(&field, 1.0, Vec3::Y, Vec3::new(1.0, -0.2, 0.0).normalize()),
            NIGHT
        );
    }

    #[test]
    fn the_edge_is_soft() {
        let image = walled();
        let field = Heightfield::new(&image, 1.0, 0.0, 100.0).unwrap();
        let eye = Vec3::new(0.0, 2.0, 0.0);
        // The wall's top, 10 m off and 18 m above the eye, seen through the
        // bilinear filter between texels 41 and 42.
        let grazing = ((field.height(Vec2::new(10.0, 0.0)) - eye.y).atan2(10.0)).tan();
        let to_sun = Vec3::new(1.0, grazing, 0.0).normalize();
        let share = sunlight(&field, 1.0, eye, to_sun).share;
        assert!(share > 0.0 && share < 1.0, "{share}");
    }
}

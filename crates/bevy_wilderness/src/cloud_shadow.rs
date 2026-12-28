//! The shade of clouds on the ground: which parts of the country the sun
//! reaches through them.
//!
//! The clouds are the app's, and so is the map: the share of the sun that
//! reaches a plane, however it was worked out. The clipmap reads it as it bakes
//! its sun shadow field and composites its surface, so shading by it costs
//! nothing per frame: the terrain and every mesh that shades itself by the field
//! ([`TerrainSunShadow`](crate::TerrainSunShadow)) take it with the terrain's
//! own shadow, in the same fetch.
//!
//! So the shade stands still. A map that changes needs a re-bake.

use bevy::{prelude::*, render::render_resource::ShaderType};

/// On the clipmap entity: what the clouds let through of the sun. The directional
/// light is then the sun as it would be with no cloud before it.
///
/// Insert it with the `Clipmap`; the bake waits for the map. On a clipmap that
/// has baked, follow it with `RebakeRequested` (`editing` feature).
#[derive(Component, Clone, Debug, PartialEq)]
pub struct CloudShadow {
    /// Red: the share of the sun reaching the plane `y = 0`, linear, over a square
    /// centred on the world's origin. Rows run from -Z to +Z.
    pub map: Handle<Image>,
    /// Metres a side.
    pub size: f32,
    /// Toward the sun the map was made for: ground above or below the plane reads
    /// it where the ray through that ground crosses it.
    pub to_sun: Vec3,
    /// The share past the map's edge: its average is least noticed.
    pub beyond: f32,
}

impl CloudShadow {
    /// The share of the sun let through to `at`; the average until the map has
    /// loaded. Matches `cloud_share` in `cloud_shadow.wesl`.
    pub fn share_at(&self, images: &Assets<Image>, at: Vec3) -> f32 {
        let params = CloudShadowParams::of(Some(self));
        let on_map = (at.xz() - params.slant * at.y) * params.inv_size;
        let inside = 0.5 - on_map.abs().max_element();
        let Some(map) = images.get(&self.map).filter(|_| inside > 0.0) else {
            return self.beyond;
        };
        let size = map.size();
        let texel = ((on_map + 0.5) * size.as_vec2()).as_uvec2().min(size - 1);
        let share = map
            .get_color_at(texel.x, texel.y)
            .map_or(self.beyond, |color| color.to_linear().red);
        let given = (inside / RIM).min(1.0);
        self.beyond.lerp(share, given * given * (3.0 - 2.0 * given))
    }
}

/// How near the map's rim, as a share of its width, it gives way to [`CloudShadow::beyond`].
const RIM: f32 = 0.05;
/// The sine of the lowest sun the map is slanted by. Under a lower one the shade
/// of a hilltop falls further off than the map reaches.
const LOWEST_SUN: f32 = 0.02;

/// GPU form of [`CloudShadow`], matching the WESL struct of that name. The default
/// lets all of the sun through.
#[derive(ShaderType, Reflect, Clone, Copy, Debug, PartialEq)]
pub(crate) struct CloudShadowParams {
    slant: Vec2,
    inv_size: f32,
    pub(crate) beyond: f32,
}

impl Default for CloudShadowParams {
    fn default() -> Self {
        Self {
            slant: Vec2::ZERO,
            inv_size: 0.0,
            beyond: 1.0,
        }
    }
}

impl CloudShadowParams {
    pub(crate) fn of(clouds: Option<&CloudShadow>) -> Self {
        let Some(clouds) = clouds else {
            return Self::default();
        };
        let to_sun = clouds.to_sun.normalize_or(Vec3::Y);
        Self {
            slant: to_sun.xz() / to_sun.y.max(LOWEST_SUN),
            inv_size: 1.0 / clouds.size.max(1.0),
            beyond: clouds.beyond,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clouds(to_sun: Vec3) -> CloudShadow {
        CloudShadow {
            map: default(),
            size: 1000.0,
            to_sun,
            beyond: 0.25,
        }
    }

    /// Ground a kilometre up under a sun at 45° has the shade the plane has a
    /// kilometre back along the light.
    #[test]
    fn high_ground_reads_the_plane_down_the_ray() {
        let params = CloudShadowParams::of(Some(&clouds(Vec3::new(1.0, 1.0, 0.0))));
        assert!(params.slant.distance(Vec2::X) < 1e-6, "{params:?}");
        assert_eq!((params.inv_size, params.beyond), (1e-3, 0.25));
    }

    #[test]
    fn a_setting_sun_keeps_a_finite_slant() {
        let params = CloudShadowParams::of(Some(&clouds(Vec3::new(1.0, -0.1, 0.0))));
        assert!(params.slant.is_finite() && params.slant.length() <= 1.0 / LOWEST_SUN);
    }

    /// Sun on the eastern half alone.
    #[test]
    fn a_point_in_the_air_has_the_shade_under_it_along_the_ray() {
        use bevy::{
            asset::RenderAssetUsages,
            render::render_resource::{Extent3d, TextureDimension, TextureFormat},
        };
        let mut images = Assets::<Image>::default();
        let map = images.add(Image::new(
            Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            vec![0, 255],
            TextureFormat::R8Unorm,
            RenderAssetUsages::MAIN_WORLD,
        ));
        let clouds = CloudShadow {
            map,
            ..clouds(Vec3::new(1.0, 1.0, 0.0))
        };
        let share = |x, y| clouds.share_at(&images, Vec3::new(x, y, 0.0));
        assert_eq!((share(100.0, 0.0), share(-100.0, 0.0)), (1.0, 0.0));
        assert_eq!(share(100.0, 200.0), 0.0);
        assert_eq!(share(5000.0, 0.0), 0.25);
        assert_eq!(clouds.share_at(&Assets::default(), Vec3::ZERO), 0.25);
    }

    #[test]
    fn no_clouds_let_all_of_the_sun_through() {
        assert_eq!(CloudShadowParams::of(None).beyond, 1.0);
    }
}

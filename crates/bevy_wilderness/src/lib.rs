use bevy::{asset::embedded_asset, pbr::ExtendedMaterial, prelude::*, shader::load_shader_library};

mod baked_light;
mod clipmap;
mod cloud_shadow;
#[cfg(feature = "dev-controls")]
mod dev_controls;
mod eye_sun;
mod fog_shadow;
mod height_fog;
mod height_mips;
mod heightfield;
mod mist_pool;
mod mist_sun;
mod holes;
mod material;
mod mesh;
mod quality;
mod rvt;
mod sun_shadow;
mod texture;
mod vt;
mod vt_render;

pub use baked_light::{BakedLightRegion, MAX_BAKED_LIGHT_REGIONS, TerrainBakedLight};
pub use clipmap::{
    AwayFromCamera, CavityRule, Clipmap, ClipmapReady, DetailConfig, HeightRule, MaskRule, MaskTint, MAX_TERRAIN_LAYERS, SlopeRule, SurroundLayer, TerrainLayer, TerrainMasks, TerrainSurround, TileHeights, MAX_SURROUND_LAYERS, join_surround_heights,
};
#[cfg(feature = "editing")]
pub use clipmap::{ClipmapStamp, RebakeRequested, ReplaceSurroundSun};
pub use cloud_shadow::CloudShadow;
pub use fog_shadow::{FogShadowSize, FogShadowViewer, FogShadowVolume};
pub use eye_sun::EyeSunlight;
pub use height_fog::{EdgeLight, HeightFog, HeightFogParams};
pub use height_mips::TerrainHeightMips;
pub use holes::{HoleShape, MAX_HOLES};
/// Public under `editing` so editor crates reuse the world↔texel + bilinear math
/// that must stay in sync with the shaders (docs/architecture.md).
#[cfg(feature = "editing")]
pub use heightfield::Heightfield;
pub use mist_pool::{MistPool, MistPoolMap, PoolSurface};
pub use mist_sun::MistSunlight;
pub use quality::{InlineFog, TerrainDebugView, TerrainFog, TerrainQuality, TerrainShading};
pub use sun_shadow::{SunShadowParams, TerrainSunShadow};
pub use texture::{build_terrain_array, load_terrain_array};

use clipmap::{init_clipmaps, init_grids, retag_png_heightmaps, update_grids};
use material::GridMaterial;
use rvt::{BakeCheckMaterial, BakeMaterial, drive_rvt_bake, init_rvt, warn_late_quality, warn_unbaked_terrain};

pub struct ClipmapPlugin;

impl Plugin for ClipmapPlugin {
    fn build(&self, app: &mut App) {
        // Imported by terrain.wesl and by any material of yours.
        load_shader_library!(app, "fog_functions.wesl");
        // Sampling for the baked sun shadow-ceiling field, imported by game
        // materials that want terrain shadow on their own meshes.
        load_shader_library!(app, "sun_shadow.wesl");
        // The surround's reads, shared by the terrain, composite and bake.
        load_shader_library!(app, "surround.wesl");
        load_shader_library!(app, "cloud_shadow.wesl");
        embedded_asset!(app, "terrain.wesl");
        embedded_asset!(app, "bake.wesl");
        embedded_asset!(app, "bake_check.wesl");
        embedded_asset!(app, "vt_composite.wesl");
        embedded_asset!(app, "fog_shadow_volume.wesl");

        app.add_plugins(MaterialPlugin::<
            ExtendedMaterial<StandardMaterial, GridMaterial>,
        >::default())
            .add_plugins(MaterialPlugin::<BakeMaterial>::default())
            .add_plugins(MaterialPlugin::<BakeCheckMaterial>::default())
            .add_plugins(vt_render::VtRenderPlugin)
            .add_plugins(fog_shadow::FogShadowPlugin)
            .init_resource::<TerrainFog>()
            .init_resource::<MistPoolMap>()
            .init_resource::<TerrainQuality>()
            .init_resource::<InlineFog>()
            .init_resource::<EyeSunlight>()
            .init_resource::<MistSunlight>()
            .init_resource::<TerrainDebugView>()
            .init_resource::<TerrainShading>()
            .init_resource::<TerrainHeightMips>()
            .add_observer(vt::cancel_removed_clipmap)
            .add_systems(
                PreUpdate,
                (
                    // PNG heightmaps arrive tagged R16Uint; retag before
                    // anything reads the image (see the system's docs).
                    // ⚠️ Must run *after* bevy applies freshly loaded assets
                    // (`handle_internal_asset_events`, which is
                    // `ambiguous_with_all`) — without the explicit ordering
                    // the load-frame image can slip past the retag and reach
                    // consumers still tagged Uint.
                    retag_png_heightmaps
                        .after(bevy::asset::AssetTrackingSystems)
                        .before(init_clipmaps),
                    init_clipmaps,
                    init_grids,
                ),
            )
            .add_systems(
                Update,
                (
                    mist_pool::update_mist_pool,
                    clipmap::sync_mist_pool.after(mist_pool::update_mist_pool),
                ),
            )
            .add_systems(
                Update,
                (
                    update_grids,
                    clipmap::sync_rings_at,
                    clipmap::assemble_surround.before(init_rvt).before(vt::update_vt),
                    height_mips::sync_height_source,
                    clipmap::sync_holes,
                    clipmap::sync_detail,
                    clipmap::sync_sun_shadow_params,
                    clipmap::sync_baked_light,
                    clipmap::sync_fog_shadow_volume,
                    init_rvt,
                    drive_rvt_bake,
                    // After `drive_rvt_bake` and before `mark_clipmap_ready`, so a
                    // rebake's re-armed flags are seen in the frame they change.
                    vt::update_vt.after(drive_rvt_bake),
                    vt::mark_clipmap_ready.after(vt::update_vt),
                    quality::apply_terrain_fog
                        .after(mist_pool::update_mist_pool)
                        .after(eye_sun::update_eye_sunlight)
                        .after(mist_sun::update_mist_sunlight),
                    eye_sun::update_eye_sunlight,
                    mist_sun::update_mist_sunlight,
                    quality::apply_terrain_debug_view,
                    quality::apply_terrain_shading,
                    warn_unbaked_terrain,
                    warn_late_quality,
                ),
            );

        // Editable-terrain API (docs/architecture.md): consume RebakeRequested before
        // init_rvt so a re-armed bake re-spawns its cameras the same frame.
        #[cfg(feature = "editing")]
        app.init_resource::<clipmap::ClayShadowState>().add_systems(
            Update,
            (
                rvt::process_rebake_requests.before(init_rvt),
                clipmap::replace_surround_sun
                    .after(clipmap::assemble_surround)
                    .before(vt::update_vt),
                clipmap::sync_editable_materials,
                clipmap::sync_clay_flag,
                clipmap::sync_clay_shadows,
                clipmap::sync_stamp_preview,
            ),
        );

        // Demo debug-view keybind (V). Off by default so the library ships no
        // input systems; enable `dev-controls`.
        #[cfg(feature = "dev-controls")]
        app.add_systems(Update, (dev_controls::debug_cycle_view, vt::log_vt_stats));
    }
}

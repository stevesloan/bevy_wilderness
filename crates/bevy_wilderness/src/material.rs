use bevy::{
    asset::{embedded_path, AssetPath},
    pbr::MaterialExtension,
    prelude::*,
    render::render_resource::{AsBindGroup, ShaderType},
    shader::ShaderRef,
};

use crate::height_fog::HeightFogParams;
use crate::holes::HoleBuffer;

/// Pipeline-specializing state. Each keys a separate pipeline so the shader
/// compiles only the paths in use: on a tiled mobile GPU a fragment shader's
/// size costs every pixel, even ones that branch around the unused code.
/// `holes` drops the vertex shape loop; `editor`, the stamp preview and paint
/// overlay; `clay`, the clay display mode. `vertex_fog` moves the fog out of the
/// fragment shader, and `pooled_mist` says which kind it hands over.
#[repr(C)]
#[derive(Eq, PartialEq, Hash, Copy, Clone)]
pub(crate) struct GridMaterialKey {
    wireframe: bool,
    holes: bool,
    simple: bool,
    flat: bool,
    editor: bool,
    clay: bool,
    vertex_fog: bool,
    pooled_mist: bool,
}

impl From<&GridMaterial> for GridMaterialKey {
    fn from(material: &GridMaterial) -> Self {
        Self {
            wireframe: material.flags & 1 != 0,
            holes: material.dev.hole_count > 0,
            simple: material.simple_shading,
            flat: material.dev.debug_view == 3,
            #[cfg(feature = "editing")]
            editor: material.editor,
            #[cfg(not(feature = "editing"))]
            editor: false,
            clay: material.flags & (1 << 4) != 0,
            vertex_fog: material.fogs_by_vertex(),
            pooled_mist: material.fog.is_pooled(),
        }
    }
}

/// Dev/experiment + editing scalars packed into one uniform so `GridMaterial`
/// stays under the bind-group ceiling (see its banner — the ceiling is uniform
/// binding *slots*, so growing this struct is the sanctioned way to pass new
/// scalars). `debug_view` cycles the channel isolation (V key);
/// `sun_shadow` is the shadow field's parameters, for the ground's own sun
/// shadow. The `stamp_*` fields are the stamp preview's transform, read
/// by the vertex shader while flags bit5 is set; zeroed and ignored
/// otherwise.
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub(crate) struct DevParams {
    /// Kept equal to the clipmap's [`TerrainSunShadow`](crate::TerrainSunShadow)
    /// params by `sync_sun_shadow_params`. First: a struct member of a uniform
    /// must sit at a 16-byte offset.
    pub(crate) sun_shadow: crate::SunShadowParams,
    /// The clipmap's [`TerrainBakedLight`](crate::TerrainBakedLight), if any;
    /// kept current by `sync_baked_light`.
    pub(crate) baked: crate::baked_light::BakedLightParams,
    /// Debug channel isolation: 0 lit, 1 cavity, 2 sun visibility.
    pub(crate) debug_view: u32,
    /// Stamp preview center, world XZ meters.
    pub(crate) stamp_center: Vec2,
    /// Stamp preview half extents, world meters (X = width/2, Y = depth/2).
    pub(crate) stamp_half_size: Vec2,
    /// Stamp preview rotation about +Y, radians.
    pub(crate) stamp_rotation: f32,
    /// Stamp preview height contribution at full-white texels, meters
    /// (signed: negative carves).
    pub(crate) stamp_strength: f32,
    /// Terrain holes, packed — see `holes.rs`. Read by the vertex shader only
    /// when `hole_count > 0` (which also selects the pipeline that loops).
    #[reflect(ignore)]
    pub(crate) holes: HoleBuffer,
    pub(crate) hole_count: u32,
    /// `Clipmap::half_width` in cells — each ring's extent in its own cells,
    /// for the vertex shader's geomorph band.
    pub(crate) ring_half_cells: f32,
    /// [`Clipmap::reach`](crate::Clipmap::reach), where the ground fades out.
    pub(crate) reach: f32,
    pub(crate) edge: crate::EdgeLight,
    /// The texture clipmap's levels, kept current by `vt::update_vt`.
    pub(crate) vt: crate::vt::VtParams,
    /// The clipmap's [`TerrainSurround`](crate::TerrainSurround); read only
    /// under `FLAG_SURROUND`.
    pub(crate) surround: SurroundParams,
    /// The centre (XZ) of a target that's
    /// [`AwayFromCamera`](crate::AwayFromCamera), then 1; or nothing.
    pub(crate) rings_at: Vec3,
}

/// A clipmap's [`TerrainSurround`](crate::TerrainSurround) as its shaders read
/// it. Matches `Surround` in `surround.wesl`.
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub(crate) struct SurroundParams {
    pub(crate) minmax: Vec2,
    pub(crate) blend: f32,
    /// Layers in use; 0 with no surround.
    pub(crate) count: u32,
    /// Per layer, finest first: centre XZ, metres per height texel, width of
    /// the band inside its edge that fades to the next layer.
    pub(crate) layers: [Vec4; crate::MAX_SURROUND_LAYERS],
}

impl Default for DevParams {
    fn default() -> Self {
        Self {
            sun_shadow: crate::SunShadowParams::unbaked(),
            baked: crate::baked_light::BakedLightParams::default(),
            debug_view: 0,
            stamp_center: Vec2::ZERO,
            stamp_half_size: Vec2::ZERO,
            stamp_rotation: 0.0,
            stamp_strength: 0.0,
            holes: HoleBuffer::default(),
            hole_count: 0,
            ring_half_cells: 128.0,
            reach: 1.0e9,
            edge: crate::EdgeLight::default(),
            vt: crate::vt::VtParams::default(),
            surround: SurroundParams::default(),
            rings_at: Vec3::ZERO,
        }
    }
}

/// Near-range detail parameters (packed for the GPU). `Vec4` lanes index the
/// layers, as the composite's `TerrainParams` do.
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub(crate) struct DetailParams {
    normal_strength: f32,
    albedo_strength: f32,
    /// Camera distances (m) over which the overlay fades out.
    near: f32,
    far: f32,
    /// Per layer, for the near detail: tile size (m), height-blend
    /// strength, normal strength, roughness multiplier.
    layer_tiling: Vec4,
    layer_height_blend: Vec4,
    layer_normal: Vec4,
    layer_roughness: Vec4,
    layer_count: u32,
    /// Per layer, the micro tiling (m); 0 = none.
    layer_micro: Vec4,
    /// Per layer, the clipmap's tiling (m).
    layer_macro: Vec4,
    micro_near: f32,
    micro_far: f32,
    micro_strength: f32,
    /// Per layer, [`TerrainLayer::relief`](crate::TerrainLayer::relief) and
    /// [`sparkle`](crate::TerrainLayer::sparkle).
    layer_relief: Vec4,
    layer_sparkle: Vec4,
}

impl DetailParams {
    pub(crate) fn from_clipmap(clipmap: &crate::Clipmap) -> Self {
        let d = &clipmap.detail;
        let lanes = |f: &dyn Fn(&crate::TerrainLayer) -> f32, default: f32| {
            let mut v = [default; crate::MAX_TERRAIN_LAYERS];
            for (i, layer) in clipmap.layers.iter().take(crate::MAX_TERRAIN_LAYERS).enumerate() {
                v[i] = f(layer);
            }
            Vec4::from_array(v)
        };
        Self {
            normal_strength: d.normal_strength,
            albedo_strength: d.albedo_strength,
            near: d.near,
            far: d.far,
            layer_tiling: lanes(&|l| l.detail_tiling.max(1e-3), 1.0),
            layer_height_blend: lanes(&|l| l.height_blend, 0.0),
            layer_normal: lanes(&|l| l.normal_strength, 1.0),
            layer_roughness: lanes(&|l| l.roughness, 1.0),
            layer_count: clipmap.layers.len().min(crate::MAX_TERRAIN_LAYERS) as u32,
            layer_micro: lanes(&|l| l.micro_tiling.map_or(0.0, |t| t.max(1e-3)), 0.0),
            layer_macro: lanes(&|l| l.tiling_scale.max(1e-3), 1.0),
            micro_near: d.micro_near,
            micro_far: d.micro_far.max(d.micro_near + 1e-3),
            micro_strength: d.micro_strength,
            layer_relief: lanes(&|l| l.relief.max(0.0), 0.0),
            layer_sparkle: lanes(&|l| l.sparkle.max(0.0), 0.0),
        }
    }
}

/// Terrain material (extends `StandardMaterial`, sharing its group-2 bindings).
///
/// ⚠️ At the per-stage bind-group ceilings — uniform buffers (adding two once broke
/// the pipeline **silently**: no error, terrain just stopped drawing) and the ~16
/// sampled-texture limit on mobile/VR GPUs. **Don't add bindings.** Reuse one: pack
/// scalars into the `flags` u32 (bit flags) or a spare `vec4`, and share a sampler
/// rather than adding one (the clipmap and detail textures each share a single
/// sampler below). Quality knobs ride in `flags` for exactly this reason.
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
#[bind_group_data(GridMaterialKey)]
pub(crate) struct GridMaterial {
    #[texture(102)]
    #[sampler(103)]
    pub(crate) heightmap: Handle<Image>,
    /// The surround's heights, a slice per layer, or a stand-in. Read with
    /// `textureLoad`, so it needs no sampler. Kept by `assemble_surround`.
    #[texture(112, dimension = "2d_array")]
    pub(crate) surround: Handle<Image>,
    // The texture clipmap's arrays, the shadow field and the baked light share
    // the clipmap's sampler (122): linear, repeating.
    #[texture(121, dimension = "2d_array")]
    #[sampler(122)]
    pub(crate) vt_albedo: Handle<Image>,
    #[texture(123, dimension = "2d_array")]
    pub(crate) vt_normal: Handle<Image>,
    /// The sun shadow-ceiling field ([`TerrainSunShadow`](crate::TerrainSunShadow)),
    /// which shadows the ground as it does meshes.
    #[texture(132)]
    pub(crate) sun_shadow_field: Handle<Image>,
    /// [`TerrainBakedLight::atlas`](crate::TerrainBakedLight::atlas), or the
    /// placeholder image while there's none (never sampled then).
    #[texture(133)]
    pub(crate) baked_light: Handle<Image>,
    /// [`FogShadowVolume::image`](crate::FogShadowVolume::image), kept current
    /// by `sync_fog_shadow_volume`.
    #[texture(134, dimension = "3d")]
    pub(crate) fog_shadow_volume: Handle<Image>,
    /// [`MistPoolMap::image`](crate::MistPoolMap::image), kept current by
    /// `sync_mist_pool`.
    #[texture(135)]
    pub(crate) mist_pool: Handle<Image>,
    /// Dev/experiment and editing scalars packed into one uniform — see
    /// [`DevParams`]. Frees two binding slots vs. separate
    /// uniforms; the freed 112/113 stay clear as ceiling headroom.
    #[uniform(110)]
    pub(crate) dev: DevParams,
    /// Height fog; `disabled()` skips it.
    #[uniform(114)]
    pub(crate) fog: HeightFogParams,
    // The three detail arrays share one sampler (126) — same tiling/aniso config.
    #[texture(125, dimension = "2d_array")]
    #[sampler(126)]
    pub(crate) detail_albedo_array: Handle<Image>,
    #[texture(127, dimension = "2d_array")]
    pub(crate) detail_normal_array: Handle<Image>,
    #[uniform(129)]
    pub(crate) detail: DetailParams,
    #[texture(130, dimension = "2d_array")]
    pub(crate) detail_orm_array: Handle<Image>,
    /// Editor visualization overlay (`editing` feature; see
    /// `Clipmap::edit_overlay`). A **texture** binding sharing the heightmap's
    /// sampler (103): textures have headroom here — it's *uniform buffers* that
    /// sit at the silent-break ceiling (banner above) — and the binding
    /// compiles out of non-editing builds entirely (the shader reads it behind
    /// the def pushed in `specialize`).
    #[cfg(feature = "editing")]
    #[texture(115)]
    pub(crate) edit_overlay: Handle<Image>,
    /// Stamp preview heightfield (`editing`): a grayscale texture the
    /// vertex shader composites under the cursor while flags bit5 is set —
    /// the GPU floating preview. Same ceiling story as `edit_overlay`: a
    /// texture binding sharing the heightmap sampler, compiled out of
    /// non-editing builds behind the `WILDERNESS_STAMP` def.
    #[cfg(feature = "editing")]
    #[texture(116)]
    pub(crate) stamp: Handle<Image>,
    #[uniform(108)]
    pub(crate) texel_size: f32,
    #[uniform(109)]
    pub(crate) minmax: Vec2,
    /// Packed flags: bit0 wireframe, bit1 ring-level height reads, bit2 single-layer detail,
    /// bit3 looping, bit4 clay display mode (`editing`). Quality knobs ride
    /// here rather than adding uniforms (this material is at the bind-group binding
    /// limit — extra uniforms silently break its pipeline).
    #[uniform(111)]
    pub(crate) flags: u32,
    /// [`TerrainShading::Simple`](crate::TerrainShading), kept by
    /// `apply_terrain_shading`.
    pub(crate) simple_shading: bool,
    /// The clipmap has an editor's paint overlay, so the stamp and overlay
    /// paths compile in. Kept with the overlay itself.
    #[cfg(feature = "editing")]
    pub(crate) editor: bool,
}

impl GridMaterial {
    /// Whether the fog is worked out per vertex: on the Simple path, where the
    /// fog changes smoothly across a triangle. A shadow volume's shafts are finer
    /// than the far triangles, and a pooled mist's sight line is carried across
    /// one as two readings (`PoolRay` in `fog_functions.wesl`).
    fn fogs_by_vertex(&self) -> bool {
        let wireframe_or_clay = self.flags & (1 | 1 << 4) != 0;
        let flat = self.dev.debug_view == 3;
        self.simple_shading
            && !wireframe_or_clay
            && !flat
            && !self.fog.is_shadowed()
            && self.fog.pool_steps().is_none_or(|steps| steps <= 2)
    }

    /// `flags` bit1: `heightmap` is a point-sampled mip chain and every ring
    /// vertex lands on a texel of its level. Kept by `sync_height_source`.
    pub(crate) const FLAG_HEIGHT_MIPS: u32 = 1 << 1;
    /// `flags` bit7: a surround lies past the heightmap, described by
    /// `DevParams::surround`.
    pub(crate) const FLAG_SURROUND: u32 = 1 << 7;
    /// `flags` bit4: clay display mode — grey + screen-derivative
    /// normals instead of the baked RVT. Kept in sync by `sync_clay_flag`.
    #[cfg(feature = "editing")]
    pub(crate) const FLAG_CLAY: u32 = 1 << 4;
    /// `flags` bit5: stamp preview active — the vertex shader
    /// composites the stamp texture through the `DevParams::stamp_*`
    /// transform. Kept in sync by `sync_stamp_preview`.
    #[cfg(feature = "editing")]
    pub(crate) const FLAG_STAMP: u32 = 1 << 5;
    /// `flags` bit6: the stamp preview is mask-confined — its
    /// contribution is weighted by the edit-overlay (mask) texture, matching
    /// what the commit will do.
    #[cfg(feature = "editing")]
    pub(crate) const FLAG_STAMP_MASKED: u32 = 1 << 6;
}

impl MaterialExtension for GridMaterial {
    fn vertex_shader() -> ShaderRef {
        ShaderRef::Path(
            AssetPath::from_path_buf(embedded_path!("terrain.wesl")).with_source("embedded"),
        )
    }

    fn deferred_vertex_shader() -> ShaderRef {
        ShaderRef::Path(
            AssetPath::from_path_buf(embedded_path!("terrain.wesl")).with_source("embedded"),
        )
    }

    /// The shadow pass renders casters with the *prepass* vertex shader;
    /// without this override it would use the default mesh vertex and cast the
    /// flat, undisplaced grid. Needed for clay mode's dynamic shadows —
    /// the terrain only ever casts while clay (`sync_clay_shadows`), but the
    /// pipeline must displace whenever it does. Same shader file: `fn vertex`
    /// already compiles under `PREPASS_PIPELINE` (the deferred path uses it).
    fn prepass_vertex_shader() -> ShaderRef {
        ShaderRef::Path(
            AssetPath::from_path_buf(embedded_path!("terrain.wesl")).with_source("embedded"),
        )
    }

    fn fragment_shader() -> ShaderRef {
        ShaderRef::Path(
            AssetPath::from_path_buf(embedded_path!("terrain.wesl")).with_source("embedded"),
        )
    }

    fn deferred_fragment_shader() -> ShaderRef {
        ShaderRef::Path(
            AssetPath::from_path_buf(embedded_path!("terrain.wesl")).with_source("embedded"),
        )
    }

    fn specialize(
        _: &bevy::pbr::MaterialExtensionPipeline,
        descriptor: &mut bevy::render::render_resource::RenderPipelineDescriptor,
        _: &bevy::mesh::MeshVertexBufferLayoutRef,
        key: bevy::pbr::MaterialExtensionKey<Self>,
    ) -> std::result::Result<(), bevy::render::render_resource::SpecializedMeshPipelineError> {
        if key.bind_group_data.wireframe {
            descriptor.primitive.polygon_mode = bevy::render::render_resource::PolygonMode::Line;
            descriptor.depth_stencil.as_mut().unwrap().bias.slope_scale = 1.0;
        }
        // Vertex-stage only: the cut collapses triangles before rasterization,
        // so every pipeline (shadow/prepass included) gets it from `fn vertex`.
        if key.bind_group_data.holes {
            descriptor
                .vertex
                .shader_defs
                .push("WILDERNESS_HOLES".into());
        }
        // terrain.wesl's fragment machinery only compiles in pipelines that
        // shade: the forward pass and the deferred g-buffer pass. Depth-only
        // pipelines — the shadow pass casting the terrain's displaced
        // silhouette (clay mode) and depth/normal prepasses — compile
        // `fn vertex` alone; `pbr_fragment` doesn't build against their
        // trimmed VertexOutput and their layouts lack the light bindings.
        let has_def = |defs: &[bevy::shader::ShaderDefVal], name: &str| {
            use bevy::shader::ShaderDefVal;
            defs.iter().any(|def| match def {
                ShaderDefVal::Bool(n, _) | ShaderDefVal::Int(n, _) | ShaderDefVal::UInt(n, _) => {
                    n == name
                }
            })
        };
        let defs = &descriptor.vertex.shader_defs;
        if !has_def(defs, "PREPASS_PIPELINE") || has_def(defs, "DEFERRED_PREPASS") {
            descriptor
                .vertex
                .shader_defs
                .push("WILDERNESS_SHADE".into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push("WILDERNESS_SHADE".into());
                let key = key.bind_group_data;
                for (on, def) in [
                    (key.simple, "WILDERNESS_SIMPLE"),
                    (key.flat, "WILDERNESS_FLAT"),
                    (key.clay, "WILDERNESS_CLAY"),
                ] {
                    if on {
                        fragment.shader_defs.push(def.into());
                    }
                }
            }
        }
        // Changes what the vertex shader hands the fragment shader, so both
        // take it. A prepass has its own.
        let defs = &descriptor.vertex.shader_defs;
        if key.bind_group_data.vertex_fog && !has_def(defs, "PREPASS_PIPELINE") {
            let fragment = descriptor.fragment.as_mut().map(|fragment| &mut fragment.shader_defs);
            for defs in [Some(&mut descriptor.vertex.shader_defs), fragment].into_iter().flatten() {
                defs.push("WILDERNESS_VERTEX_FOG".into());
                if key.bind_group_data.pooled_mist {
                    defs.push("WILDERNESS_POOLED_MIST".into());
                }
            }
        }
        // The edit-overlay and stamp bindings exist only in editing builds;
        // gate the shader's declarations + samples on defs so the same
        // terrain.wesl compiles against both bind-group layouts. Both go to
        // the *vertex* stage too: the stamp preview composites in the vertex
        // shader (including depth-only shadow pipelines, so a previewed
        // mountain casts its previewed silhouette) and samples the overlay
        // for its mask weight.
        #[cfg(feature = "editing")]
        if key.bind_group_data.editor {
            let vertex = &mut descriptor.vertex.shader_defs;
            vertex.push("WILDERNESS_EDIT_OVERLAY".into());
            vertex.push("WILDERNESS_STAMP".into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push("WILDERNESS_EDIT_OVERLAY".into());
                fragment.shader_defs.push("WILDERNESS_STAMP".into());
            }
        }
        Ok(())
    }
}

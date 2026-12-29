# Bevy Wilderness

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

Beautiful, up close and from afar, nature-shaped terrain for Bevy.

Forked from [bevy-clipmap](https://github.com/kirillsurkov/bevy-clipmap) by
Kirill Surkov — thanks! The fork has diverged heavily (texture-clipmap shading,
procedural splat, height fog, baked lighting, a standalone-VR shading path,
toroidal looping, editable-terrain API) and lives on under a new name.

![Screenshot](screenshot.png)

## Overview

The renderer implements GPU-Based Geometry Clipmaps from this paper: https://hhoppe.com/gpugcm.pdf

This is an adaptive LOD technique that allows us to render huge worlds for cheap!

### Features

- **Geometry clipmap terrain** — adaptive LOD for huge worlds. On a looping
  power-of-two heightmap the rings read a point-sampled mip chain
  (`TerrainHeightMips`), so far rings stay in the texture cache.
- **Procedural multi-layer material** — splat blending placed by slope, height
  and cavity bands and by up to four painted mask channels (`TerrainMasks`),
  which can also tint the albedo; height blending and hex tiling. Edit a
  `Clipmap`'s layers, textures or near detail at runtime and the terrain
  follows, so materials can be tuned live.
- **Texture-clipmap shading** — the splat composited into levels that follow
  the camera, only where it moves, plus a near-range detail overlay.
- **Two shading paths** (`TerrainShading`, switchable live) — `Full` PBR with
  the near detail, baked and clustered lights (including rect lights under
  Bevy's `area_light_luts` feature), and `Simple` for standalone VR: the
  clipmap's albedo under baked light and the sun, with shadow and fog. Each is
  its own pipeline, so `Simple` doesn't pay for the full shader on a tiled GPU.
- **Terrain sun shadow** — a baked shadow-ceiling field, height-correct for the
  ground and for your own meshes. Give it a map of your clouds' shade (`CloudShadow`)
  and both are shaded by that too, at no cost per frame.
- **Baked lighting** — hand the terrain your own baker's sky, bounce and sun
  visibility (`TerrainBakedLight`) and it replaces the realtime terms. The
  crate doesn't bake it.
- **Holes** — primitive shapes (`HoleShape`) cut out of the terrain in the
  vertex shader, with no `discard`, so early-Z survives on tiled GPUs. Visual
  only: cut the same shapes from your collider.
- **Height fog** — mist and haze in two layers, glowing toward the sun, with
  the terrain's shadow in it. The mist can pool in the terrain's gullies. One inline path for flatscreen and standalone VR.
- **Toroidal looping** — optionally tile the heightmap for seamless infinite terrain.
- **Editable-terrain API** (`editing` feature) — a `RebakeRequested` re-bake
  trigger and the CPU `Heightfield` query, the hooks the terrain editor builds on.

## Documentation

- [docs/architecture.md](docs/architecture.md) — how the renderer works, and the
  work left open in it.
- [docs/editor.md](docs/editor.md) — how the terrain editor works.

## Usage

The example's terrain material uses CC0 texture sets that are not committed to the
repo. Fetch them once before running it:

```sh
> pip install Pillow
> python crates/bevy_wilderness/assets/fetch_textures.py   # downloads grass/dirt/rock/sediment into crates/bevy_wilderness/assets/terrain/
> cargo run --example basic
```

To use your own textures, load one image file per layer with `load_terrain_array`
(albedo `srgb=true`; normal and ORM `srgb=false`, where ORM packs occlusion,
roughness, metallic into R, G, B). See `examples/basic.rs`.

Normal maps must be **OpenGL convention** (+Y / green points up), like Poly Haven's
`nor_gl` set. If crevices and cracks look like raised bumps or veins, your normals
are DirectX convention — invert the green channel to convert them.

## Terrain editor

The workspace includes an embeddable terrain editor:
[`bevy_wilderness_editor`](crates/bevy_wilderness_editor) (the UI-agnostic
core a game embeds with its own UI) and
[`bevy_wilderness_editor_ui`](crates/bevy_wilderness_editor_ui) (an optional
egui side panel driving that same public API). See
[docs/editor.md](docs/editor.md).

Launch the editor app (uses the same textures as `basic` — fetch them once,
see above):

```sh
> cargo run -p bevy_wilderness_editor_ui --example editor
```

It opens on a fresh flat 4096² terrain. Fly with WASD + right-drag; everything
is driven from the side panel, with keyboard shortcuts mirroring it (see the
doc comment atop
[`examples/editor.rs`](crates/bevy_wilderness_editor_ui/examples/editor.rs)
for the full list):

- **Sculpt** (S) — raise / lower / smooth / flatten under an adjustable brush;
  hold Shift to smooth or Ctrl to invert without leaving the current mode.
- **Mask** (M) — paint a feathered mask that confines sculpting and stamps.
- **Stamp** (T) — float a grayscale heightfield PNG under the cursor as a live
  GPU preview; wheel = strength (negative carves), Ctrl+wheel = size,
  Shift+wheel = rotate; click commits. Drop your own 8/16-bit PNGs into the
  gallery folder (`crates/bevy_wilderness_editor_ui/assets/stamps/`, generated
  on first run) and hit Rescan.
- **Clone** (L) — Alt+click captures a round piece of the terrain's own
  relief, without the slope it stood on; it then floats and commits like a
  stamp, scaled and rotated. A hill cloned onto flat ground is the same hill.
- **Undo/redo** — Ctrl+Z / Ctrl+Shift+Z, every tool included.
- **Export** — writes the heightmap as both `.ktx2` (engine master) and
  16-bit `.png` (interchange). Reload an export without restarting via the
  panel's "Load terrain…", or at launch:

```sh
> WILDERNESS_HEIGHTMAP=heightmap_export.ktx2 cargo run -p bevy_wilderness_editor_ui --example editor
```

`WILDERNESS_NEW=<texels>` picks the starting resolution of the default new
terrain (world footprint is unchanged).

## Height fog

Analytic height fog, per pixel in the terrain's shader, with no pass of its own, so
it's the same on flatscreen and standalone VR and leaves MSAA free. `Simple` terrain
works it out per vertex instead, but for a shadow volume. Set the
`TerrainFog` resource (a `HeightFog`) for its look:

- **Two layers.** Mist (`density`, `falloff`) thins with altitude and pools in
  valleys; haze (`molecule_density`) gives distance at every altitude, fading far
  terrain into `haze_color`, the sky's horizon.
- **Sun glow.** Sunlight (`sun_color`, `sun_direction`) scatters mostly onward
  (Henyey-Greenstein, `sun_forward`), so the fog brightens toward the sun.
- **Physical units.** Colours are in cd/m² and sunlight in lux, so the camera's
  exposure applies to the fog like any other light.

**Mist in the gullies.** One mist level for the whole world drowns whatever lies
under it. With `HeightFog::pool` set to a `MistPool`, the mist lies where cold air
would run to and settle on a still night: about `depth` metres deep along the main
valleys, less in the gullies that feed them, none on the slopes, thinning by
`falloff` above. The map (`MistPoolMap`) is made on the CPU, off the main thread,
from the clipmap's heightmap, so it needs the heightmap's data kept there, and
carries on into a `ClipmapSurround`. It holds the sun on the mist too, so a shaded
bank lies blue beside a sunlit one whatever `HeightFog::shadow` is. A sight line
reads it at `pool_steps` points, a texture fetch each per fogged pixel, and once more
where it ends in the mist; 2 is the least, and `Simple` terrain reads those per
vertex. Under the mist the ground loses the sun's hard light and gets most of it back
as soft light from all over, so shadows go faint the deeper it lies.

**The terrain's shadow in the fog.** With `HeightFog::shadow` set to a
`FogShadowSize`, the sun shadow field is marched once a frame into a world-aligned
3D volume around the viewer (`FogShadowViewer`, or else the last active 3D camera).
Mist in a shaded valley loses the sun, and ridges cut dark shafts into the haze.
Turning the view costs nothing and both eyes of a headset share the volume; it's
refilled only when the viewer moves or the fog changes. With `shadow: None` the fog
is shaded as a whole on the CPU instead (`EyeSunlight`, `MistSunlight`,
`HeightFog::seen_from`), which is free on the GPU but can't show a shaft across lit
air.

**Fog your own materials.** Import `bevy_wilderness::fog_functions`, keep a
`HeightFogParams` uniform copied from `InlineFog`, and call `apply_height_fog`
before tonemapping. For the shadow too, bind `FogShadowVolume::image` as a 3D
texture with its own sampler, and follow the handle: it's replaced when the
volume's size changes. For pooled mist, bind `MistPoolMap::image` (a 2D texture,
linear sampler) and call `fog_layers`, then `apply_fog_layers`; follow its handle
the same way. Without it a pooled mist is missing, and only the haze shows. To light a
material under the mist as the ground is, multiply its sun by the x of
`sun_under_mist` and add `soft_sun` of its y.

## Compatible Bevy versions

| `bevy_wilderness` | `bevy`   |
| :--               | :--      |
| `0.1`             | `0.20.0` |

## Contributing

PRs are welcome. This is a terrain editor for my game Totem, so PR's need to be aligned with the games goals.

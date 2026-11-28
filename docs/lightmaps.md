# Lightmaps

`oglc-bake-lightmaps` bakes a lightmap for each static shape of each tile of a world. A lightmap is a picture of the
light arriving on a surface that never moves. The engine reads it at every frame in place of the lamps, the shadow
maps and the bounced light that would otherwise be worked out. The directional form keeps the direction of the
strongest light, so a normal map still changes how the baked light falls on the surface. The node, the images and
their coding are described in `OpenGLContext/docs/lightmaps.rst`; this page is the bake.

```bash
oglc-bake-lightmaps world/ --texels-per-unit 8
oglc-bake-lightmaps room.glb --bounces 2
```

The source is a `tileset.json`, the directory that holds one, or a single `.glb` or `.gltf` document. Each tile is
loaded through the engine, its shapes are baked by the engine's `bake_lightmaps` in an offscreen context with
`ibl='off'`, and the tile is written again. A GPU is not required. The same bake from Python:

```python
from OpenGLContext_editor.bake.lightmaps import bake_lightmaps

result = bake_lightmaps('world/', texels_per_unit=8.0, bounces=1)
print(result.summary())
```

`bake_lightmaps` takes the options below as keyword arguments and returns a `LightmapBakeResult` holding a
`TileRecord` for each tile baked and the tiles left alone with the reason.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--texels-per-unit N` | 16 | Lightmap texels to a metre, for a shape the baker lays out. |
| `--max-size TEXELS` | 1024 | The largest atlas of a laid out shape, on a side. The density is lowered by a tenth at a time until the charts fit. |
| `--size TEXELS` | 256 | The atlas of a shape that already has a second set of coordinates, on a side. |
| `--bounces N` | 1 | Times light bounces off the shapes. 0 bakes the lamps' direct light with shadows. |
| `--sample-step N` | 8 | A radiance cube is captured at every this-many-th texel of a chart. |
| `--cube-size TEXELS` | 16 | Width of a captured cube's faces. |
| `--all-tiles` | off | Bake every tile with content. By default a tile with finer tiles beneath it is left out. |
| `--window W H` | 64 64 | Size of the offscreen context in pixels. |
| `--lights viewer\|sky` | viewer | `viewer` lights the bake with the engine viewer's sky, low sun and fill. `sky` uses the sky alone, for a world whose lamps are in its tiles. |
| `--neighbours M` | 60 | Tiles within this many metres of a tile are loaded beside it to shadow it and shut the sky out of it, which a tile baked alone is not. 0 bakes each tile on its own. |
| `--jobs N` | 1 | Bake this many tiles at once, each in a process with an offscreen context of its own. A tile's bake is held by the Python of its draws, so the GPU has room for several. |

From Python, `scene=callable` replaces `--lights`: it is called with the loaded tile and returns the nodes to light
it with. `progress(tile, stage, done, total)` reports the engine's stages (`direct`, `bounce 1`, ...).

The direct light costs texels times lamps times triangles at about 20 million ray-triangle tests a second. Each
bounce captures a cube at every `--sample-step`-th texel; the engine draws them on the GPU, 128 cubes to a draw of each
shape, at about 0.15 ms a cube on a Radeon 8060S. A tile of 100 000
texels, one lamp and 2000 triangles takes about 10 s for its direct light.

## What is written

The tile's `.glb` is replaced by one holding:

- a node for each shape of the tile, named `<tile>-<n>` (`t_1_0_0-3`), at the shape's world matrix;
- a second set of texture coordinates (`TEXCOORD_1`) on each baked shape, laid out by the engine's baker where the
  shape had none, with the vertices on a chart's edge split;
- a material of its own for each baked shape, copied from the shape's, with an `OGLC_materials_lightmap` extension
  naming two images: the ambient colour, and the direction and colour of the dominant light.

- the camera exposure the tile's light is metered to, in the glTF scene's `extras.OGLC_exposure`: the baked light is
  physical, and a scene lit by a sun holds a few hundredths of the sun's light in its shade. The engine's viewer applies
  it to a tile opened alone; a world streamed as tiles is shown at the exposure its application sets.

- `extras.OGLC_headlight: false` in the same scene, so the viewer adds no headlight to a tile that carries its own light.

The two images of a shape are RGBA8 PNGs embedded in the `.glb`, so a tile is one file. Their size is the atlas the
baker made for the shape; the tileset's `extras.lighting.lightmaps` lists each tile with its shapes' names and atlas
sizes, and `generated` says whether the baker laid the atlas out. A later bake replaces the entry of each tile it
baked and keeps the others.

The write is whole or not at all for each tile, done as that tile's bake finishes. An error part way leaves the tiles
before it baked and the tiles after it as they were.

## Lamps and the sky

A tile is lit by the nodes of `--lights` and by its own lamps (`KHR_lights_punctual`). Directional, point and spot
lamps are baked with shadows from every triangle of the tile. The lamps of a tile are not written back, since a
dynamic lamp lights a lightmapped surface again. A moving lamp belongs in a tile that is not baked.

The bake runs with the environment off. A sky the background draws reaches a surface through the openings it is
visible through, by the bounces; with `--bounces 0` a shape holds the direct light of the lamps alone. A baked
surface takes its diffuse light from its lightmap, in place of the scene's environment and a probe grid;
specular reflection of the environment is unchanged.

## Rebaking

A shape that already has `TEXCOORD_1`, including one from an earlier bake, keeps it and is baked into an atlas of
`--size`. The lightmaps of an earlier bake are removed before the shapes are lit, so they do not light the new
captures. `--texels-per-unit` therefore affects only a shape's first bake.

## Limits

- A tile is read and written through the engine's loader and writer, so what the writer does not carry is lost. A
  tile with skins, animations, cameras, instancing (`EXT_mesh_gpu_instancing`), level-of-detail chains
  (`MSFT_lod`), zones, sounds or an `OGLC_hook` other than the probe grid is left as it is and listed with that
  reason. The node hierarchy becomes one node a shape, textures are written as PNG, and node names are replaced.
- Each tile is baked alone. The shadows and bounces of the tiles around it are not in its lightmaps, so a lightmap
  stops short of the tile's edge as the tile's geometry does.
- A shape is baked when its material is a `PhysicalMaterial`, as the glTF loader builds for a metallic-roughness
  material. A shape with another material, an unlit one for instance, is written as it was. Every triangle of a tile
  shadows, whether or not its material is transparent.
- A lightmap holds the light in the world as the tile was baked. A tile that is moved afterwards keeps the light it
  had.
- One dominant light a texel: where two lamps light a texel from opposite sides, the direction is weak.
- Lightmap images have no mip maps, so a lightmap drawn much smaller than its texels aliases.
- A probe grid the tile holds is kept. Bake probe grids after lightmaps if the grids are to capture the baked
  surfaces. The order is not required.

## What a bake costs

Each bounce captures a radiance cube for every chart of every shape, at least one a chart whatever `--sample-step` says; a tile
of a dense town lays out about 110 000 charts. The engine draws 128 cubes to a draw of each shape. `--bounces 0` bakes the direct light alone (the sky's, with `--lights sky`), by ray
casts against the triangles of the tile and the `--neighbours` around it, binned in a grid across the light. A world of this
density takes probe grids for the indirect light and lightmaps for the direct light and shadow of what never moves.

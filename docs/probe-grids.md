# Light-probe grids

`oglc-bake-probes` bakes a light-probe grid for each tile of a world. A grid is a box of probes, each holding the
light that reaches its point as nine spherical-harmonic coefficients of colour and the distance to the nearest
surface in every direction. The engine lights what moves through the box (a character, a vehicle, a door) from the
probes around it. `OpenGLContext/docs/probegrid.rst` describes the node and its lookup; this page is the bake.

```bash
oglc-bake-probes world/ --spacing 4
oglc-bake-probes town.glb --spacing 2 --bounces 3
```

The source is a `tileset.json`, the directory that holds one, or a single `.glb` or `.gltf` document. The bake opens
the world in an offscreen context (EGL on Linux, WGL on Windows), stands the camera at each probe and has the engine
capture the scene into a cube. A GPU is not required: a software rasteriser takes about 0.3 s a probe at 24 texels a
face. The same bake from Python:

```python
from OpenGLContext_editor.bake.probegrids import bake_probe_grids

result = bake_probe_grids('world/', spacing=4.0, bounces=2)
print(result.summary())
```

`bake_probe_grids` takes the options below as keyword arguments and returns a `ProbeBakeResult` holding the
`GridPlan` of each grid, the tiles left out with the reason, and the bytes of data written. `plan_probe_grids`
answers the same grids with no GL, for a tool that wants the counts and file names before it bakes.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--spacing M` | 4 | Metres between probes. A tile is divided into whole numbers of cells per axis, so the spacing is met to within half a cell. |
| `--max-probes N` | 4096 | Most probes in one tile's grid, up to 262144. The spacing widens by a tenth at a time until the grid fits. |
| `--margin M` | 0 | Metres the grid extends past the tile's bounds on every side. |
| `--no-visibility` | off | Write no distance records. A probe behind a wall then lights what is in front of it. |
| `--bias M` | engine default (0.2) | Metres a surface is moved along its normal before its lookup. |
| `--intensity X` | engine default (1) | Multiplier on the grid's light at run time. It does not change what is baked. |
| `--all-tiles` | off | Bake every tile with content. By default a tile with finer tiles beneath it is left out. |
| `--size TEXELS` | 64 | Width of each probe's capture cube face. |
| `--bounces N` | 2 | Times each grid is baked. The first is lit by the sky and lights; each later one by the grid before it. |
| `--window W H` | 64 64 | Size of the offscreen context in pixels. A streamed world chooses its level of detail against the height. |
| `--lights viewer\|sky` | viewer | `viewer` lights the bake with the engine viewer's sky, low sun and fill. `sky` uses the sky alone, for a world whose own lamps are in its tiles. |
| `--jobs N` | 1 | Bake this many tiles at once, each in a process with an offscreen context of its own. A probe's capture is held by the Python of its draws, so the GPU has room for several: 6 jobs baked the 38 tiles of a town at 3 bounces in 49 minutes, with the machine busy with other work; one process takes about 4 minutes a tile. |

From Python, `scene=callable` replaces both: it is called with the loaded world and returns the nodes to light it
with. `progress(tile, done, total)` is called after each probe.

A probe sits on each face of the grid's box. A tile's bounds follow its content, so a ground tile's lowest probes
lie below the surface and its highest at the top of whatever stands on it. `--margin` moves the outer layers out of
the content, at the price of probes that see open air.

## What is written

For a tile `t_1_0_0.glb` the bake writes, relative to the tile's directory:

| File | Holds |
|---|---|
| `probegrids/t_1_0_0.irradiance.ogpg` | Nine coefficients of RGB for each probe, half floats. |
| `probegrids/t_1_0_0.visibility.ogpg` | An 8 by 8 tile of mean distance and mean squared distance for each probe. |

Both use the engine's `OGPG` layout (`OpenGLContext.loaders.probegridfile`), written whole or not at all. A probe is
54 bytes of coefficients and 256 bytes of visibility, so a grid at the default limit is 0.22 MB and 1.3 MB.

The tile's glTF document gains a node named `LightProbeGrid` at the grid's centre, appended to the default scene,
that carries the `probegrid` kind of `OGLC_hook`:

```json
{"name": "LightProbeGrid", "translation": [0, 1.5, 0],
 "extensions": {"OGLC_hook": {"kind": "probegrid", "size": [8, 3.4, 8], "resolution": [5, 3, 5],
                              "irradiance": "probegrids/t_1_0_0.irradiance.ogpg",
                              "visibility": "probegrids/t_1_0_0.visibility.ogpg"}}}
```

The engine builds a `LightProbeGrid` from it when the tile loads, reading the files relative to the tile. Only the
node is added: the rest of the document is written back as it was, its binary chunk untouched.

The tileset's `extras.lighting.probeGrids` lists each grid with its content, centre, size, resolution and the two
file paths relative to the tileset, which is what a release step that packs a world's files reads.

## Rebaking

A second bake changes the node it made, replaces the files and replaces the tileset's entries for the tiles it baked. The tile documents that
held grid data are emptied before the bake starts, so the old grids do not light the new captures, and the data files
of the new bake are written under a `.baking` suffix and moved into place when every grid is done. A bake that stops
part way puts the old documents back and removes the new files.

## Limits

- One grid lights a frame: the first filled one in the scene (`OpenGLContext/docs/probegrid.rst`). Where several tiles
  of a streamed world are loaded, the grid of the first of them lights everything the camera sees.
- Only tiles whose bounding volume is a `box` or a `sphere`, whose content is glTF under the world's directory, and
  that have no transform on or above them are baked. The others are listed in `ProbeBakeResult.skipped` and printed
  by the command.
- Each tile is lit by the sky, the lights of `--lights` and the world's streamed geometry near the probe. Lamps in
  the tiles are baked with the rest.
- A tile that holds a node named `LightProbeGrid` of its own with a `probegrid` hook is replaced by the bake's node.
  A grid authored under another name is left in the document and lights nothing while the baked one is filled.
- X3D documents are not edited by this command.

# Baked light in a world

The baker writes geometry. `bake.driver.bake_world` partitions the world into an octree of cells, asks
each layer for its content in a cell at the cell's geometric error, writes the answer as one `.glb` per
cell through the engine's glTF writer, and writes `tileset.json` with the bounds of what each tile
holds. The stages that follow work on that directory and not on the layers: `bake.probes.bake_probes`
opens the finished tileset in an offscreen context, captures what the zones need and rewrites
`zones.gltf`. A tile's light depends on the tiles around it and on the bounds the tileset states, and
both exist only once the whole tree is written, so a lighting stage cannot run inside
`_bake_node`, which sees one cell and the layers' output for it.

The lighting commands are post-bake stages of the same kind. Each reads `tileset.json` (or a single
`.glb` or `.gltf` document), takes every content tile as a target with its bounds, opens an
offscreen context and bakes through the engine, then writes per target what it baked: data files
beside the content or images in it, the content document rewritten to use them, and an entry in the tileset's
`extras`. [Probe grids](probe-grids.md) (`oglc-bake-probes`) add a `LightProbeGrid` node to a tile and its two data files.
[Lightmaps](lightmaps.md) (`oglc-bake-lightmaps`) replace a tile's document with one whose shapes carry a second
set of texture coordinates and an `OGLC_materials_lightmap` material.

Both commands choose their tiles the same way (`bake.lighting.find_targets`): the tiles with glTF content under the
tileset's directory that have no finer tiles beneath them, with `--all-tiles` for the rest. A tile whose bounding
volume is a region, whose content is not glTF or leaves the directory, or that has a transform on or above it is
left out and named in the result. Each command writes its tiles whole or not at all through
`OpenGLContext.atomicfiles` and lists what it wrote in `extras.lighting` of the tileset, under `probeGrids` or
`lightmaps`. A later run of the same command replaces the entries of the tiles it baked and keeps the others.

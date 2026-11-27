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
`.glb` or `.gltf` document), takes every content tile as a target with its bounds, streams the world
into an offscreen context and bakes through the engine, then writes per target: data files beside the
content, the content document rewritten with the node that names them, and an entry in the tileset's
`extras`. [Probe grids](probe-grids.md) add a `LightProbeGrid` node to a tile and its two data files.
[Lightmaps](lightmaps.md) replace a tile's document with one whose shapes carry a second set of texture
coordinates and an `OGLC_materials_lightmap` material.

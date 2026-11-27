"""``oglc-bake-lightmaps`` -- lightmaps for the static shapes of a baked world's tiles.

    oglc-bake-lightmaps world/ --texels-per-unit 8
    oglc-bake-lightmaps room.glb --bounces 2

The source is a tileset, the directory of one, or a glTF document. Each shape of each tile is baked
into a directional lightmap lit by the world's lamps, a sun and the sky, with shadows, and the tile
is written again with a second set of texture coordinates on each shape and an
``OGLC_materials_lightmap`` material that holds the images (``docs/lightmaps.md``).
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

from OpenGLContext_editor.bake import lightmaps
from OpenGLContext_editor.bake.lighting import sky_only


def build_arg_parser() -> argparse.ArgumentParser:
    """The command's options."""
    parser = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='a tileset.json, the directory holding one, or a .glb/.gltf document')
    parser.add_argument('--texels-per-unit', type=float, default=16.0, metavar='N',
                        help='lightmap texels to a metre, for a shape the baker lays out (default %(default)g)')
    parser.add_argument('--max-size', type=int, default=1024, metavar='TEXELS',
                        help='the largest atlas of a laid out shape, on a side (default %(default)d)')
    parser.add_argument('--size', type=int, default=256, metavar='TEXELS',
                        help='the atlas of a shape that has coordinates of its own, on a side (default %(default)d)')
    parser.add_argument('--bounces', type=int, default=1, metavar='N',
                        help='times light bounces off the shapes; 0 bakes the lamps\' direct light (default %(default)d)')
    parser.add_argument('--sample-step', type=int, default=8, metavar='N',
                        help='a radiance cube is captured at every this-many-th texel of a chart (default %(default)d)')
    parser.add_argument('--cube-size', type=int, default=16, metavar='TEXELS',
                        help='width of a captured cube\'s faces (default %(default)d)')
    parser.add_argument('--all-tiles', action='store_true',
                        help='bake every tile with content, not only the finest ones')
    parser.add_argument('--window', type=int, nargs=2, default=(64, 64), metavar=('W', 'H'),
                        help='the offscreen context\'s size in pixels')
    parser.add_argument('--lights', choices=('viewer', 'sky'), default='viewer',
                        help='viewer: the engine viewer\'s sky, sun and fill; sky: the sky alone, '
                             'for a world with lamps of its own')
    parser.add_argument('--neighbours', type=float, default=60.0, metavar='M',
                        help='load the tiles within this many metres of a tile as well, to shadow it (default %(default)g)')
    parser.add_argument('--jobs', type=int, default=1, metavar='N',
                        help='bake this many tiles at once, each in a process with a GL context of its own (default 1)')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Bake, print what was written, and return the exit status: 0, or 1 with the reason on stderr."""
    options = build_arg_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    scene: Any = None if options.lights == 'viewer' else sky_only
    finished: set[str] = set()

    def progress(content: str, stage: str, done: int, total: int) -> None:
        if done == total and (stage in ('direct', 'baked') or stage.startswith('bounce')):
            key = '%s %s' % (content, stage)
            if key not in finished:
                finished.add(key)
                print('%-32s %s' % (content, stage), flush=True)

    try:
        result = lightmaps.bake_lightmaps(
            options.source, texels_per_unit=options.texels_per_unit, max_size=options.max_size,
            size=options.size, bounces=options.bounces, sample_step=options.sample_step,
            cube_size=options.cube_size, leaves_only=not options.all_tiles,
            window=(options.window[0], options.window[1]), scene=scene, progress=progress, jobs=options.jobs, neighbours=options.neighbours)
    except (OSError, ValueError, RuntimeError) as error:
        sys.stderr.write('oglc-bake-lightmaps: %s\n' % (error,))
        return 1
    for skipped in result.skipped:
        sys.stderr.write('skipped %s: %s\n' % (skipped.content, skipped.reason))
    print(result.summary())
    return 0 if result.tiles else 1


if __name__ == '__main__':                       # pragma: no cover - module entry
    raise SystemExit(main())

"""``oglc-bake-probes`` -- a light-probe grid for each tile of a baked world.

    oglc-bake-probes world/ --spacing 4
    oglc-bake-probes town.glb --spacing 2 --bounces 3

The source is a tileset, the directory of one, or a glTF document. Each tile gets a grid sized to
its bounds with a probe every ``--spacing`` metres; the data goes under ``probegrids/`` beside the
tile, the tile's document gains a ``LightProbeGrid`` node that names it, and the tileset's
``extras.lighting.probeGrids`` lists the grids. A character or vehicle moving through the world is
lit by them (``docs/probe-grids.md``).
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

from OpenGLContext.passes import probegridbake

from OpenGLContext_editor.bake import probegrids
from OpenGLContext_editor.bake.lighting import sky_only


def build_arg_parser() -> argparse.ArgumentParser:
    """The command's options."""
    parser = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='a tileset.json, the directory holding one, or a .glb/.gltf document')
    parser.add_argument('--spacing', type=float, default=probegrids.DEFAULT_SPACING, metavar='M',
                        help='metres between probes (default %(default)g)')
    parser.add_argument('--max-probes', type=int, default=probegrids.DEFAULT_MAX_PROBES, metavar='N',
                        help='most probes in one tile\'s grid; the spacing widens to fit (default %(default)d)')
    parser.add_argument('--margin', type=float, default=0.0, metavar='M',
                        help='metres the grid extends past its tile on every side (default 0)')
    parser.add_argument('--no-visibility', action='store_true',
                        help='write no distance records; a probe behind a wall then lights what is in front of it')
    parser.add_argument('--bias', type=float, default=None, metavar='M',
                        help='metres a surface is moved along its normal before its lookup (engine default 0.2)')
    parser.add_argument('--intensity', type=float, default=None, metavar='X',
                        help='multiplier on the grid\'s light (engine default 1)')
    parser.add_argument('--all-tiles', action='store_true',
                        help='bake every tile, not only the finest ones')
    parser.add_argument('--size', type=int, default=probegridbake.SIZE, metavar='TEXELS',
                        help='width of each probe\'s capture (default %(default)d)')
    parser.add_argument('--bounces', type=int, default=probegridbake.BOUNCES, metavar='N',
                        help='times each grid is baked, each lit by the one before (default %(default)d)')
    parser.add_argument('--window', type=int, nargs=2, default=(64, 64), metavar=('W', 'H'),
                        help='the offscreen context\'s size, which the streamed world\'s detail is chosen for')
    parser.add_argument('--lights', choices=('viewer', 'sky'), default='viewer',
                        help='viewer: the engine viewer\'s sky, sun and fill; sky: the sky alone, '
                             'for a world with lamps of its own')
    parser.add_argument('--jobs', type=int, default=1, metavar='N',
                        help='bake this many tiles at once, each in a process with a GL context of its own (default 1)')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Bake, print what was written, and return the exit status: 0, or 1 with the reason on stderr."""
    options = build_arg_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    scene: Any = None if options.lights == 'viewer' else sky_only
    finished: set[str] = set()

    def progress(name: str, done: int, total: int) -> None:
        if done == total and name not in finished:
            finished.add(name)
            print('%-32s %d probes' % (name, total), flush=True)

    try:
        result = probegrids.bake_probe_grids(
            options.source, spacing=options.spacing, max_probes=options.max_probes, margin=options.margin,
            visibility=not options.no_visibility, bias=options.bias, intensity=options.intensity,
            leaves_only=not options.all_tiles, size=options.size, bounces=options.bounces,
            window=(options.window[0], options.window[1]), scene=scene, progress=progress, jobs=options.jobs)
    except (OSError, ValueError, RuntimeError) as error:
        sys.stderr.write('oglc-bake-probes: %s\n' % (error,))
        return 1
    for skipped in result.skipped:
        sys.stderr.write('skipped %s: %s\n' % (skipped.content, skipped.reason))
    print(result.summary())
    return 0 if result.plans else 1


if __name__ == '__main__':                       # pragma: no cover - module entry
    raise SystemExit(main())

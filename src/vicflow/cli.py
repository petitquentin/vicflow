"""The ``vicflow`` command: run, resume, render and preview scene files.

::

    vicflow run scene.toml [--n 256] [--out DIR] [--set simulation.viscosity=1e-7]
    vicflow resume DIR [--until 8]
    vicflow render DIR [--field vorticity --palette ocean] [--out DIR]
    vicflow preview scene.toml [--n 384]
    vicflow check scene.toml          # read it, print it with every default
    vicflow list                      # recipes, palettes, kinds of block

See ``docs/scene-files.md`` for the scene format.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

from . import __version__

EXIT_SCENE, EXIT_DIVERGED, EXIT_INTERRUPTED = 1, 3, 130
DOCS_RUN_DIRECTORY = "https://petitquentin.github.io/vicflow/scene-files/#the-run-directory"


def _scene_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("scene", type=Path, help="a scene file (.toml)")
    p.add_argument("--n", type=int, help="cells along the longer side (the scene's n)")
    p.add_argument("--seed", type=int, help="the scene's seed")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="change a key of the scene, e.g. simulation.viscosity=1e-7 or images.0.bits=16 "
        "(VALUE is read as TOML: quote strings with spaces); repeat for more",
    )


def _backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", choices=["auto", "torch", "numpy"], help="default: the scene's")
    p.add_argument("--device", help="torch device, e.g. cuda:1 or cpu")
    p.add_argument("--dtype", choices=["float32", "float64"])


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="vicflow", description="2D vortex-in-cell fluid simulation for generative art."
    )
    ap.add_argument("--version", action="version", version=f"vicflow {__version__}")
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("run", help="run a scene into a new directory")
    _scene_args(p)
    p.add_argument("--until", type=float, help="the time to run to (the scene's [run] until)")
    p.add_argument("--out", type=Path, help="the run directory (default: runs/<scene>-<date>)")
    _backend_args(p)
    p.add_argument("--quiet", action="store_true", help="no line per frame")

    p = sub.add_parser("resume", help="go on with a run from its last checkpoint")
    p.add_argument("run", type=Path, help="a run directory")
    p.add_argument("--until", type=float, help="run to this time instead of the run's end")
    _backend_args(p)
    p.add_argument("--quiet", action="store_true")

    p = sub.add_parser("render", help="draw a run's images again from its raw fields")
    p.add_argument("run", type=Path, help="a run directory with raw fields ([raw] in the scene)")
    p.add_argument("--out", type=Path, help="where to write (default: <run>/renders)")
    p.add_argument("--scene", type=Path, help="take the [[images]] of this scene file instead")
    p.add_argument("--field", help="draw this field instead (color, density, vorticity, ...)")
    p.add_argument("--name", help="the image's name (default: the field)")
    p.add_argument("--palette", help="palette name, or colors separated by commas")
    p.add_argument("--vmin", type=float)
    p.add_argument("--vmax", type=float)
    p.add_argument("--bits", type=int, choices=[8, 16])
    p.add_argument("--downsample", type=int)
    p.add_argument("--quiet", action="store_true")

    p = sub.add_parser("preview", help="run a scene live in a window, with mouse brushes")
    _scene_args(p)
    p.add_argument("--image", help="the [[images]] name to show first")
    _backend_args(p)

    p = sub.add_parser("check", help="read a scene and print it with every default filled in")
    _scene_args(p)

    sub.add_parser("list", help="list the recipes, palettes and kinds of block")
    return ap


def _load(args):
    from .scenefile import Scene

    return Scene.from_file(args.scene, overrides=args.set, n=args.n, seed=args.seed)


def _backend(args) -> dict:
    return {"backend": args.backend, "device": args.device, "dtype": args.dtype}


def _run(args) -> int:
    from .runs import Run, default_directory

    scene = _load(args)
    if args.until is not None:
        scene = scene.with_until(args.until)  # the frames as far apart as in the file
    out = args.out or default_directory(args.scene)
    run = Run.create(scene, out, scene_file=args.scene, command=sys.argv, **_backend(args))
    print(f"vicflow {__version__}: {args.scene} -> {out}", flush=True)
    print(_describe(run), flush=True)
    return _go(run, args.quiet)


def _describe(run) -> str:
    sim, env = run.sim, run.info["environment"]
    g = sim.grid
    device = env["device"] + (f" ({env['gpu']})" if "gpu" in env else "")
    kernel = f", kernel {env['fused_kernel']}" if env.get("fused_kernel") else ""
    return (
        f"grid {g.nx} x {g.ny} ({g.x_boundary}, {g.y_boundary}), seed {run.scene.seed}, "
        f"{env['backend']} on {device}, {env['dtype']}{kernel}"
    )


def _go(run, quiet: bool) -> int:
    from .solver import SimulationDiverged

    try:
        run.go(progress=None if quiet else (lambda line: print(line, flush=True)))
    except SimulationDiverged as e:
        print(f"vicflow: the run blew up: {e}", file=sys.stderr)
        print(f"the last checkpoint is in {run.directory / 'checkpoints'}", file=sys.stderr)
        return EXIT_DIVERGED
    except KeyboardInterrupt:
        print(f"\ninterrupted: `vicflow resume {run.directory}` goes on", file=sys.stderr)
        return EXIT_INTERRUPTED
    print(f"done: {run.directory}", flush=True)
    return 0


def _resume(args) -> int:
    from .runs import Run

    run = Run.resume(args.run, until=args.until, **_backend(args))
    # nothing left to run: say so and change nothing, unless the run is not marked
    # finished yet (stopped after its last checkpoint): go() then marks it
    if run.resumed_at >= run.last_frame() and (
        args.until is not None or run.info["status"] == "finished"
    ):
        _nothing_to_resume(args.run, run, args.until)
        return 0
    print(f"resuming {args.run} at t = {run.sim.time:.6g} to {run.info['until']}", flush=True)
    print(_describe(run), flush=True)
    return _go(run, args.quiet)


def _nothing_to_resume(directory: Path, run, until: float | None) -> None:
    """Say why ``resume`` runs nothing, and how to run further."""
    time = run.sim.time
    if until is not None:
        lines = [
            f"vicflow: nothing to resume: --until {until:.15g} is not after the last "
            f"checkpoint of {directory}, at t = {time:.6g}.",
            "Give a later time, or no --until to run to the run's end "
            f"(t = {run.info['until']:.15g} before this command).",
        ]
    else:
        end = run.info["until"]
        later = None
        try:  # the end the scene file asks for, if an earlier --until made the run shorter
            with open(directory / "scene.toml", "rb") as f:
                later = tomllib.load(f).get("run", {}).get("until")
        except (OSError, tomllib.TOMLDecodeError):
            pass
        if isinstance(later, bool) or not isinstance(later, (int, float)) or later <= end:
            later = None
        lines = [
            f"vicflow: nothing to resume: {directory} ends at t = {end:.15g}, "
            f"and its last checkpoint is at t = {time:.6g}.",
            f"To run it further, give a later end: vicflow resume {directory} --until "
            + (f"{later:.15g}" if later is not None else f"T, with T after {end:.15g}"),
        ]
        if later is not None:
            lines.append(
                f"(its scene.toml ends at {later:.15g}; an earlier --until set this "
                f"run's end to {end:.15g}.)"
            )
    lines.append(f"See {DOCS_RUN_DIRECTORY}")
    print("\n".join(lines), file=sys.stderr)


def _render(args) -> int:
    from .runs import render_run
    from .scenefile import Scene, SceneError, image_specs

    run_scene = Scene.from_file(args.run / "scene.json")
    images = None
    if args.scene is not None:
        images = Scene.from_file(args.scene).spec["images"]
    if args.field is not None:
        table = {"field": args.field}
        for key in ("name", "vmin", "vmax", "bits", "downsample"):
            if getattr(args, key) is not None:
                table[key] = getattr(args, key)
        if args.palette is not None:
            colors = args.palette.split(",")
            table["palette"] = colors[0] if len(colors) == 1 else colors
        images = image_specs([table], run_scene.spec)
    else:
        alone = [
            k
            for k in ("name", "palette", "vmin", "vmax", "bits", "downsample")
            if getattr(args, k) is not None
        ]
        if alone:
            raise SceneError(f"--{alone[0]} goes with --field: it sets the image --field draws")
    quiet = args.quiet
    count = render_run(
        args.run, images, args.out, progress=None if quiet else (lambda s: print(s, flush=True))
    )
    print(f"{count} images written to {args.out or args.run / 'renders'}", flush=True)
    return 0


def _preview(args) -> int:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print('vicflow preview needs matplotlib: pip install "vicflow[preview]"', file=sys.stderr)
        return EXIT_SCENE
    from .preview import Preview

    scene = _load(args)
    preview = Preview(scene, n=args.n, image=args.image, **_backend(args))
    from .preview import HELP

    print("mouse: drag to push, 2 to paint, 3 to spin (right button: the other way)")
    print(HELP, flush=True)
    preview.show()
    return 0


def _check(args) -> int:
    from .runs import _strip_none

    scene = _load(args)
    print(json.dumps(_strip_none(scene.spec), indent=2))
    return 0


def _list(args) -> int:
    from . import palettes, recipes
    from .scenefile import IMAGE_FIELDS, KINDS, _signature

    print("recipes:", ", ".join(f"{k} (t = {v})" for k, v in recipes.DURATIONS.items()))
    print("palettes:", ", ".join(palettes.names()))
    print("image fields:", ", ".join(IMAGE_FIELDS))
    print("kinds of block:")
    for kind in KINDS:
        required, optional, seeded = _signature(kind)
        args_ = ", ".join([*required, *(f"[{o}]" for o in optional)])
        if kind == "python":
            args_ += ", [its own arguments]"
        print(f"  {kind}: {args_}" + ("  (seeded)" if seeded else ""))
    return 0


COMMANDS = {
    "run": _run,
    "resume": _resume,
    "render": _render,
    "preview": _preview,
    "check": _check,
    "list": _list,
}


def main(argv: list[str] | None = None) -> int:
    from .scenefile import SceneError

    args = _parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except SceneError as e:
        print(f"vicflow: {e}", file=sys.stderr)
        return EXIT_SCENE
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())

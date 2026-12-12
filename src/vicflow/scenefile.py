"""Scene files: a whole run described in a TOML file.

A scene file says what to simulate (a recipe, or initial fields built from
the blocks of :mod:`vicflow.scenes`, or a Python function), how (the
parameters of :class:`~vicflow.Simulation`), what is added during the run
(sources, particles) and what to write (images, raw fields, checkpoints).
``vicflow run scene.toml`` runs it into a directory that records where
everything came from (see :mod:`vicflow.runs`); ``vicflow preview
scene.toml`` shows it live. From Python::

    scene = Scene.from_file("stripes.toml", n=256)
    sim = scene.simulation(backend="torch")
    sim.run_until(1.0, callback=scene.release())  # the particles' schedule, if any

A minimal scene::

    n = 1024
    seed = 19

    [recipe]
    name = "stripes"
    palette = "dusk"

    [run]
    until = 6.0
    frames = 120

and one built from blocks, without a recipe::

    n = 1024
    seed = 1

    [grid]
    aspect = 2.0              # width over height
    y = "wall"                # x stays periodic

    [simulation]
    viscosity = "2e-3 h"      # h: the cell size, so the scene scales with n
    density_diffusivity = "1e-3 h"

    [density]
    kind = "interface"        # tanh((y - line) / thickness), +1 above
    position = 0.25
    thickness = 0.003
    amplitude = 0.003

    [color]
    kind = "bands"
    palette = "dusk"

    [run]
    until = 3.0

See ``docs/scene-files.md`` for every key. Lengths are in domain units (the
longer side is 1) and random patterns depend on the seed only, so ``n``
changes the resolution and nothing else: ``vicflow run scene.toml --n 256``
previews a 4096 scene. A scene file can run Python code (``python =``,
``function =``): only run scene files you trust.

This module is experimental: the format may still change between minor
versions; files say which version they follow (``vicflow = 1``, the
default), and later versions will read older files.
"""

from __future__ import annotations

import copy
import difflib
import importlib
import importlib.util
import inspect
import math
import re
import secrets
import sys
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from . import particles as particles_module
from . import recipes, scenes, sources
from .grid import Grid
from .image import read_color, read_image
from .palettes import _parse as parse_color
from .palettes import get as get_palette

FORMAT_VERSION = 1

# the seed of a block is derived from the scene's seed and these keys (the
# recipes use scenes._RECIPES = 3): adding a block never changes the others'
_SCENE_FILE = 4
_FIELD_KEYS = {"vorticity": 1, "density": 2, "color": 3, "obstacle": 4}
_SOURCE_KEY, _PARTICLE_KEY = 5, 6

FIELDS = ("vorticity", "density", "color", "obstacle")
IMAGE_FIELDS = ("color", "density", "vorticity", "speed", "obstacle", "trails")
# Simulation's parameters a scene file may set, and those given in cell sizes ("2e-3 h")
SIMULATION_KEYS = (
    "viscosity",
    "dt",
    "density_diffusivity",
    "diffusivity",  # density_diffusivity's name before vicflow 1.0, still read
    "color_diffusivity",
    "buoyancy",
    "gravity",
    "freestream",
    "poisson",
    "time_order",
    "vic2d_mean_flow",
    "limiter",
    "courant",
    "check_finite_every",
)
_IN_CELLS = ("viscosity", "dt", "density_diffusivity", "diffusivity", "color_diffusivity")
# the defaults of a scene without a recipe, those of the recipes
DEFAULT_SIMULATION = {"viscosity": "1e-3 h", "dt": 0.005, "courant": recipes.COURANT}
DEFAULT_N = 1024
DEFAULT_FRAMES = 100
# image ranges by field; None: fixed by the first frame where the field is not zero
DEFAULT_RANGES = {
    "color": (0.0, 1.0),
    "density": (-1.0, 1.0),
    "obstacle": (0.0, 1.0),
    "trails": (0.0, 1.0),
    "vorticity": None,
    "speed": None,
}
GRAY = ["#000000", "#ffffff"]
DIVERGING = ["#1f3d7a", "#f2efe8", "#8c2a22"]
DEFAULT_PALETTES = {"vorticity": DIVERGING}


class SceneError(ValueError):
    """A scene file that cannot be read: the message says where and why."""


_MISSING = object()


class _Table:
    """A TOML table being read: typed access, and an error for the keys left unread."""

    def __init__(self, data, where: str) -> None:
        if not isinstance(data, Mapping):
            raise SceneError(f"{where} must be a table, got {_describe(data)}")
        self.data = dict(data)
        self.where = where
        self.read: set[str] = set()

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def get(self, key: str, default=_MISSING, convert: Callable | None = None):
        self.read.add(key)
        if key not in self.data:
            if default is _MISSING:
                raise SceneError(f"{self.where}: missing {key!r}")
            return default
        value = self.data[key]
        return value if convert is None else convert(value, f"{self.where}.{key}")

    def rest(self) -> dict:
        """The keys not read yet (passed on as keyword arguments), now read."""
        out = {k: v for k, v in self.data.items() if k not in self.read}
        self.read.update(out)
        return out

    def done(self, known=()) -> None:
        """Raise on a key not read, suggesting the closest of those read or ``known``."""
        unknown = [k for k in self.data if k not in self.read]
        if unknown:
            key = unknown[0]
            close = difflib.get_close_matches(key, [*self.read, *known], n=1)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            raise SceneError(f"{self.where}: unknown key {key!r}{hint}")


def _describe(value) -> str:
    return f"{type(value).__name__} {value!r}" if not isinstance(value, Mapping) else "a table"


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SceneError(f"{where} must be a number, got {_describe(value)}")
    return float(value)


def _positive(value, where: str) -> float:
    v = _number(value, where)
    if not (v > 0 and math.isfinite(v)):
        raise SceneError(f"{where} must be positive, got {value!r}")
    return v


def _integer(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SceneError(f"{where} must be an integer, got {_describe(value)}")
    return value


def _count(value, where: str) -> int:
    v = _integer(value, where)
    if v < 0:
        raise SceneError(f"{where} must be at least 0, got {v}")
    return v


def _string(value, where: str) -> str:
    if not isinstance(value, str):
        raise SceneError(f"{where} must be a string, got {_describe(value)}")
    return value


def _numbers(value, where: str) -> list[float]:
    if not isinstance(value, list):
        raise SceneError(f"{where} must be a list of numbers, got {_describe(value)}")
    return [_number(v, f"{where}[{i}]") for i, v in enumerate(value)]


def _choice(*options):
    def check(value, where):
        if value not in options:
            raise SceneError(f"{where} must be one of {list(options)}, got {value!r}")
        return value

    return check


def _color(value, where: str) -> list[float]:
    try:
        return [float(c) for c in parse_color(value)]
    except (ValueError, TypeError) as e:
        raise SceneError(f"{where}: {e}") from None


def _palette(value, where: str):
    """A palette name or a list of colors (checked, kept as written)."""
    try:
        get_palette(value)
    except (ValueError, TypeError, KeyError) as e:
        raise SceneError(f"{where}: {e}") from None
    return value


_CELLS = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)?\s*\*?\s*h\s*$")


def _in_cells(value, where: str):
    """A number, or a string ``"<k> h"`` (k cell sizes), kept as written."""
    if isinstance(value, str):
        if not _CELLS.match(value):
            raise SceneError(f"{where} must be a number or a multiple of h like '2e-3 h'")
        return value
    return _number(value, where)


def cells_value(value, h: float) -> float:
    """The value of a number or of ``"<k> h"`` for a cell size ``h``."""
    if isinstance(value, str):
        k = _CELLS.match(value).group(1)
        return (1.0 if k is None else float(k)) * h
    return float(value)


def _seed(value, where: str) -> int:
    v = _integer(value, where)
    if v < 0:
        raise SceneError(f"{where} must be at least 0, got {v}")
    return v


# --- the blocks of a field ---------------------------------------------------


def _constant(grid: Grid, value: float = 1.0) -> np.ndarray:
    """A uniform field."""
    return np.full(grid.shape, float(value))


def _layers(
    grid: Grid,
    count: int,
    *,
    values=None,
    edges=None,
    axis: int = 1,
    wavy: float = 0.0,
    modes=(3, 24),
    seed=None,
) -> np.ndarray:
    """``count`` layers with the given ``values`` (default: -1 to 1, bottom to top)."""
    index = scenes.layers(
        grid, count, edges=edges, axis=axis, wavy=wavy, modes=tuple(modes), seed=seed
    )
    vals = np.linspace(-1.0, 1.0, count) if values is None else np.asarray(values, dtype=float)
    if vals.shape != (count,):
        raise ValueError(f"values must have {count} numbers, one per layer, got {len(vals)}")
    return vals[index]


def _interface(
    grid: Grid,
    position: float,
    thickness: float,
    *,
    amplitude: float = 0.0,
    modes=(3, 24),
    axis: int = 1,
    seed=None,
) -> np.ndarray:
    """``tanh(distance / thickness)`` across a wavy line: -1 below (or left), +1 above."""
    if not thickness > 0:
        raise ValueError(f"thickness must be positive, got {thickness!r}")
    line = scenes.interface(grid, position, amplitude, modes=tuple(modes), axis=axis, seed=seed)
    x, y = grid.coords()
    if axis == 1:
        return np.tanh((y - line[:, None]) / thickness)
    return np.tanh((x - line[None, :]) / thickness)


def _image(grid: Grid, path: str, *, vmin: float = 0.0, vmax: float = 1.0) -> np.ndarray:
    """A PNG resampled to the grid: its brightness, or its colors in a color field."""
    raise AssertionError("evaluated by _evaluate")  # pragma: no cover


def _luminance(grid: Grid, *, contrast: float = 4.0) -> np.ndarray:
    """The density of :func:`vicflow.scenes.density_from_luminance` of the color field."""
    raise AssertionError("evaluated by _evaluate")  # pragma: no cover


def _python(grid: Grid, function: str, **kwargs) -> np.ndarray:
    """``function(grid, seed=..., **kwargs)`` from a Python file or module."""
    raise AssertionError("evaluated by _evaluate")  # pragma: no cover


KINDS: dict[str, Callable] = {
    "constant": _constant,
    "noise": scenes.noise,
    "turbulence": scenes.turbulence,
    "vortex": scenes.vortex,
    "dipole": scenes.dipole,
    "shear_layer": scenes.shear_layer,
    "disk": scenes.disk,
    "interface": _interface,
    "layers": _layers,
    "bands": scenes.bands,
    "stripes": scenes.stripes,
    "image": _image,
    "luminance": _luminance,
    "python": _python,
}
"""The kinds of block, and the function each calls (its arguments are the block's keys)."""

# keys every block may have, besides its function's arguments
_BLOCK_KEYS = ("kind", "factor", "offset", "op", "color", "seed")
_COLORED = ("bands", "stripes")  # kinds that give an RGB field


def _signature(kind: str) -> tuple[list[str], list[str], bool]:
    """The required and optional arguments of a kind, and whether it takes a seed."""
    params = list(inspect.signature(KINDS[kind]).parameters.values())[1:]  # not the grid
    required = [
        p.name for p in params if p.default is inspect.Parameter.empty and p.kind != p.VAR_KEYWORD
    ]
    optional = [
        p.name
        for p in params
        if p.default is not inspect.Parameter.empty and p.name != "seed" and p.kind != p.VAR_KEYWORD
    ]
    return required, optional, any(p.name == "seed" for p in params)


def _vector(value, where: str) -> list[float]:
    v = _numbers(value, where)
    if len(v) != 2:
        raise SceneError(f"{where} must be two numbers [x, y], got {value!r}")
    return v


def _optional_count(value, where: str) -> int:
    return _count(value, where)


_SIMULATION_CHECKS = {
    "viscosity": _in_cells,
    "dt": _in_cells,
    "density_diffusivity": _in_cells,
    "diffusivity": _in_cells,
    "color_diffusivity": _in_cells,
    "buoyancy": _number,
    "gravity": _vector,
    "freestream": _vector,
    "poisson": _choice("fd2", "spectral"),
    "time_order": _choice(1, 2),
    "vic2d_mean_flow": lambda v, w: _bool(v, w),
    "limiter": _choice("none", "scalars", "all"),
    "courant": _positive,
    "check_finite_every": _optional_count,
}


def _blocks(value, where: str, scene: _Resolver) -> list[dict]:
    """A field: one block (a table) or a list of them, checked."""
    if isinstance(value, Mapping):
        value = [value]
    if not isinstance(value, list) or not value:
        raise SceneError(f"{where} must be a table or a list of tables (blocks)")
    out = []
    for i, data in enumerate(value):
        here = f"{where}[{i}]" if len(value) > 1 else where
        t = _Table(data, here)
        kind = t.get("kind", convert=_choice(*KINDS))
        block = {"kind": kind}
        required, optional, _ = _signature(kind)
        for name in required:
            block[name] = t.get(name)
        for name in optional:
            if name in t:
                block[name] = t.get(name)
        if kind == "python":
            block["function"] = scene.code(_string(block["function"], f"{here}.function"), here)
            block.update(t.rest())  # the function's own arguments
        if kind == "image":
            block["path"] = scene.file(_string(block["path"], f"{here}.path"), here)
        for name in ("palette",):
            if name in block:
                block[name] = _palette(block[name], f"{here}.{name}")
        block["factor"] = t.get("factor", 1.0, _number)
        block["offset"] = t.get("offset", 0.0, _number)
        block["op"] = t.get("op", "add", _choice("add", "multiply"))
        if "color" in t:
            block["color"] = t.get("color", convert=_color)
        if "seed" in t:
            block["seed"] = t.get("seed", convert=_seed)
        t.done()
        if i == 0 and block["op"] == "multiply":
            raise SceneError(f"{here}: the first block cannot multiply (there is nothing yet)")
        if kind in _COLORED and "color" in block:
            raise SceneError(f"{here}: a {kind} block is colored already, it takes no 'color'")
        out.append(block)
    return out


# --- loading Python code ------------------------------------------------------

_MODULES: dict[str, object] = {}


def load_function(ref: str, base: Path) -> Callable:
    """``"file.py:name"`` (relative to ``base``) or ``"package.module:name"``."""
    module_name, sep, name = ref.rpartition(":")
    if not sep or not module_name or not name:
        raise SceneError(f"expected 'file.py:function' or 'module:function', got {ref!r}")
    if module_name.endswith(".py"):
        path = (base / module_name).resolve()
        key = str(path)
        if key not in _MODULES:
            if not path.is_file():
                raise SceneError(f"{ref}: no such file {path}")
            spec = importlib.util.spec_from_file_location(f"_vicflow_scene_{len(_MODULES)}", path)
            module = importlib.util.module_from_spec(spec)
            sys.path.insert(0, str(path.parent))  # its own imports
            bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__
            # the modules next to it are its own: not those of the same name another
            # scene (or the caller) imported before, nor left for the next one
            neighbours = {m.stem for m in path.parent.glob("*.py")}
            saved = {n: sys.modules.pop(n) for n in neighbours if n in sys.modules}
            try:
                spec.loader.exec_module(module)
            except (ImportError, SyntaxError) as e:
                raise SceneError(f"{ref}: {type(e).__name__}: {e}") from None
            finally:
                sys.path.remove(str(path.parent))
                sys.dont_write_bytecode = bytecode
                for n in neighbours:
                    sys.modules.pop(n, None)
                sys.modules.update(saved)
            _MODULES[key] = module
        module = _MODULES[key]
    else:
        try:
            module = importlib.import_module(module_name)
        except ImportError as e:
            raise SceneError(f"{ref}: {e}") from None
    try:
        return getattr(module, name)
    except AttributeError:
        raise SceneError(f"{ref}: {module_name} has no {name!r}") from None


# --- resolving a scene: checked, with every default filled in ---------------


class _Resolver:
    def __init__(self, base: Path) -> None:
        self.base = base
        self.files: list[str] = []  # files the scene reads, as written in the spec

    def file(self, path: str, where: str) -> str:
        if not (self.base / path).is_file():
            raise SceneError(f"{where}: no such file {path!r} (relative to {self.base})")
        self.files.append(path)
        return path

    def code(self, ref: str, where: str) -> str:
        module, sep, _ = ref.rpartition(":")
        if module.endswith(".py"):
            self.file(module, where)
        return ref


def _set(data: dict, key: str, value) -> None:
    """``data[a][b] = value`` for ``key = "a.b"``; numbers index lists."""
    parts = key.split(".")
    node = data
    for i, part in enumerate(parts[:-1]):
        nxt = parts[i + 1]
        if isinstance(node, list):
            node = node[int(part)]
        else:
            if part not in node:
                node[part] = [] if nxt.isdigit() else {}
            node = node[part]
    last = parts[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def parse_override(text: str) -> tuple[str, object]:
    """``"key.path=value"``, the value read as TOML (a string if it is not)."""
    key, sep, value = text.partition("=")
    key = key.strip()
    if not sep or not key:
        raise SceneError(f"expected key=value, got {text!r}")
    try:
        parsed = tomllib.loads(f"v = {value}")["v"]
    except tomllib.TOMLDecodeError:
        parsed = value.strip()
    return key, parsed


TOP_KEYS = (
    "vicflow",
    "title",
    "n",
    "seed",
    "recipe",
    "grid",
    "simulation",
    *FIELDS,
    "sources",
    "particles",
    "trails",
    "run",
    "images",
    "raw",
    "preview",
)


def resolve(data: Mapping, base: Path, where: str = "scene") -> tuple[dict, list[str]]:
    """A scene's dict checked and completed: the spec, and the files it reads."""
    r = _Resolver(base)
    t = _Table(data, where)
    spec: dict = {}
    version = t.get("vicflow", FORMAT_VERSION, _integer)
    if version > FORMAT_VERSION:
        raise SceneError(
            f"{where} follows version {version} of the scene format, this vicflow reads up to "
            f"{FORMAT_VERSION}: upgrade vicflow"
        )
    spec["vicflow"] = FORMAT_VERSION
    if "title" in t:
        spec["title"] = t.get("title", convert=_string)
    n = t.get("n", DEFAULT_N, _integer)
    if n < 4:
        raise SceneError(f"{where}.n must be at least 4, got {n}")
    spec["n"] = n
    seed = t.get("seed", None)
    # a seed left out is drawn here, short enough to type, and recorded with the run
    spec["seed"] = secrets.randbelow(10**9) if seed is None else _seed(seed, f"{where}.seed")

    if "recipe" in t:
        rt = _Table(t.get("recipe"), "[recipe]")
        if ("name" in rt) == ("python" in rt):
            raise SceneError("[recipe] needs a name (a built-in recipe) or python = 'file.py:f'")
        recipe = {}
        if "name" in rt:
            recipe["name"] = rt.get("name", convert=_choice(*recipes.DURATIONS))
        else:
            recipe["python"] = r.code(rt.get("python", convert=_string), "[recipe]")
        recipe.update(rt.rest())  # the recipe's own arguments
        if "palette" in recipe:
            _palette(recipe["palette"], "[recipe].palette")
        spec["recipe"] = recipe
        if "grid" in t:
            raise SceneError("a recipe makes its own grid: remove [grid]")
    else:
        gt = _Table(t.get("grid", {}), "[grid]")
        boundary = _choice("periodic", "wall", "open")
        spec["grid"] = {
            "aspect": gt.get("aspect", 1.0, _positive),
            "x": gt.get("x", "periodic", boundary),
            "y": gt.get("y", "periodic", boundary),
        }
        gt.done()

    st = _Table(t.get("simulation", {}), "[simulation]")
    sim = {}
    for key in SIMULATION_KEYS:
        if key in st:
            sim[key] = st.get(key, convert=_SIMULATION_CHECKS.get(key))
    st.done(SIMULATION_KEYS)
    if "diffusivity" in sim:
        if "density_diffusivity" in sim:
            raise SceneError(
                "[simulation]: diffusivity is the old name of density_diffusivity: give one"
            )
        sim["density_diffusivity"] = sim.pop("diffusivity")
    if "recipe" not in spec:
        sim = {**DEFAULT_SIMULATION, **sim}
    spec["simulation"] = sim

    for field in FIELDS:
        if field in t:
            spec[field] = _blocks(t.get(field), f"[{field}]", r)
            for i, b in enumerate(spec[field]):
                if b["kind"] == "luminance" and field != "density":
                    raise SceneError(f"[{field}]: luminance blocks make a density")
                if field != "color" and (b["kind"] in _COLORED or "color" in b):
                    raise SceneError(f"[{field}][{i}]: a {field} is a scalar field, not colored")
    if "luminance" in [b["kind"] for b in spec.get("density", [])] and not (
        "color" in spec or "recipe" in spec
    ):
        raise SceneError("[density]: a luminance block needs a color field")

    for key, field in (("density_diffusivity", "density"), ("buoyancy", "density")):
        if key in sim and not _has(spec, field):
            raise SceneError(f"[simulation].{key} needs a {field} field")
    if "color_diffusivity" in sim and not _has(spec, "color"):
        raise SceneError("[simulation].color_diffusivity needs a color field")
    spec["sources"] = [
        _source(s, f"[[sources]][{i}]", r) for i, s in enumerate(t.get("sources", []))
    ]
    for i, s in enumerate(spec["sources"]):
        if s.get("field", "vorticity") != "vorticity" and not _has(spec, s["field"]):
            raise SceneError(f"[[sources]][{i}] changes the {s['field']}: the scene has none")
    if "particles" in t:
        spec["particles"] = _particles(t.get("particles"), r, spec)
    if "gravity" in sim and not _has(spec, "density") and "particles" not in spec:
        if tuple(float(g) for g in sim["gravity"]) == (0.0, -1.0):
            # its default value: vicflow 0.4 accepted it without a density, and it
            # has no effect there
            del sim["gravity"]
        else:
            raise SceneError("[simulation].gravity needs a density field or [particles]")
    if "trails" in t:
        if "particles" not in spec:
            raise SceneError("[trails] needs [particles]")
        spec["trails"] = _trails(t.get("trails"))
    spec["run"] = _run(t.get("run", {}), spec)
    images = t.get("images", None)
    spec["images"] = _images(images, spec)
    if "raw" in t:
        spec["raw"] = _raw(t.get("raw"), spec)
    spec["preview"] = _preview(t.get("preview", {}), spec)
    t.done(TOP_KEYS)
    return spec, r.files


def _source(data, where: str, r: _Resolver) -> dict:
    t = _Table(data, where)
    kind = t.get("kind", convert=_choice("rate", "impulse", "noise", "suppress", "relax"))
    s: dict = {"kind": kind}
    field = _choice(*sources.FIELDS)
    if kind in ("rate", "impulse", "relax"):
        s["field"] = t.get("field", convert=field)
    if kind == "rate":
        s["rate"] = _blocks(t.get("rate"), f"{where}.rate", r)
    elif kind == "impulse":
        s["amount"] = _blocks(t.get("amount"), f"{where}.amount", r)
        s["at"] = t.get("at", convert=_number)
    elif kind == "noise":
        s["amplitude"] = t.get("amplitude", convert=_number)
        s["field"] = t.get("field", "vorticity", field)
        if "seed" in t:
            s["seed"] = t.get("seed", convert=_seed)
    elif kind == "suppress":
        s["coefficient"] = t.get("coefficient", convert=_number)
    else:
        s["target"] = _blocks(t.get("target"), f"{where}.target", r)
        s["rate"] = t.get("rate", convert=_number)
        if "where" in t:
            s["where"] = _blocks(t.get("where"), f"{where}.where", r)
    if kind != "impulse":
        s["start"] = t.get("start", 0.0, _number)
        if "end" in t:
            s["end"] = t.get("end", convert=_number)
            if not s["start"] <= s["end"]:
                raise SceneError(f"{where}: start {s['start']} is after end {s['end']}")
    t.done()
    for key in ("rate", "amount", "target", "where"):
        for b in s.get(key, []) if isinstance(s.get(key), list) else []:
            if b["kind"] == "luminance":
                raise SceneError(f"{where}.{key}: luminance blocks only make initial densities")
    return s


def _particles(data, r: _Resolver, spec: dict) -> dict:
    t = _Table(data, "[particles]")
    p: dict = {"count": t.get("count", 0, _count)}
    if "where" in t:
        p["where"] = _blocks(t.get("where"), "[particles].where", r)
    for name in particles_module.PER_PARTICLE:
        if name in t:
            p[name] = t.get(name, convert=_number)
    colors = [k for k in ("color", "palette", "colors_from") if k in t]
    if len(colors) > 1:
        raise SceneError(f"[particles]: give one of color, palette, colors_from, not {colors}")
    if "color" in t:
        p["color"] = t.get("color", convert=_color)
    if "palette" in t:
        p["palette"] = t.get("palette", convert=_palette)
        p["by"] = t.get("by", "y", _choice("x", "y"))
    if "colors_from" in t:
        source = t.get("colors_from", convert=_string)
        if source == "field" and not _has(spec, "color"):
            raise SceneError("[particles].colors_from = 'field' needs a color field")
        p["colors_from"] = (
            source if source == "field" else r.file(source, "[particles].colors_from")
        )
    if "release" in t:
        rt = _Table(t.get("release"), "[particles].release")
        times = rt.get("times", convert=_numbers)
        counts = rt.get("counts", convert=_numbers)
        rt.done()
        try:
            particles_module.Release(times, counts)
        except ValueError as e:
            raise SceneError(f"[particles].release: {e}") from None
        p["release"] = {"times": times, "counts": counts}
    t.done()
    if p["count"] == 0 and "release" not in p:
        raise SceneError("[particles] needs a count or a release schedule")
    return p


def _trails(data) -> dict:
    t = _Table(data, "[trails]")
    background = t.get("background", 0.0)
    trails = {
        "fade": t.get("fade", 100.0, _positive),
        "blur": t.get("blur", 0.0, _number),
        "background": (
            _number(background, "[trails].background")
            if not isinstance(background, (str, list))
            else _color(background, "[trails].background")
        ),
        "obstacle_shade": t.get("obstacle_shade", 1.0, _number),
        "draws": t.get("draws", 10, _integer),
        "strength": t.get("strength", 1.0, _number),
        "speed_power": t.get("speed_power", 1.0, _number),
    }
    if trails["draws"] < 1:
        raise SceneError("[trails].draws must be at least 1 (per frame)")
    t.done()
    return trails


def _run(data, spec: dict) -> dict:
    t = _Table(data, "[run]")
    run: dict = {}
    if "until" in t:
        run["until"] = t.get("until", convert=_positive)
    elif "name" in spec.get("recipe", {}):
        run["until"] = recipes.DURATIONS[spec["recipe"]["name"]]
    else:
        raise SceneError("[run]: missing 'until', the time to run to")
    if "frames" in t and "interval" in t:
        raise SceneError("[run]: give frames or interval, not both")
    if "interval" in t:
        run["interval"] = t.get("interval", convert=_positive)
    else:
        frames = t.get("frames", DEFAULT_FRAMES, _integer)
        if frames < 1:
            raise SceneError("[run].frames must be at least 1")
        run["interval"] = run["until"] / frames
    run["backend"] = t.get("backend", "auto", _choice("auto", "torch", "numpy"))
    if "device" in t:
        run["device"] = t.get("device", convert=_string)
    if "dtype" in t:
        run["dtype"] = t.get("dtype", convert=_choice("float32", "float64"))
    run["checkpoint_every"] = t.get("checkpoint_every", 10, _count)
    run["keep_checkpoints"] = t.get("keep_checkpoints", False, _bool)
    t.done()
    return run


def _bool(value, where: str) -> bool:
    if not isinstance(value, bool):
        raise SceneError(f"{where} must be true or false, got {_describe(value)}")
    return value


def _has(spec: dict, field: str) -> bool:
    """Whether the scene's simulation has the field (a recipe's, as far as known)."""
    if field in ("vorticity", "speed"):
        return True
    if field == "trails":
        return "trails" in spec
    if field in spec:
        return True
    recipe = spec.get("recipe", {})
    if "python" in recipe:
        return field != "obstacle"  # unknown until it runs: checked then
    name = recipe.get("name")
    return (
        field == "color"
        and name is not None
        or (field == "density" and name in ("stripes", "rayleigh_taylor"))
    )


def image_specs(data, spec: dict) -> list[dict]:
    """``[[images]]`` tables checked and completed, for a scene's ``spec``."""
    return _images(data, spec)


def _images(data, spec: dict) -> list[dict]:
    if data is None:
        first = next(f for f in ("trails", "color", "density", "vorticity") if _has(spec, f))
        data = [{"field": first}]
    if isinstance(data, Mapping):
        data = [data]
    if not isinstance(data, list):
        raise SceneError("[[images]] must be a list of tables")
    images, names = [], set()
    for i, d in enumerate(data):
        where = f"[[images]][{i}]"
        t = _Table(d, where)
        field = t.get("field", convert=_choice(*IMAGE_FIELDS))
        if not _has(spec, field):
            raise SceneError(f"{where}: this scene has no {field} field")
        name = t.get("name", field, _string)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in names:
            raise SceneError(f"{where}: name {name!r} must be unique, letters, digits, _ . -")
        names.add(name)
        image = {"name": name, "field": field}
        palette = t.get("palette", None, _palette)
        if palette is None and field not in ("color", "trails"):
            palette = DEFAULT_PALETTES.get(field, GRAY)
        if palette is not None:
            image["palette"] = palette
        default = DEFAULT_RANGES[field]
        if ("vmin" in t) != ("vmax" in t):
            raise SceneError(f"{where}: give both vmin and vmax, or neither")
        if "vmin" in t:
            image["vmin"] = t.get("vmin", convert=_number)
            image["vmax"] = t.get("vmax", convert=_number)
        elif default is not None:
            image["vmin"], image["vmax"] = default
        if "vmin" in image and image["vmin"] == image["vmax"]:
            raise SceneError(f"{where}: vmin and vmax must differ")
        image["bits"] = t.get("bits", 8, _choice(8, 16))
        image["every"] = t.get("every", 1, _integer)
        image["downsample"] = t.get("downsample", 1, _integer)
        if image["every"] < 1 or image["downsample"] < 1:
            raise SceneError(f"{where}: every and downsample must be at least 1")
        t.done()
        images.append(image)
    return images


def _raw(data, spec: dict) -> dict:
    t = _Table(data, "[raw]")
    used = list(dict.fromkeys(i["field"] for i in spec["images"]))
    fields = t.get("fields", used)
    if not isinstance(fields, list) or not fields:
        raise SceneError("[raw].fields must be a list of field names")
    for f in fields:
        _choice(*IMAGE_FIELDS)(f, "[raw].fields")
        if not _has(spec, f):
            raise SceneError(f"[raw].fields: this scene has no {f} field")
    raw = {
        "fields": list(dict.fromkeys(fields)),
        "dtype": t.get("dtype", "float32", _choice("float32", "float16")),
        "every": t.get("every", 1, _integer),
    }
    if raw["every"] < 1:
        raise SceneError("[raw].every must be at least 1")
    t.done()
    return raw


def _preview(data, spec: dict) -> dict:
    t = _Table(data, "[preview]")
    preview = {
        "n": t.get("n", min(spec["n"], 512), _integer),
        "image": t.get("image", spec["images"][0]["name"], _string),
        "brush_radius": t.get("brush_radius", 0.03, _positive),
        "brush_color": t.get("brush_color", [1.0, 1.0, 1.0], _color),
        "spin": t.get("spin", 50.0, _positive),
        "max_speed": t.get("max_speed", 2.0, _positive),
    }
    if "brush_density" in t:
        preview["brush_density"] = t.get("brush_density", convert=_number)
    if "brush_colors" in t:
        colors = t.get("brush_colors")
        if not isinstance(colors, list) or not colors:
            raise SceneError("[preview].brush_colors must be a list of colors")
        preview["brush_colors"] = [
            _color(c, f"[preview].brush_colors[{i}]") for i, c in enumerate(colors)
        ]
    if preview["n"] < 4:
        raise SceneError("[preview].n must be at least 4")
    if preview["image"] not in [i["name"] for i in spec["images"]]:
        raise SceneError(f"[preview].image: no image named {preview['image']!r}")
    t.done()
    return preview


# --- building -----------------------------------------------------------------


def _grid(spec: dict, n: int) -> Grid:
    g = spec["grid"]
    aspect = g["aspect"]
    if aspect >= 1:
        nx, ny = n, max(4, round(n / aspect))
    else:
        nx, ny = max(4, round(n * aspect)), n
    return Grid(nx, ny, g["x"], g["y"])


class Scene:
    """A scene file, read and checked: build its simulation, sources and particles.

    ``spec`` is the scene as a plain dict with every default filled in (what
    a run directory records as ``scene.json``), ``base`` the directory its
    relative paths start from, ``files`` the files it reads (images, Python
    code), as written in it.
    """

    def __init__(self, spec: dict, base: Path, files: list[str]) -> None:
        self.spec = spec
        self.base = Path(base)
        self.files = files
        self._where = None  # the particles' placement weights, and their grid

    @classmethod
    def from_dict(
        cls, data: Mapping, base: str | Path = ".", *, overrides=(), where: str = "scene", **top
    ) -> Scene:
        """A scene from a dict (a parsed TOML file).

        ``overrides`` are ``"key.path=value"`` strings or ``(key, value)``
        pairs applied first (``"simulation.viscosity=1e-7"``); ``n``,
        ``seed`` and the like as keywords set top-level keys.
        """
        data = copy.deepcopy(dict(data))
        for item in overrides:
            key, value = parse_override(item) if isinstance(item, str) else item
            try:
                _set(data, key, value)
            except IndexError:
                raise SceneError(f"cannot set {key}: the scene has no such item") from None
            except (ValueError, TypeError, AttributeError) as e:
                raise SceneError(f"cannot set {key}: {e}") from None
        for key, value in top.items():
            if value is not None:
                data[key] = value
        spec, files = resolve(data, Path(base), where)
        return cls(spec, Path(base), files)

    @classmethod
    def from_file(cls, path: str | Path, *, overrides=(), **top) -> Scene:
        """Read a scene file (TOML, or the ``scene.json`` of a run)."""
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as e:
            raise SceneError(f"cannot read {path}: {e.strerror}") from None
        if path.suffix == ".json":
            import json

            try:
                data = json.loads(text)
            except ValueError as e:
                raise SceneError(f"{path}: {e}") from None
        else:
            try:
                data = tomllib.loads(text)
            except tomllib.TOMLDecodeError as e:
                raise SceneError(f"{path}: {e}") from None
        return cls.from_dict(data, path.parent, overrides=overrides, where=str(path), **top)

    @property
    def n(self) -> int:
        return self.spec["n"]

    @property
    def seed(self) -> int:
        return self.spec["seed"]

    def with_until(self, until: float) -> Scene:
        """The same scene run to another time, its frames as far apart."""
        spec = copy.deepcopy(self.spec)
        spec["run"]["until"] = _positive(until, "until")
        return Scene(spec, self.base, self.files)

    def with_n(self, n: int) -> Scene:
        """The same scene at another resolution."""
        spec = copy.deepcopy(self.spec)
        spec["n"] = int(n)
        return Scene(spec, self.base, self.files)

    def _block_seed(self, block: dict, *key: int):
        return block["seed"] if "seed" in block else scenes._child(self.seed, _SCENE_FILE, *key)

    def _evaluate(self, block: dict, grid: Grid, seed, color, colored: bool) -> np.ndarray:
        kind = block["kind"]
        args = {k: v for k, v in block.items() if k not in _BLOCK_KEYS}
        if kind == "image":
            path = self.base / args["path"]
            lo, hi = args.get("vmin", 0.0), args.get("vmax", 1.0)
            if colored and "color" not in block:
                return read_color(path, vmin=lo, vmax=hi, grid=grid)
            img = read_image(path, grid=grid)
            if len(img) in (2, 4):
                img = img[:-1]
            value = img[0] if len(img) == 1 else scenes.luminance(img)
            return lo + (hi - lo) * value
        if kind == "luminance":
            if color is None or not isinstance(color, np.ndarray) or len(color) != 3:
                raise SceneError("a luminance block needs an RGB color field")
            return scenes.density_from_luminance(color, args.get("contrast", 4.0))
        if kind == "python":
            f = load_function(args.pop("function"), self.base)
            out = np.asarray(f(grid, seed=seed, **args), dtype=float)
            if out.shape[-2:] != grid.shape or out.ndim not in (2, 3):
                raise SceneError(
                    f"{block['function']} returned shape {out.shape}, grid is {grid.shape}"
                )
            return out
        f = KINDS[kind]
        for key in ("center", "modes", "width"):
            if key in args:
                args[key] = tuple(args[key])
        if _signature(kind)[2]:
            args["seed"] = seed
        return np.asarray(f(grid, **args), dtype=float)

    def field(
        self,
        blocks: list[dict],
        grid: Grid,
        key: tuple,
        *,
        color=None,
        colored: bool = False,
        where: str = "",
    ) -> np.ndarray:
        """The sum (or product) of the blocks on ``grid``; ``key`` derives their seeds.

        ``colored``: the color field, ``(channels, nx, ny)``. ``color``: the
        color field already built, for luminance blocks.
        """
        out = None
        for i, block in enumerate(blocks):
            here = f"{where}[{i}] ({block['kind']})".lstrip()
            try:
                seed = self._block_seed(block, *key, i)
                value = self._evaluate(block, grid, seed, color, colored)
            except SceneError:
                raise
            except (TypeError, ValueError, IndexError, KeyError) as e:
                raise SceneError(f"{here}: {type(e).__name__}: {e}") from None
            value = value * block["factor"] + block["offset"]
            if "color" in block:
                if value.ndim != 2:
                    raise SceneError(f"{here}: only a scalar block can be given a color")
                value = value[None] * np.asarray(block["color"])[:, None, None]
            if value.ndim == 3 and not colored:
                raise SceneError(f"{here}: a colored block in a scalar field")
            if out is None:
                out = np.array(np.broadcast_to(value, value.shape), dtype=float)
            elif block["op"] == "add":
                out = out + value
            else:
                out = out * value
        if colored and out.ndim == 2:
            out = out[None]
        return out

    def initial(self, n: int | None = None) -> dict:
        """The arguments of :class:`~vicflow.Simulation` (grid included), at ``n`` cells."""
        spec = self.spec
        n = spec["n"] if n is None else int(n)
        if "recipe" in spec:
            recipe = spec["recipe"]
            make = (
                getattr(recipes, recipe["name"])
                if "name" in recipe
                else load_function(recipe["python"], self.base)
            )
            options = {k: v for k, v in recipe.items() if k not in ("name", "python")}
            try:
                kwargs = dict(make(n, seed=self.seed, **options))
            except TypeError as e:
                raise SceneError(f"[recipe]: {e}") from None
            if not isinstance(kwargs.get("grid"), Grid) or "vorticity" not in kwargs:
                raise SceneError(
                    "[recipe]: a recipe must return a dict with a grid and a vorticity"
                )
        else:
            grid = _grid(spec, n)
            kwargs = {"grid": grid, "vorticity": np.zeros(grid.shape)}
        grid = kwargs["grid"]
        if "color" in spec:
            kwargs["color"] = self.field(
                spec["color"], grid, (_FIELD_KEYS["color"],), colored=True, where="[color]"
            )
        for name in ("vorticity", "density", "obstacle"):
            if name in spec:
                kwargs[name] = self.field(
                    spec[name],
                    grid,
                    (_FIELD_KEYS[name],),
                    color=kwargs.get("color"),
                    where=f"[{name}]",
                )
        for key, value in spec["simulation"].items():
            kwargs[key] = cells_value(value, grid.h) if key in _IN_CELLS else value
        for key in ("gravity", "freestream"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return kwargs

    def sources(self, grid: Grid, fields=None) -> list:
        """The sources of the run, built on ``grid``.

        ``fields``: the names of the simulation's fields, to check that the
        sources only change those.
        """
        out = []
        for i, s in enumerate(self.spec["sources"]):
            key = (_SOURCE_KEY, i)
            changed = "vorticity" if s["kind"] == "suppress" else s["field"]
            if fields is not None and changed not in fields:
                raise SceneError(f"[[sources]][{i}] changes the {changed}: the scene has none")

            def field(name, s=s, key=key):
                # a color source may be scalar (the same in every channel)
                colored = s.get("field") == "color" and name != "where"
                f = self.field(s[name], grid, (*key, _SOURCE_PARTS[name]), colored=colored)
                return f[0] if colored and len(f) == 1 else f

            kind = s["kind"]
            window = {}
            if kind != "impulse":
                window = {"start": s["start"], "end": s.get("end", math.inf)}
            if kind == "rate":
                out.append(sources.Rate(s["field"], field("rate"), **window))
            elif kind == "impulse":
                out.append(sources.Impulse(s["field"], field("amount"), s["at"]))
            elif kind == "noise":
                seed = s.get("seed")
                if seed is None:
                    seed = int(scenes._child(self.seed, _SCENE_FILE, *key).generate_state(1)[0])
                out.append(sources.Noise(s["amplitude"], s["field"], seed, **window))
            elif kind == "suppress":
                out.append(sources.Suppress(s["coefficient"], **window))
            else:
                where = field("where") if "where" in s else None
                out.append(sources.Relax(s["field"], field("target"), s["rate"], where, **window))
        return out

    def _particle_values(self, grid: Grid, positions: np.ndarray, rng, color_field) -> dict:
        p = self.spec["particles"]
        values = {name: p[name] for name in particles_module.PER_PARTICLE if name in p}
        count = len(positions)
        if "color" in p:
            values["color"] = np.tile(p["color"], (count, 1))
        elif "palette" in p:
            axis = 0 if p["by"] == "x" else 1
            length = (grid.nx, grid.ny)[axis] * grid.h
            values["color"] = get_palette(p["palette"])(positions[:, axis] / length).T
        elif p.get("colors_from") == "field":
            if color_field is None:
                raise SceneError("[particles].colors_from = 'field' needs a color field")
            values["color"] = sample_nodes(color_field, grid, positions).T
        elif "colors_from" in p:
            image = read_color(self.base / p["colors_from"])
            values["color"] = particles_module.colors_from(image, count, rng)
        return values

    def _positions(self, grid: Grid, count: int, rng) -> np.ndarray:
        p = self.spec["particles"]
        if "where" not in p:
            return particles_module.uniform(grid, count, rng)
        if self._where is None or self._where[0] != grid:  # evaluated once per grid
            weights = self.field(p["where"], grid, (_PARTICLE_KEY, 2), where="[particles].where")
            self._where = (grid, np.maximum(weights, 0))
        return particles_module.inside(grid, self._where[1], count, rng)

    def particles(self, grid: Grid, color_field=None):
        """The initial particles, or None.

        ``color_field`` (NumPy) is the initial color, for ``colors_from = "field"``.
        """
        p = self.spec.get("particles")
        if p is None or not p["count"]:
            return None
        rng = np.random.default_rng(scenes._child(self.seed, _SCENE_FILE, _PARTICLE_KEY, 0))
        pos = self._positions(grid, p["count"], rng)
        return particles_module.Particles(pos, **self._particle_values(grid, pos, rng, color_field))

    def release(self):
        """The particles' release schedule (a callback for ``run_until``), or None."""
        p = self.spec.get("particles")
        if p is None or "release" not in p:
            return None
        from_field = p.get("colors_from") == "field"

        def make(sim, count, rng):
            pos = self._positions(sim.grid, count, rng)
            color = sim.to_numpy(sim.color) if from_field else None
            return {"positions": pos, **self._particle_values(sim.grid, pos, rng, color)}

        seed = int(scenes._child(self.seed, _SCENE_FILE, _PARTICLE_KEY, 1).generate_state(1)[0])
        return particles_module.Release(p["release"]["times"], p["release"]["counts"], make, seed)

    def simulation(
        self,
        *,
        n: int | None = None,
        backend: str | None = None,
        device: str | None = None,
        dtype=None,
    ):
        """A new :class:`~vicflow.Simulation` of the scene, with its sources and particles.

        ``backend``, ``device`` and ``dtype`` default to the scene's ``[run]``
        settings (``"auto"``: torch if installed, NumPy otherwise). The
        particles' release schedule, if any, is :meth:`release`.
        """
        from .solver import Simulation

        kwargs = self.initial(n)
        grid = kwargs["grid"]
        parts = self.particles(grid, kwargs.get("color"))
        if parts is None and "particles" in self.spec:  # released later
            parts = particles_module.Particles(np.zeros((0, 2)), **_empty_colors(self, kwargs))
        fields = {"vorticity", *(f for f in ("density", "color") if kwargs.get(f) is not None)}
        built = self.sources(grid, fields)
        try:
            sim = Simulation(
                **kwargs,
                particles=parts,
                sources=built,
                **self.backend_options(backend, device, dtype),
            )
        except (ValueError, TypeError) as e:
            raise SceneError(f"cannot build the simulation: {e}") from None
        return sim

    def backend_options(self, backend=None, device=None, dtype=None) -> dict:
        run = self.spec["run"]
        backend = backend or run["backend"]
        if backend == "auto":
            backend = "torch" if importlib.util.find_spec("torch") is not None else "numpy"
        out = {"backend": backend, "device": device or run.get("device")}
        dtype = dtype or run.get("dtype")
        if dtype is not None:
            out["dtype"] = dtype
        return out


_SOURCE_PARTS = {"rate": 1, "amount": 2, "target": 3, "where": 4}


def _empty_colors(scene: Scene, kwargs: dict) -> dict:
    """The color layout of an empty particle set whose releases bring colors."""
    p = scene.spec["particles"]
    if any(k in p for k in ("color", "palette")):
        return {"color": np.zeros((0, 3))}
    if p.get("colors_from") == "field":
        if kwargs.get("color") is None:
            raise SceneError("[particles].colors_from = 'field' needs a color field")
        return {"color": np.zeros((0, len(kwargs["color"])))}
    if "colors_from" in p:
        return {"color": np.zeros((0, 3))}
    return {}


def sample_nodes(field: np.ndarray, grid: Grid, positions: np.ndarray) -> np.ndarray:
    """``field`` (``(c, nx, ny)``) at the node nearest each position, ``(c, n)``."""
    index = []
    for axis in (0, 1):
        i = np.rint(positions[:, axis] / grid.h).astype(np.int64)
        size = grid.shape[axis]
        index.append(np.clip(i, 0, size - 1) if grid.bounded[axis] else i % size)
    return field[:, index[0], index[1]]

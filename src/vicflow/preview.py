"""A scene running live in a window, stirred and painted with the mouse.

``vicflow preview scene.toml`` (or ``Preview(scene).show()``) runs the scene
at a small size (``[preview] n``, 512 by default) and shows one of its
images as it goes. Needs matplotlib: ``pip install "vicflow[preview]"``.

Mouse, with the left button (the right one turns the other way in spin mode):

- **push** (the first mode): drag to push the fluid along with the pointer;
- **dye**: paint the brush color (and with ``[preview] brush_density``, that
  density: heavy or light paint);
- **spin**: hold to spin up a vortex under the pointer.

Keys (:data:`KEYS`; ``h`` shows them in the window): ``p`` or space pause,
``.`` one step, ``+`` / ``-`` faster / slower, ``1`` ``2`` ``3`` push, dye or
spin (``m`` the next one), ``[`` / ``]`` smaller / larger brush, ``c`` next
paint color (``[preview] brush_colors``, or the scene's palette), ``n`` /
``b`` next / previous image, ``z`` stop the flow (the vorticity set to zero:
the paint stays where it is), ``r`` restart, ``s`` save the image shown (a
PNG at the simulation's resolution, in the current directory), ``q`` quit.

The brush is a source (:class:`Brush`), usable in any simulation: its
strokes enter the next step. Nothing it does is recorded in the scene.

This module is experimental.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from . import scenes
from .grid import Grid
from .image import write_image
from .runs import auto_range, field_array, render
from .scenefile import Scene

MODES = ("push", "dye", "spin")
KEYS = (
    ("p, space", "pause / go on"),
    (".", "one step (paused)"),
    ("+ / -", "faster / slower"),
    ("1 2 3", "brush: push, dye, spin"),
    ("m", "next brush"),
    ("[ / ]", "smaller / larger brush"),
    ("c", "next paint color"),
    ("n / b", "next / previous image"),
    ("z", "stop the flow"),
    ("r", "restart"),
    ("s", "save the image"),
    ("h", "this help"),
    ("q, esc", "quit"),
)
"""The preview's keys and what they do."""
HELP = "\n".join(f"{k:>9}   {what}" for k, what in KEYS)
# speed levels: above 0, the time stepped between two redraws doubles at each
# level; below 0, one step per redraw, and the redraws slow down
FASTEST, SLOWEST = 3, -4
# how fast held paint covers the fluid under the brush (per unit time)
DYE_RATE = 20.0
# the share of the brush color a drag deposits on each stroke
DYE_STROKE = 0.5


class Brush:
    """A source the mouse feeds: pushes, paint and spin under a round brush.

    The brush is a Gaussian ``exp(-r^2 / radius^2)`` (``radius`` in domain
    units). :meth:`hold` and :meth:`release` say where a button is held,
    :meth:`drag` records a move of the pointer. At the next step:

    - push: the moves since the last step make one stroke, which gives the
      fluid under it a velocity along the moves, at the pointer's speed in
      simulation time (the length of the moves over the time since the
      last step, or since the button was pressed), at most ``max_speed``.
      The vorticity added is the curl of that velocity change;
    - dye: the color (and the density, if ``density`` is given) moves
      towards the brush's, along the moves and where the button is held;
    - spin: vorticity at ``spin`` per unit time where the button is held,
      of the sign given to :meth:`hold`.
    """

    impulsive = True  # pushes are jumps: no velocity extrapolation across them

    def __init__(
        self,
        grid: Grid,
        *,
        radius: float = 0.03,
        color=(1.0, 1.0, 1.0),
        density: float | None = None,
        spin: float = 50.0,
        max_speed: float = 2.0,
    ) -> None:
        self.grid = grid
        self.radius = float(radius)
        self.color = np.asarray(color, dtype=float)
        self.density = density
        self.spin = float(spin)
        self.max_speed = float(max_speed)
        self.mode = "push"
        self._drags: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._held: tuple[str, np.ndarray, float] | None = None
        self._since: float | None = None  # the simulation time the stroke's speed counts from

    def hold(self, position, sign: float = 1.0, time: float | None = None) -> None:
        """A button is held at ``position``; ``sign`` -1 spins clockwise.

        ``time``: the simulation's time when the button was pressed.
        """
        self._held = (self.mode, np.asarray(position, float), float(sign))
        if time is not None:
            self._since = float(time)

    def drag(self, start, end) -> None:
        """The pointer moved from ``start`` to ``end`` (domain units)."""
        self._drags.append((self.mode, np.asarray(start, float), np.asarray(end, float)))

    def release(self) -> None:
        self._held = None
        self._since = None

    @property
    def active(self) -> bool:
        return bool(self._drags) or self._held is not None

    def _gaussian(self, center) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx, dy = scenes._offsets(self.grid, tuple(center))
        return np.exp(-(dx * dx + dy * dy) / self.radius**2), dx, dy

    def _samples(self, start, end) -> list[np.ndarray]:
        """Points along a segment, half a radius apart."""
        count = max(1, math.ceil(np.hypot(*(end - start)) / (0.5 * self.radius)))
        return [start + (end - start) * (k + 1) / count for k in range(count)]

    def _push(self, segments, elapsed: float) -> np.ndarray:
        """The vorticity of one stroke made of ``segments`` over ``elapsed``."""
        length = sum(float(np.hypot(*(b - a))) for a, b in segments)
        if length == 0:
            return np.zeros(self.grid.shape)
        speed = min(length / elapsed, self.max_speed)
        points, directions = [], []
        for a, b in segments:
            d = b - a
            n = np.hypot(*d)
            if n > 0:
                for q in self._samples(a, b):
                    points.append(q)
                    directions.append(d / n)
        points = np.array(points)
        # the Gaussians of nearby samples overlap: scale them so that the
        # velocity along the stroke is about `speed`, however long it is
        r2 = ((points[:, None, :] - points[None, :, :]) ** 2).sum(-1)
        peak = max(1.0, float(np.exp(-r2 / self.radius**2).sum(1).max()))
        w = np.zeros(self.grid.shape)
        for q, d in zip(points, directions, strict=True):
            g, dx, dy = self._gaussian(q)
            v = speed / peak * d
            w += 2 * g * (v[0] * dy - v[1] * dx) / self.radius**2  # curl of v g
        return w

    def __call__(self, sim, dt: float):
        if not self.active:
            return None
        w = np.zeros(self.grid.shape)
        cover = np.zeros(self.grid.shape)  # paint coverage, 0 to 1
        pushes = [(a, b) for mode, a, b in self._drags if mode == "push"]
        if pushes:
            # the moves were made since the last push (or the press), over however many steps
            elapsed = dt if self._since is None else max(sim.time - self._since, dt)
            w += self._push(pushes, elapsed)
            self._since = sim.time
        for mode, a, b in self._drags:
            if mode == "dye":
                for q in self._samples(a, b):
                    cover = np.maximum(cover, DYE_STROKE * self._gaussian(q)[0])
        if self._held is not None:
            mode, q, sign = self._held
            g = self._gaussian(q)[0]
            if mode == "spin":
                w += sign * self.spin * dt * g
            elif mode == "dye":
                cover = np.maximum(cover, (1 - math.exp(-DYE_RATE * dt)) * g)
        self._drags.clear()
        change = {}
        if w.any():
            change["vorticity"] = w
        if cover.any():
            if sim.color is not None:
                c = sim.to_numpy(sim.color)
                target = self.color[: len(c), None, None] if len(c) <= 3 else c
                change["color"] = cover * (target - c)
            if self.density is not None and sim.density is not None:
                rho = sim.to_numpy(sim.density)
                change["density"] = cover * (self.density - rho)
        return change or None

    def __repr__(self) -> str:
        return f"Brush(radius={self.radius}, mode={self.mode!r})"


class Preview:
    """A scene in a matplotlib window (see the module's docstring).

    ``n`` (default ``[preview] n``) sets the resolution; ``image`` the name
    of the ``[[images]]`` shown first. ``budget`` is the time spent
    stepping between two redraws, in seconds.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        n: int | None = None,
        image: str | None = None,
        backend: str | None = None,
        device: str | None = None,
        dtype=None,
        budget: float = 0.04,
    ) -> None:
        import matplotlib.pyplot as plt

        self.plt = plt
        settings = scene.spec["preview"]
        self.scene = scene.with_n(n or settings["n"])
        self.settings = settings
        self.options = {"backend": backend, "device": device, "dtype": dtype}
        self.budget = float(budget)
        names = [i["name"] for i in scene.spec["images"]]
        self.image_index = names.index(image or settings["image"])
        self.paused = False
        self.speed = 0
        self.radius = settings["brush_radius"]
        self.mode = "push"
        self.colors = brush_colors(scene)
        self.color_index = 0
        self._last = None  # the pointer's position at the last move, while a button is down
        sim = self.scene.simulation(**self.options)
        nx, ny = sim.grid.shape
        self.fig, self.ax = plt.subplots(figsize=(8, 8 * min(max(ny / nx, 0.25), 1.5)))
        self.fig.canvas.manager.set_window_title(f"vicflow preview: {scene.spec.get('title', '')}")
        self.ax.set_axis_off()
        self.fig.subplots_adjust(0, 0, 1, 0.95)
        self._artist = None
        self.restart(sim)
        for event, handler in (
            ("button_press_event", self._press),
            ("button_release_event", self._release),
            ("motion_notify_event", self._motion),
            ("key_press_event", self._key),
        ):
            self.fig.canvas.mpl_connect(event, handler)
        # matplotlib's own keys (s: save dialog, r: reset the view...) would clash with ours
        handler = getattr(self.fig.canvas.manager, "key_press_handler_id", None)
        if handler is not None:
            self.fig.canvas.mpl_disconnect(handler)
        self.timer = self.fig.canvas.new_timer(interval=1)
        self.timer.add_callback(self.tick)
        self._help = self.fig.text(
            0.01,
            0.94,
            HELP,
            va="top",
            ha="left",
            family="monospace",
            fontsize=9,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.7, "edgecolor": "none"},
            visible=False,
        )

    @property
    def image(self) -> dict:
        return self.scene.spec["images"][self.image_index]

    def restart(self, sim=None) -> None:
        """Start the scene again from time 0."""
        if sim is None:
            sim = self.scene.simulation(**self.options)
        s = self.settings
        self.brush = Brush(
            sim.grid,
            radius=self.radius,
            color=self.colors[self.color_index],
            density=s.get("brush_density"),
            spin=s["spin"],
            max_speed=s["max_speed"],
        )
        self.brush.mode = self.mode
        sim.sources.append(self.brush)
        self.sim = sim
        self.release = self.scene.release()
        self.trails = None
        if self.release is not None:
            self.release(sim)
        if "trails" in self.scene.spec:
            from .particles import Trails

            t = self.scene.spec["trails"]
            channels = 3 if sim.particles.color is None else int(sim.particles.color.shape[1])
            self.trails = Trails(
                sim,
                fade=t["fade"],
                background=t["background"],
                blur=t["blur"],
                obstacle_shade=t["obstacle_shade"],
                channels=channels,
            )
        self._next_draw = 0.0
        self.ax.clear()
        self.ax.set_axis_off()
        self._artist = None
        self.redraw()

    # -- drawing --

    def frame(self) -> np.ndarray:
        """The image shown, ``(channels, px, py)`` in ``[0, 1]``, at the simulation's size."""
        image = dict(self.image)
        value = field_array(self.sim, image["field"], self.trails)
        return render(value, image, auto_range(image["field"], value))

    def redraw(self) -> None:
        rgb = self.frame()
        k = max(1, math.ceil(max(rgb.shape[1:]) / 1024))  # at most about 1024 pixels shown
        if k > 1:
            c, px, py = rgb.shape
            rgb = rgb[:, : px // k * k, : py // k * k].reshape(c, px // k, k, py // k, k)
            rgb = rgb.mean((2, 4))
        pixels = np.ascontiguousarray(rgb.transpose(2, 1, 0))  # (y, x, c), y up (origin lower)
        if self._artist is None:
            h = self.sim.grid.h
            nx, ny = self.sim.grid.shape
            extent = (-h / 2, (nx - 1) * h + h / 2, -h / 2, (ny - 1) * h + h / 2)
            self._artist = self.ax.imshow(
                pixels, origin="lower", extent=extent, interpolation="nearest"
            )
        else:
            self._artist.set_data(pixels)
        self.ax.set_title(self._status(), fontsize=9)
        self.fig.canvas.draw_idle()

    def _status(self) -> str:
        state = "paused" if self.paused else f"speed {self.speed:+d}"
        return (
            f"t = {self.sim.time:.3f}   {self.image['name']}   brush: {self.mode}, "
            f"r = {self.radius:.3g}   [{state}]   h: help"
        )

    def _step(self) -> None:
        self.sim.step()
        if self.release is not None:
            self.release(self.sim)
        if self.trails is not None and self.sim.time >= self._next_draw:
            # as often as in a run, so that the trails fade as there
            t = self.scene.spec["trails"]
            self.trails.draw(t["strength"], t["speed_power"])
            period = self.scene.spec["run"]["interval"] / t["draws"]
            self._next_draw = (math.floor(self.sim.time / period + 1e-9) + 1) * period

    def tick(self) -> None:
        """Step for a while (``budget`` seconds at speed 0), then redraw.

        Paused, the simulation steps only while the brush is at work.
        """
        if not self.paused or self.brush.active:
            if self.paused or self.speed < 0:
                self._step()
            else:
                end = time.perf_counter() + self.budget * 2**self.speed
                while True:
                    self._step()
                    if time.perf_counter() >= end:
                        break
        self.redraw()

    def set_speed(self, level: int) -> None:
        """Speed level: 0 the default, + faster (more steps between redraws), - slower."""
        self.speed = max(SLOWEST, min(FASTEST, int(level)))
        # slower: one step per redraw, the redraws further apart
        self.timer.interval = 1 if self.speed >= 0 else int(25 * 2**-self.speed)

    # -- input --

    def _position(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return None
        return np.array([event.xdata, event.ydata])

    def _press(self, event) -> None:
        p = self._position(event)
        if p is None:
            return
        self._last = p
        sign = -1.0 if getattr(event, "button", 1) == 3 else 1.0
        self.brush.hold(p, sign, self.sim.time)

    def _motion(self, event) -> None:
        if self._last is None:
            return
        p = self._position(event)
        if p is None:
            return
        self.brush.drag(self._last, p)
        held = self.brush._held
        self.brush.hold(p, 1.0 if held is None else held[2])
        self._last = p

    def _release(self, event) -> None:
        self._last = None
        self.brush.release()

    def set_mode(self, mode: str) -> None:
        self.mode = self.brush.mode = mode

    def _key(self, event) -> None:
        key = event.key
        images = len(self.scene.spec["images"])
        if key in (" ", "p"):
            self.paused = not self.paused
        elif key == ".":
            self.paused = True
            self._step()
        elif key in ("+", "="):
            self.set_speed(self.speed + 1)
        elif key in ("-", "_"):
            self.set_speed(self.speed - 1)
        elif key in ("1", "2", "3"):
            self.set_mode(MODES[int(key) - 1])
        elif key == "m":
            self.set_mode(MODES[(MODES.index(self.mode) + 1) % len(MODES)])
        elif key in ("[", "]"):
            self.radius *= 1 / 1.25 if key == "[" else 1.25
            self.brush.radius = self.radius
        elif key == "c":
            self.color_index = (self.color_index + 1) % len(self.colors)
            self.brush.color = np.asarray(self.colors[self.color_index], dtype=float)
        elif key in ("n", "b"):
            self.image_index = (self.image_index + (1 if key == "n" else -1)) % images
        elif key == "z":
            self.sim.vorticity = self.sim.vorticity * 0  # the velocity follows
        elif key == "r":
            self.restart()
        elif key == "s":
            self.save()
        elif key == "h":
            self._help.set_visible(not self._help.get_visible())
        elif key in ("q", "escape"):
            self.plt.close(self.fig)
            return
        else:
            return
        self.redraw()

    def save(self, directory: str | Path = ".") -> Path:
        """Write the image shown, at the simulation's resolution; returns its path."""
        path = Path(directory) / (
            f"preview-{self.image['name']}-t{self.sim.time:.3f}-{self.sim.step_count}.png"
        )
        write_image(path, self.frame(), bits=self.image["bits"])
        print(f"saved {path}", flush=True)
        return path

    def show(self) -> None:
        """Open the window and run until it is closed."""
        self.timer.start()
        self.plt.show()


def brush_colors(scene: Scene) -> list:
    """The paint colors ``c`` goes through: ``[preview] brush_colors``, or else
    ``brush_color`` then the colors of the scene's palette (that of its recipe,
    or of its first color block with one)."""
    settings = scene.spec["preview"]
    if "brush_colors" in settings:
        return [list(c) for c in settings["brush_colors"]]
    colors = [list(settings["brush_color"])]
    palette = None
    recipe = scene.spec.get("recipe", {})
    if "palette" in recipe:
        palette = recipe["palette"]
    elif "name" in recipe:
        import inspect

        from . import recipes

        palette = inspect.signature(getattr(recipes, recipe["name"])).parameters["palette"].default
    else:
        for block in scene.spec.get("color", []):
            if "palette" in block:
                palette = block["palette"]
                break
    if palette is not None:
        from .palettes import get

        for c in get(palette).colors:
            if not any(np.allclose(c, d) for d in colors):
                colors.append([float(x) for x in c])
    return colors

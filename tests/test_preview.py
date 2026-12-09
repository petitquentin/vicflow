"""The live preview and its brush, without a screen (matplotlib's Agg backend)."""

import types

import numpy as np
import pytest

from vicflow import Grid, Simulation
from vicflow.preview import Brush
from vicflow.scenefile import Scene

SCENE = {
    "n": 32,
    "seed": 1,
    "grid": {"y": "wall"},
    "density": {"kind": "constant", "value": 0.0},
    "color": {"kind": "constant", "value": 0.0, "color": "#000000"},
    "run": {"until": 1.0, "backend": "numpy"},
    "images": [{"field": "color"}, {"field": "vorticity"}],
    "preview": {"n": 32, "brush_color": "#ff8000", "brush_density": 1.0},
}


def still(grid=None, **kwargs):
    grid = grid or Grid.square(64)
    return Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=1e-5,
        dt=0.005,
        color=np.zeros((3, *grid.shape)),
        density=np.zeros(grid.shape),
        **kwargs,
    )


def test_a_push_moves_the_fluid_along_the_drag():
    sim = still()
    brush = Brush(sim.grid, radius=0.05)
    sim.sources.append(brush)
    brush.hold((0.4, 0.5), time=-0.2)  # pressed 0.2 time units ago
    brush.drag((0.4, 0.5), (0.6, 0.5))  # rightwards at speed 1
    sim.step()
    u, v = sim.to_numpy(sim.u), sim.to_numpy(sim.v)
    i, j = 32, 32  # the middle of the stroke
    assert 0.3 < u[i, j] < 1.0 and abs(v[i, j]) < 0.05 * u[i, j]
    assert not brush._drags


def push(moves, max_speed=2.0):
    """max |u| after one step whose stroke is ``moves`` (from x = 0.4, rightwards)."""
    sim = still(Grid.square(128))
    brush = Brush(sim.grid, radius=0.05, max_speed=max_speed)
    sim.sources.append(brush)
    brush.hold((0.4, 0.5), time=0.0)
    x = 0.4
    for dx in moves:
        brush.drag((x, 0.5), (x + dx, 0.5))
        x += dx
    sim.step()
    return float(np.hypot(sim.to_numpy(sim.u), sim.to_numpy(sim.v)).max())


def test_a_push_is_one_stroke_per_step():
    """However many mouse events a step gets, the stroke is capped once."""
    one, four = push([0.04]), push([0.01] * 4)
    assert one == pytest.approx(four, rel=0.05)
    assert one < 2.0  # max_speed
    assert push([0.04], max_speed=0.1) < 0.1


def test_spin_and_dye_while_held():
    sim = still()
    brush = Brush(sim.grid, radius=0.05, color=(1.0, 0.5, 0.0), density=-1.0, spin=40.0)
    sim.sources.append(brush)
    brush.mode = "spin"
    brush.hold((0.5, 0.5), sign=-1.0)
    sim.step()
    assert sim.to_numpy(sim.vorticity)[32, 32] < -0.1  # clockwise
    brush.mode = "dye"
    brush.hold((0.5, 0.5))
    for _ in range(40):
        sim.step()
    color = sim.to_numpy(sim.color)[:, 32, 32]
    np.testing.assert_allclose(color, [1.0, 0.5, 0.0], atol=0.1)
    assert sim.to_numpy(sim.density)[32, 32] < -0.8
    assert sim.to_numpy(sim.color)[:, 5, 5].max() < 1e-6  # far away: untouched
    brush.release()
    assert not brush.active and brush(sim, 0.01) is None


@pytest.fixture
def preview():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from vicflow.preview import Preview

    p = Preview(Scene.from_dict(SCENE), budget=0.0)
    yield p
    p.plt.close(p.fig)


def event(p, x=None, y=None, key=None, button=1):
    return types.SimpleNamespace(
        inaxes=p.ax if x is not None else None, xdata=x, ydata=y, key=key, button=button
    )


def test_preview_steps_and_draws(preview):
    t0 = preview.sim.time
    preview.tick()
    assert preview.sim.time > t0
    pixels = preview._artist.get_array()
    assert pixels.shape == (33, 32, 3)  # (y, x, rgb), the wall nodes included


def test_preview_brush_and_keys(preview, tmp_path):
    preview._key(event(preview, key="m"))  # push -> dye
    assert preview.brush.mode == "dye"
    preview._press(event(preview, 0.5, 0.5))
    preview._motion(event(preview, 0.55, 0.5))
    for _ in range(10):
        preview.tick()
    preview._release(event(preview))
    color = preview.sim.to_numpy(preview.sim.color)
    assert color[0].max() > 0.5  # orange paint
    r = preview.radius
    preview._key(event(preview, key="]"))
    assert preview.brush.radius == pytest.approx(1.25 * r)
    preview._key(event(preview, key="n"))
    assert preview.image["name"] == "vorticity"
    preview._key(event(preview, key=" "))
    assert preview.paused
    t = preview.sim.time
    preview.tick()
    assert preview.sim.time == t  # paused
    path = preview.save(tmp_path)
    assert path.exists()
    preview._key(event(preview, key="r"))
    assert preview.sim.time == 0
    assert preview.sim.to_numpy(preview.sim.color).max() == 0  # restarted clean


def test_a_push_counts_the_steps_since_the_last_one():
    """Moves made over a tick of several steps: their speed is over the whole tick."""
    sim = still(Grid.square(128))
    brush = Brush(sim.grid, radius=0.05, max_speed=10.0)
    sim.sources.append(brush)
    brush.hold((0.4, 0.5), time=sim.time)
    for _ in range(10):  # held still for ten steps
        sim.step()
    start = sim.time
    brush.drag((0.4, 0.5), (0.405, 0.5))
    brush.hold((0.405, 0.5))  # as the preview does on a move
    pushes = []
    real = brush._push
    brush._push = lambda segments, elapsed: pushes.append(elapsed) or real(segments, elapsed)
    sim.step()
    assert pushes == [pytest.approx(start)]  # the time since the press, not one step


def test_preview_keys(preview):
    from vicflow.preview import FASTEST, KEYS, SLOWEST

    assert {k for keys, _ in KEYS for k in keys.replace(",", " ").split()} >= {"p", "h", "z"}
    preview._key(event(preview, key="p"))
    assert preview.paused
    t, steps = preview.sim.time, preview.sim.step_count
    preview._key(event(preview, key="."))  # one step
    assert preview.sim.step_count == steps + 1 and preview.sim.time > t
    preview.tick()
    assert preview.sim.step_count == steps + 1  # still paused
    preview._key(event(preview, key="p"))
    assert not preview.paused
    for _ in range(10):
        preview._key(event(preview, key="+"))
    assert preview.speed == FASTEST
    for _ in range(20):
        preview._key(event(preview, key="-"))
    assert preview.speed == SLOWEST and preview.timer.interval > 100
    steps = preview.sim.step_count
    preview.tick()
    assert preview.sim.step_count == steps + 1  # slow motion: one step per image
    preview._key(event(preview, key="3"))
    assert preview.brush.mode == "spin"
    preview._key(event(preview, key="1"))
    assert preview.brush.mode == "push"
    preview._key(event(preview, key="b"))
    assert preview.image["name"] == "vorticity"  # wraps around backwards
    preview._key(event(preview, key="h"))
    assert preview._help.get_visible()
    preview._key(event(preview, key="unbound"))  # ignored


def test_preview_colors_and_stop(preview):
    # [preview] brush_color first, then the palette of the color blocks (none here)
    assert len(preview.colors) == 1
    first = preview.brush.color.copy()
    preview._key(event(preview, key="c"))
    np.testing.assert_array_equal(preview.brush.color, first)
    preview.sim.vorticity = preview.sim.vorticity + 5.0 * np.ones(preview.sim.grid.shape)
    preview._key(event(preview, key="z"))
    assert np.abs(preview.sim.to_numpy(preview.sim.u)).max() == 0


def test_brush_colors():
    from vicflow import palettes
    from vicflow.preview import brush_colors

    s = Scene.from_dict({"n": 16, "recipe": {"name": "stripes"}})
    colors = brush_colors(s)
    assert colors[0] == [1.0, 1.0, 1.0]
    assert len(colors) == 1 + len(palettes.get("ember").colors)  # the recipe's default
    s = Scene.from_dict(
        {"n": 16, "recipe": {"name": "stripes"}, "preview": {"brush_colors": ["#f00", "#00f"]}}
    )
    assert brush_colors(s) == [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]

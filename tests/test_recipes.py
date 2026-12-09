"""Recipes: complete scenes that run, on both backends."""

import numpy as np
import pytest

from vicflow import Grid, Simulation, palettes, recipes

RECIPES = ["stripes", "rayleigh_taylor", "turbulence"]


@pytest.mark.parametrize("name", RECIPES)
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_recipes_run(name, backend):
    if backend == "torch":
        pytest.importorskip("torch")
    scene = getattr(recipes, name)(64, seed=1)
    assert isinstance(scene["grid"], Grid)
    assert max(scene["grid"].nx, scene["grid"].ny) == 64
    sim = Simulation(**scene, backend=backend)
    sim.run(30)
    color = sim.to_numpy(sim.color)
    assert np.all(np.isfinite(color))
    assert color.min() >= -1e-6 and color.max() <= 1 + 1e-6  # the limiter keeps the range
    assert np.isfinite(sim.kinetic_energy()) and sim.kinetic_energy() > 0


@pytest.mark.parametrize("name", RECIPES)
def test_recipes_are_reproducible_and_seeded(name):
    make = getattr(recipes, name)
    a, b, c = make(32, seed=3), make(32, seed=3), make(32, seed=4)
    for key, value in a.items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, b[key])
    fields = [k for k, v in a.items() if isinstance(v, np.ndarray)]
    assert any(not np.array_equal(a[k], c[k]) for k in fields)


@pytest.mark.parametrize("name", RECIPES)
def test_recipes_take_a_palette(name):
    make = getattr(recipes, name)
    default = make(32, seed=0)["color"]
    custom = make(32, seed=0, palette="sumi")["color"]
    assert not np.allclose(default, custom)
    gray = make(32, seed=0, palette=["#000000", "#ffffff"])["color"]
    assert np.allclose(gray[0], gray[1], atol=1e-6) and np.allclose(gray[1], gray[2], atol=1e-6)
    assert make(32, seed=0, palette=palettes.get("ink").reversed())["color"].shape[0] == 3


@pytest.mark.parametrize("name", RECIPES)
def test_recipes_are_the_same_scene_at_every_resolution(name):
    make = getattr(recipes, name)
    a, b = make(64, seed=2), make(128, seed=2)
    assert a["dt"] == b["dt"]
    assert a["courant"] == b["courant"] == recipes.COURANT
    assert b["viscosity"] == pytest.approx(a["viscosity"] / 2)
    for key in ("vorticity", "density"):
        if key in a and np.ptp(a[key]) > 0:
            corr = np.corrcoef(a[key].ravel(), b[key][::2, ::2].ravel())[0, 1]
            assert corr > 0.9, key


def test_overriding_a_parameter():
    scene = recipes.turbulence(32, seed=0)
    sim = Simulation(**{**scene, "viscosity": 1e-3})
    assert sim.viscosity == 1e-3


def test_durations_cover_every_recipe():
    assert sorted(recipes.DURATIONS) == sorted(RECIPES)


def test_rayleigh_taylor_aspect():
    scene = recipes.rayleigh_taylor(64, aspect=4)
    assert scene["grid"].shape == (64, 17)
    with pytest.raises(ValueError):
        recipes.rayleigh_taylor(64, aspect=0.5)

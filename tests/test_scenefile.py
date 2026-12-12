"""Scene files: reading, checking, and building the simulation they describe."""

import json
import math
import tomllib

import numpy as np
import pytest

from vicflow import Grid, recipes, scenes, sources
from vicflow.image import write_image
from vicflow.runs import _strip_none
from vicflow.scenefile import (
    FORMAT_VERSION,
    Scene,
    SceneError,
    cells_value,
    parse_override,
    resolve,
)

RT = """
n = 64
seed = 5

[grid]
aspect = 2.0
y = "wall"

[simulation]
viscosity = "2e-3 h"
diffusivity = "1e-3 h"
color_diffusivity = 1e-5

[density]
kind = "interface"
position = 0.25
thickness = 0.01
amplitude = 0.004

[color]
kind = "bands"
palette = "dusk"

[run]
until = 0.5
frames = 5
backend = "numpy"
"""


def scene(text: str, **kwargs) -> Scene:
    return Scene.from_dict(tomllib.loads(text), **kwargs)


def test_recipe_scene_matches_the_recipe():
    s = scene(
        """
        n = 48
        seed = 19
        [recipe]
        name = "stripes"
        palette = "dusk"
        [simulation]
        viscosity = 1e-6
        """
    )
    built = s.initial()
    expected = recipes.stripes(48, seed=19, palette="dusk")
    assert built["grid"] == expected["grid"]
    for key in ("vorticity", "density", "color"):
        np.testing.assert_array_equal(built[key], expected[key])
    assert built["viscosity"] == 1e-6  # overridden
    assert built["density_diffusivity"] == expected["density_diffusivity"]  # the recipe's
    # a recipe sets the time to run to
    assert s.spec["run"]["until"] == recipes.DURATIONS["stripes"]


def test_blocks_build_the_fields():
    s = scene(RT)
    built = s.initial()
    grid = built["grid"]
    assert grid == Grid(64, 32, "periodic", "wall")
    assert built["viscosity"] == pytest.approx(2e-3 * grid.h)
    assert built["density_diffusivity"] == pytest.approx(1e-3 * grid.h)
    assert built["color_diffusivity"] == 1e-5
    # the interface: tanh of the distance to a wavy line seeded from the scene's seed
    line = scenes.interface(
        grid, 0.25, 0.004, seed=scenes._child(5, 4, 2, 0)
    )  # density: field key 2, block 0
    _, y = grid.coords()
    np.testing.assert_allclose(built["density"], np.tanh((y - line[:, None]) / 0.01))
    assert built["color"].shape == (3, *grid.shape)
    # the defaults of a scene without a recipe
    assert built["courant"] == recipes.COURANT and built["dt"] == 0.005


def test_n_changes_the_resolution_only():
    a, b = scene(RT, n=32).initial(), scene(RT, n=128).initial()
    assert a["grid"].nx == 32 and b["grid"].nx == 128
    assert b["viscosity"] == pytest.approx(a["viscosity"] / 4)  # "2e-3 h"
    # the same pattern, sampled more finely
    coarse = b["density"][::4, ::4]
    assert np.corrcoef(coarse.ravel(), a["density"].ravel())[0, 1] > 0.99


def test_adding_a_block_keeps_the_others_seeds():
    base = tomllib.loads(RT)
    more = tomllib.loads(RT)
    more["vorticity"] = [{"kind": "noise", "scale": 0.05, "factor": 0.1}]
    a = Scene.from_dict(base).initial()
    b = Scene.from_dict(more).initial()
    np.testing.assert_array_equal(a["density"], b["density"])
    np.testing.assert_array_equal(a["color"], b["color"])
    assert np.abs(b["vorticity"]).max() > 0


def test_operations_and_tints():
    s = scene(
        """
        n = 16
        [run]
        until = 1
        [[color]]
        kind = "constant"
        value = 0.5
        color = "#ff0000"
        [[color]]
        kind = "constant"
        value = 2.0
        op = "multiply"
        [[color]]
        kind = "constant"
        value = 0.25
        [[vorticity]]
        kind = "vortex"
        center = [0.5, 0.5]
        radius = 0.2
        strength = 3.0
        factor = 2.0
        offset = 1.0
        """
    )
    built = s.initial()
    grid = built["grid"]
    np.testing.assert_allclose(built["color"][:, 0, 0], [1.25, 0.25, 0.25])
    np.testing.assert_allclose(
        built["vorticity"], 2 * scenes.vortex(grid, (0.5, 0.5), 0.2, 3.0) + 1
    )


def test_a_scalar_color_is_one_channel():
    s = scene('n = 16\n[run]\nuntil = 1\n[color]\nkind = "noise"\nscale = 0.1\n')
    assert s.initial()["color"].shape == (1, 16, 16)


def test_luminance_density():
    s = scene(
        """
        n = 32
        seed = 3
        [run]
        until = 1
        [color]
        kind = "stripes"
        palette = "ember"
        [density]
        kind = "luminance"
        contrast = 2.0
        """
    )
    built = s.initial()
    np.testing.assert_allclose(built["density"], scenes.density_from_luminance(built["color"], 2.0))


def test_image_blocks(tmp_path):
    grid = Grid(20, 10)
    x, y = grid.coords()
    write_image(tmp_path / "ramp.png", x / x.max(), bits=16)
    rgb = np.stack([x / x.max(), y / y.max(), 0 * x])
    write_image(tmp_path / "rgb.png", rgb, bits=16)
    s = Scene.from_dict(
        {
            "n": 20,
            "grid": {"aspect": 2.0},
            "run": {"until": 1.0},
            "density": {"kind": "image", "path": "ramp.png", "vmin": -1, "vmax": 1},
            "color": {"kind": "image", "path": "rgb.png"},
        },
        tmp_path,
    )
    built = s.initial()
    np.testing.assert_allclose(built["density"], 2 * x / x.max() - 1, atol=1e-4)
    np.testing.assert_allclose(built["color"], rgb, atol=1e-4)
    assert sorted(s.files) == ["ramp.png", "rgb.png"]


def test_python_blocks_and_recipes(tmp_path):
    (tmp_path / "mine.py").write_text(
        "import numpy as np\n"
        "from vicflow import Grid\n"
        "def field(grid, seed, level=1.0):\n"
        "    assert isinstance(seed, np.random.SeedSequence)\n"
        "    return np.full(grid.shape, level)\n"
        "def build(n, seed, width=2.0):\n"
        "    grid = Grid(n, n)\n"
        "    return {'grid': grid, 'vorticity': np.full(grid.shape, width),\n"
        "            'viscosity': 1e-4, 'dt': 0.01}\n"
    )
    s = Scene.from_dict(
        {
            "n": 16,
            "run": {"until": 1.0},
            "vorticity": {"kind": "python", "function": "mine.py:field", "level": 3.0},
        },
        tmp_path,
    )
    np.testing.assert_array_equal(s.initial()["vorticity"], 3.0)
    s = Scene.from_dict(
        {"n": 16, "recipe": {"python": "mine.py:build", "width": 5.0}, "run": {"until": 1.0}},
        tmp_path,
    )
    built = s.initial()
    np.testing.assert_array_equal(built["vorticity"], 5.0)
    assert built["dt"] == 0.01
    assert s.files == ["mine.py"]


def test_sources_are_built(tmp_path):
    s = scene(
        """
        n = 32
        seed = 2
        [color]
        kind = "constant"
        value = 0.0
        color = "#000000"
        [[sources]]
        kind = "rate"
        field = "color"
        start = 0.5
        end = 1.5
        rate = { kind = "disk", center = [0.5, 0.5], radius = 0.1, color = "#ff8000" }
        [[sources]]
        kind = "noise"
        amplitude = 0.1
        [[sources]]
        kind = "impulse"
        field = "vorticity"
        at = 0.2
        amount = { kind = "vortex", center = [0.3, 0.3], radius = 0.1, strength = 4.0 }
        [[sources]]
        kind = "relax"
        field = "vorticity"
        rate = 2.0
        target = { kind = "constant", value = 0.0 }
        where = { kind = "disk", center = [0.5, 0.5], radius = 0.2 }
        [[sources]]
        kind = "suppress"
        coefficient = 1e-3
        [run]
        until = 2
        """
    )
    grid = s.initial()["grid"]
    built = s.sources(grid)
    assert [type(x) for x in built] == [
        sources.Rate,
        sources.Noise,
        sources.Impulse,
        sources.Relax,
        sources.Suppress,
    ]
    rate = built[0]
    assert (rate.start, rate.end) == (0.5, 1.5)
    assert rate.rate.array.shape == (3, *grid.shape)
    assert built[1].end == math.inf
    # derived seeds: the same scene gives the same noise
    assert built[1].seed == s.sources(grid)[1].seed
    assert built[1].seed != scene(s_text_with_seed(3)).sources(grid)[1].seed
    sim = s.simulation(backend="numpy")
    sim.run_until(1.0)
    assert np.isfinite(sim.to_numpy(sim.color)).all()
    assert sim.to_numpy(sim.color)[0].max() > 0.1  # the orange disk


def s_text_with_seed(seed):
    return f'n = 32\nseed = {seed}\n[[sources]]\nkind = "rate"\nfield = "vorticity"\n' + (
        'rate = { kind = "constant" }\n[[sources]]\nkind = "noise"\namplitude = 0.1\n'
        "[run]\nuntil = 1\n"
    )


def test_particles(tmp_path):
    s = scene(
        """
        n = 32
        seed = 4
        [recipe]
        name = "turbulence"
        [particles]
        count = 500
        tau = 0.01
        palette = "ember"
        by = "y"
        release = { times = [0.0, 0.1], counts = [500, 800] }
        [trails]
        fade = 10.0
        """
    )
    sim = s.simulation(backend="numpy")
    parts = sim.particles
    assert len(parts) == 500
    np.testing.assert_array_equal(parts.tau, 0.01)
    # colored along the palette by height
    pos = sim.to_numpy(parts.positions)
    from vicflow import palettes

    np.testing.assert_allclose(sim.to_numpy(parts.color), palettes.get("ember")(pos[:, 1]).T)
    sim.run_until(0.1, callback=s.release())
    assert len(sim.particles) == 800
    # the same scene gives the same particles
    again = s.simulation(backend="numpy")
    np.testing.assert_array_equal(sim.to_numpy(again.particles.positions), pos)


def test_particles_from_a_release_only_and_from_the_color_field():
    s = scene(
        """
        n = 32
        seed = 1
        [recipe]
        name = "turbulence"
        [particles]
        colors_from = "field"
        release = { times = [0.0, 1.0], counts = [0, 300] }
        where = { kind = "disk", center = [0.5, 0.5], radius = 0.2, edge = 0.0 }
        """
    )
    sim = s.simulation(backend="numpy")
    assert len(sim.particles) == 0
    sim.run_until(0.2, callback=s.release())
    n = len(sim.particles)
    assert 40 < n < 80
    pos = sim.to_numpy(sim.particles.positions)
    # released in the disk, then carried a little; a fixed seed, as some turbulent
    # fields (about 1 seed in 10) carry them further than this margin by t = 0.2
    assert np.all(np.hypot(pos[:, 0] - 0.5, pos[:, 1] - 0.5) < 0.2 + 2 / 32)


def test_overrides():
    assert parse_override("simulation.viscosity=1e-7") == ("simulation.viscosity", 1e-7)
    assert parse_override("recipe.palette=dusk") == ("recipe.palette", "dusk")
    assert parse_override('images.0.palette=["#000", "#fff"]')[1] == ["#000", "#fff"]
    s = scene(
        RT + '[[images]]\nfield = "color"\n',
        overrides=["simulation.viscosity=1e-7", "images.0.bits=16", ("run.until", 2.0)],
        n=32,
        seed=9,
    )
    assert s.spec["simulation"]["viscosity"] == 1e-7
    assert s.spec["images"][0]["bits"] == 16
    assert s.spec["run"]["until"] == 2.0
    assert (s.n, s.seed) == (32, 9)
    with pytest.raises(SceneError, match="key=value"):
        parse_override("nothing")
    with pytest.raises(SceneError, match="no such item"):
        scene(RT, overrides=["images.0.bits=16"])  # the default images are made later


def test_resolved_spec_is_a_scene_that_resolves_to_itself(tmp_path):
    for text in (RT, 'n = 32\nseed = 1\n[recipe]\nname = "stripes"\n[particles]\ncount = 5\n'):
        s = scene(text)
        again, _ = resolve(json.loads(json.dumps(_strip_none(s.spec))), tmp_path)
        assert again == s.spec


def test_a_seed_left_out_is_drawn_and_recorded():
    a, b = scene(RT.replace("seed = 5", "")), scene(RT.replace("seed = 5", ""))
    assert isinstance(a.seed, int) and a.seed != b.seed
    assert 0 <= a.seed < 10**9


def test_cells_value():
    assert cells_value("2e-3 h", 0.5) == 1e-3
    assert cells_value("h", 0.25) == 0.25
    assert cells_value("3*h", 0.5) == 1.5
    assert cells_value(0.1, 0.5) == 0.1


@pytest.mark.parametrize(
    "text, message",
    [
        ("n = 32\n[simulation]\nviscocity = 1\n[run]\nuntil=1", "did you mean 'viscosity'"),
        ("n = 32\n[run]\nframes = 3", "missing 'until'"),
        ("n = 32\n[run]\nuntil = 1\n[vorticity]\nkind = 'blob'", "kind must be one of"),
        ("n = 32\n[run]\nuntil = 1\n[vorticity]\nkind = 'vortex'\nradius = 1", "missing 'center'"),
        (
            "n = 32\n[run]\nuntil = 1\n[vorticity]\nkind = 'bands'\npalette = 'dusk'",
            "scalar field",
        ),
        ("n = 32\n[run]\nuntil = 1\n[[color]]\nkind = 'noise'\nscale=0.1\nop='multiply'", "first"),
        ("n = 32\n[run]\nuntil = 1\n[density]\nkind = 'luminance'", "needs a color"),
        ("vicflow = 99\n[run]\nuntil = 1", "upgrade vicflow"),
        ("n = 2\n[run]\nuntil = 1", "at least 4"),
        ("[recipe]\nname = 'stripes'\n[grid]\naspect = 2.0", "remove \\[grid\\]"),
        ("[recipe]\nname = 'nope'", "must be one of"),
        ("[run]\nuntil = 1\n[[images]]\nfield = 'density'", "no density"),
        ("[run]\nuntil = 1\n[[images]]\nfield = 'vorticity'\nvmin = 1", "both vmin and vmax"),
        ("[run]\nuntil = 1\n[trails]\nfade = 3", "needs \\[particles\\]"),
        ("[run]\nuntil = 1\n[particles]\ntau = 0.1", "count or a release"),
        ("[run]\nuntil = 1\n[color]\nkind='bands'\npalette='nope'", "nope"),
        ("[run]\nuntil = 1\nfoo = 1", "unknown key 'foo'"),
        ("[run]\nuntil = 1\n[preview]\nimage = 'nope'", "no image named"),
        ("[run]\nuntil = 1\n[color]\nkind='image'\npath='missing.png'", "no such file"),
        ("[run]\nuntil=1\n[particles]\ncount=3\ncolors_from='field'", "needs a color field"),
        (
            "[run]\nuntil=1\n[[sources]]\nkind='noise'\namplitude=1\nstart=1\nend=0.5",
            "after end",
        ),
    ],
)
def test_errors_say_where(text, message):
    with pytest.raises(SceneError, match=message):
        scene(text)


def test_errors_from_the_blocks_say_which(tmp_path):
    s = scene(
        "n = 16\n[run]\nuntil = 1\n[[density]]\nkind='constant'\n[[density]]\n"
        "kind='layers'\ncount=3\nvalues=[1, 2]"
    )
    with pytest.raises(SceneError, match=r"\[density\]\[1\] \(layers\).*3 numbers"):
        s.initial()


def test_from_file(tmp_path):
    path = tmp_path / "rt.toml"
    path.write_text(RT)
    s = Scene.from_file(path, n=32)
    assert s.n == 32 and s.base == tmp_path
    path.write_text("n = = 3")
    with pytest.raises(SceneError, match="rt.toml"):
        Scene.from_file(path)
    with pytest.raises(SceneError, match="cannot read"):
        Scene.from_file(tmp_path / "missing.toml")
    assert FORMAT_VERSION == 1


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_simulation_runs(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    sim = scene(RT).simulation(backend=backend)
    sim.run_until(0.2)
    assert np.isfinite(sim.kinetic_energy())
    assert sim.backend == backend


@pytest.mark.parametrize(
    "text, message",
    [
        ("[simulation]\nlimiter = 'foo'", "limiter must be one of"),
        ("[simulation]\ngravity = [0.0]", "two numbers"),
        ("[simulation]\nbuoyancy = 2.0", "needs a density"),
        ("[vorticity]\nkind='vortex'\ncenter=[0.5]\nradius=0.1\nstrength=1", "IndexError"),
        ("[obstacle]\nkind='constant'\nvalue=2.0", "cannot build the simulation"),
        (
            "[[sources]]\nkind='rate'\nfield='density'\nrate={kind='constant'}",
            "changes the density: the scene has none",
        ),
        ("[vorticity]\nkind='python'\nfunction='nosuchmodule:f'", "No module named"),
        (
            "[recipe]\nname='turbulence'\n[particles]\ncolors_from='field'\n"
            "release={times=[0,1], counts=[0,5]}\n[color]\nkind='constant'\nvalue=0.5",
            None,  # fine: the color field replaces the recipe's
        ),
    ],
)
def test_build_errors_are_scene_errors(text, message):
    def build():
        scene("n = 16\n[run]\nuntil = 1\nbackend = 'numpy'\n" + text).simulation()

    if message is None:
        build()
        return
    with pytest.raises(SceneError, match=message):
        build()


def test_modules_of_the_same_name_in_two_scenes(tmp_path):
    for name, value in (("a", 1.0), ("b", 2.0)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "helpers.py").write_text(f"VALUE = {value}\n")
        (tmp_path / name / "scene.py").write_text(
            "import numpy as np\nfrom helpers import VALUE\n"
            "def f(grid, seed):\n    return np.full(grid.shape, VALUE)\n"
        )
    values = [
        Scene.from_dict(
            {"n": 8, "run": {"until": 1}, "vorticity": {"kind": "python", "function": f}},
            tmp_path,
        ).initial()["vorticity"][0, 0]
        for f in ("a/scene.py:f", "b/scene.py:f")
    ]
    assert values == [1.0, 2.0]
    import sys

    assert "helpers" not in sys.modules


def test_the_old_name_of_density_diffusivity_is_still_read():
    """``diffusivity``, the name of density_diffusivity before vicflow 1.0."""
    base = """
        vicflow = 1
        n = 32
        [recipe]
        name = "rayleigh_taylor"
        [simulation]
        """
    old = scene(base + 'diffusivity = "2e-3 h"\n').initial()
    new = scene(base + 'density_diffusivity = "2e-3 h"\n').initial()
    assert old["density_diffusivity"] == new["density_diffusivity"] == 2e-3 * old["grid"].h
    assert "diffusivity" not in old
    with pytest.raises(SceneError, match="old name"):
        scene(base + "diffusivity = 1e-4\ndensity_diffusivity = 1e-4\n")


def test_gravity_without_density_or_particles():
    """A 0.4 scene could give gravity's default value without a density: still read."""
    base = """
        vicflow = 1
        n = 32
        [recipe]
        name = "turbulence"
        [simulation]
        """
    s = scene(base + "gravity = [0, -1]\n")
    assert "gravity" not in s.spec["simulation"]
    assert s.simulation(n=32, backend="numpy").gravity == (0.0, -1.0)
    with pytest.raises(SceneError, match="gravity needs a density"):
        scene(base + "gravity = [0, 1]\n")

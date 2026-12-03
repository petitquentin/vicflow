"""Palettes: parsing, Oklab conversion, interpolation, built-in palettes."""

import numpy as np
import pytest

from vicflow import palettes
from vicflow.palettes import Palette, oklab_to_srgb, srgb_to_oklab


def test_colors_parse_from_hex_and_rgb():
    p = Palette(["#ff8000", "#0f0", (0.0, 0.0, 1.0)])
    assert np.allclose(p.colors, [[1, 128 / 255, 0], [0, 1, 0], [0, 0, 1]])
    assert len(p) == 3


@pytest.mark.parametrize(
    "colors",
    [[], "#ff0000", ["#ff00"], ["#gg0000"], [(1.0, 0.0)], [(1.2, 0.0, 0.0)], [(-0.1, 0, 0)]],
)
def test_invalid_colors_are_rejected(colors):
    with pytest.raises(ValueError):
        Palette(colors)


def test_colors_are_read_only():
    p = Palette(["#000", "#fff"])
    with pytest.raises(ValueError):
        p.colors[0, 0] = 1.0


def test_oklab_reference_values():
    # Björn Ottosson's reference: white is L = 1, sRGB red is (0.62796, 0.22486, 0.12585)
    assert np.allclose(srgb_to_oklab([1.0, 1.0, 1.0]), [1, 0, 0], atol=1e-4)
    assert np.allclose(srgb_to_oklab([1.0, 0.0, 0.0]), [0.62796, 0.22486, 0.12585], atol=1e-4)
    assert np.allclose(srgb_to_oklab([0.0, 0.0, 0.0]), 0, atol=1e-12)


def test_oklab_round_trip():
    rgb = np.random.default_rng(0).random((100, 3))
    assert np.allclose(oklab_to_srgb(srgb_to_oklab(rgb)), rgb, atol=1e-9)


@pytest.mark.parametrize("space", ["oklab", "srgb"])
def test_interpolation_goes_through_the_colors(space):
    p = Palette(["#123456", "#abcdef", "#ff0000", "#00ff00"], space=space)
    assert np.allclose(p(np.linspace(0, 1, 4)).T, p.colors, atol=1e-9)
    assert np.allclose(p.sample(4), p.colors, atol=1e-9)
    # outside [0, 1], the end colors
    assert np.allclose(p(-1.0), p.colors[0], atol=1e-9)
    assert np.allclose(p(2.0), p.colors[-1], atol=1e-9)


def test_srgb_interpolation_is_linear_in_srgb():
    p = Palette([(0.0, 0.2, 1.0), (1.0, 0.6, 0.0)], space="srgb")
    assert np.allclose(p(0.25), [0.25, 0.3, 0.75])


def test_oklab_interpolation_is_perceptually_even():
    # black to white: the Oklab lightness grows linearly; sRGB values do not
    p = Palette(["#000000", "#ffffff"])
    t = np.linspace(0, 1, 11)
    lightness = srgb_to_oklab(p(t).T)[:, 0]
    assert np.allclose(lightness, t, atol=1e-6)
    # a gradient between two saturated colors keeps its chroma better than in sRGB
    pair = ["#ff0000", "#00ffff"]
    mid_ok = srgb_to_oklab(Palette(pair)(0.5))
    mid_rgb = srgb_to_oklab(Palette(pair, space="srgb")(0.5))
    assert np.hypot(*mid_ok[1:]) >= np.hypot(*mid_rgb[1:]) - 1e-9


def test_call_returns_a_color_field():
    p = Palette(["#000", "#fff"])
    assert p(0.5).shape == (3,)
    assert p(np.zeros((4, 5))).shape == (3, 4, 5)
    assert Palette(["#ff0000"])(np.zeros((2, 3))).shape == (3, 2, 3)
    assert np.allclose(Palette(["#ff0000"])(0.7), [1, 0, 0])


def test_sample_count_must_be_positive():
    with pytest.raises(ValueError):
        Palette(["#000"]).sample(0)


def test_reversed():
    p = palettes.get("dusk")
    r = p.reversed()
    assert np.allclose(r.colors, p.colors[::-1])
    assert r.name == "dusk_r"
    assert np.allclose(palettes.get("dusk_r").colors, r.colors)


def test_get():
    p = Palette(["#000", "#fff"])
    assert palettes.get(p) is p
    assert np.allclose(palettes.get(["#000", "#fff"]).colors, p.colors)
    with pytest.raises(ValueError, match="unknown palette"):
        palettes.get("no-such-palette")


@pytest.mark.parametrize("name", palettes.names())
def test_builtin_palettes(name):
    p = palettes.get(name)
    assert p.name == name
    assert len(p) >= 2
    c = p(np.linspace(0, 1, 101))
    assert np.all((c >= 0) & (c <= 1))
    assert name in repr(p)


def test_from_matplotlib():
    pytest.importorskip("matplotlib")
    p = Palette.from_matplotlib("viridis", count=5)
    assert len(p) == 5
    assert p.space == "srgb"
    assert np.allclose(p.colors[0], [0.267004, 0.004874, 0.329415], atol=1e-6)

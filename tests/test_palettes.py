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


# colorize


@pytest.mark.parametrize("space", ["oklab", "srgb"])
@pytest.mark.parametrize("name", palettes.names())
def test_colorize_matches_the_palette(name, space):
    p = Palette(palettes.get(name).colors, space=space)
    t = np.concatenate([np.random.default_rng(1).random(20000), np.linspace(0, 1, 4001)])
    # the table is exact on the palette's colors and close to its blend in between
    np.testing.assert_allclose(palettes.colorize(t, p, 0, 1), p(t), atol=5e-6, rtol=0)
    np.testing.assert_allclose(
        palettes.colorize(np.linspace(0, 1, len(p)), p, 0, 1), p.colors.T, atol=1e-12
    )


def test_colorize_range_and_clipping():
    p = palettes.get("dusk")
    f = np.array([[-3.0, -1.0], [0.0, 1.0], [2.0, 5.0]])  # (nx=3, ny=2)
    c = palettes.colorize(f, p, vmin=-1, vmax=1)
    assert c.shape == (3, 3, 2) and c.dtype == np.float64
    np.testing.assert_allclose(c, p((np.clip(f, -1, 1) + 1) / 2), atol=5e-6)
    np.testing.assert_allclose(c[:, 0, 0], p.colors[0], atol=1e-12)  # clipped low
    np.testing.assert_allclose(c[:, 2, 1], p.colors[-1], atol=1e-12)  # clipped high
    # default range: the field's minimum and maximum
    auto = palettes.colorize(f, p)
    np.testing.assert_allclose(auto, palettes.colorize(f, p, -3, 5))
    np.testing.assert_allclose(auto[:, 0, 0], p.colors[0], atol=1e-12)
    np.testing.assert_allclose(auto[:, 2, 1], p.colors[-1], atol=1e-12)
    # only one end given: the other from the field
    np.testing.assert_allclose(palettes.colorize(f, p, vmin=0), palettes.colorize(f, p, 0, 5))
    # vmin > vmax reverses the palette
    np.testing.assert_allclose(
        palettes.colorize(f, p, 1, -1), palettes.colorize(f, p.reversed(), -1, 1), atol=1e-12
    )


def test_colorize_constant_and_bad_fields():
    p = palettes.get("ink")
    c = palettes.colorize(np.zeros((4, 3)), p)
    np.testing.assert_allclose(c, p(np.full((4, 3), 0.5)), atol=5e-6)
    with pytest.raises(ValueError, match="differ"):
        palettes.colorize(np.zeros((4, 3)), p, 1, 1)
    with pytest.raises(ValueError, match="NaN"):
        palettes.colorize(np.array([0.0, np.nan]), p)
    with pytest.raises(ValueError, match="finite"):
        palettes.colorize(np.array([0.0, np.inf]), p)
    # infinite values with a finite range are clipped
    np.testing.assert_allclose(
        palettes.colorize(np.array([-np.inf, np.inf]), p, 0, 1), p.colors[[0, -1]].T, atol=1e-12
    )


def test_colorize_takes_names_lists_and_single_colors():
    f = np.linspace(0, 1, 7).reshape(7, 1)
    by_name = palettes.colorize(f, "sumi")
    np.testing.assert_allclose(by_name, palettes.colorize(f, palettes.get("sumi")))
    np.testing.assert_allclose(
        palettes.colorize(f, "sumi_r"), palettes.colorize(f, palettes.get("sumi").reversed())
    )
    two = palettes.colorize(f, ["#000000", "#ffffff"])
    np.testing.assert_allclose(two[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(two[:, -1], 1, atol=1e-12)
    one = palettes.colorize(f, ["#ff8000"])
    assert one.shape == (3, 7, 1)
    np.testing.assert_allclose(one[:, :, 0].T, np.tile([1, 128 / 255, 0], (7, 1)))
    with pytest.raises(ValueError, match="unknown palette"):
        palettes.colorize(f, "nope")


def test_colorize_torch_tensor():
    torch = pytest.importorskip("torch")
    from vicflow.backends.torch_backend import default_device

    f = torch.linspace(-1, 1, 12, device=default_device()).reshape(4, 3)
    c = palettes.colorize(f, "neon", -1, 1)
    np.testing.assert_allclose(c, palettes.colorize(f.cpu().numpy(), "neon", -1, 1))


def test_colorize_one_bound():
    p = palettes.get("dusk")
    f = np.linspace(0, 5, 6)
    # the other bound comes from the field
    np.testing.assert_allclose(palettes.colorize(f, p, vmin=1), palettes.colorize(f, p, 1, 5))
    np.testing.assert_allclose(palettes.colorize(f, p, vmax=4), palettes.colorize(f, p, 0, 4))
    # a field entirely beyond the one bound given gets that end's color, not a reversed palette
    first, last = p.colors[0][:, None], p.colors[-1][:, None]
    np.testing.assert_allclose(palettes.colorize(f, p, vmin=10), np.repeat(first, 6, 1))
    np.testing.assert_allclose(palettes.colorize(f, p, vmax=-1), np.repeat(last, 6, 1))
    np.testing.assert_allclose(palettes.colorize(np.zeros(3), p, vmin=0), np.repeat(first, 3, 1))
    np.testing.assert_allclose(palettes.colorize(np.ones(3), p, vmax=1), np.repeat(last, 3, 1))


def test_colorize_palettes_out_of_gamut():
    # an Oklab blend that leaves the sRGB gamut is clipped, with kinks between the
    # table entries: the docstring promises a few 1e-4 at most
    rng = np.random.default_rng(5)
    t = np.linspace(0, 1, 50001)
    worst = 0.0
    for colors in [["#0000ff", "#ffff00"]] + [rng.random((6, 3)) for _ in range(40)]:
        p = Palette(colors)
        worst = max(worst, np.abs(palettes.colorize(t, p, 0, 1) - p(t)).max())
    assert 1e-5 < worst < 1e-3


def test_colorize_torch_float64_keeps_its_precision():
    torch = pytest.importorskip("torch")
    f = np.random.default_rng(6).random((5, 4)) * 1e-7 + 0.5
    np.testing.assert_array_equal(
        palettes.colorize(torch.from_numpy(f), "ink"), palettes.colorize(f, "ink")
    )


def test_colorize_zero_dimensional_fields():
    p = palettes.get("dusk")
    c = palettes.colorize(0.5, p, 0, 1)
    assert c.shape == (3,)
    np.testing.assert_allclose(c, p(0.5), atol=5e-6)
    np.testing.assert_allclose(palettes.colorize(np.float64(3.0), p, 0, 1), p.colors[-1])

"""PNG input and output of fields."""

import warnings

import numpy as np
import png
import pytest

from vicflow import Grid
from vicflow.image import read_color, read_image, resample, write_image


def rows_of(path):
    """The raw pixel rows of a PNG, top first, as an array (height, width * planes)."""
    with open(path, "rb") as file:
        _, _, rows, info = png.Reader(file=file).asDirect()
        return np.vstack([np.asarray(r) for r in rows]), info


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_round_trip(tmp_path, bits, channels):
    rng = np.random.default_rng(0)
    f = rng.random((channels, 7, 5))
    write_image(tmp_path / "f.png", f, bits=bits)
    g = read_image(tmp_path / "f.png")
    assert g.shape == f.shape
    assert np.abs(g - f).max() <= 0.5 / (2**bits - 1) + 1e-12


def test_orientation(tmp_path):
    """Node (0, ny - 1) is the top-left pixel; x runs along rows, y up the columns."""
    f = np.zeros((3, 4, 2))  # nx = 4, ny = 2
    f[0, 0, 1] = 1  # red at x = 0, top
    f[2, 3, 0] = 1  # blue at x = 3, bottom
    write_image(tmp_path / "f.png", f)
    rows, info = rows_of(tmp_path / "f.png")
    assert (info["size"], info["planes"], info["bitdepth"]) == ((4, 2), 3, 8)
    top, bottom = rows.reshape(2, 4, 3)
    assert top[0].tolist() == [255, 0, 0] and top[1:].sum() == 0
    assert bottom[3].tolist() == [0, 0, 255] and bottom[:3].sum() == 0
    np.testing.assert_array_equal(read_image(tmp_path / "f.png"), f)


def test_grayscale_2d(tmp_path):
    f = np.linspace(-1, 1, 12).reshape(4, 3)
    write_image(tmp_path / "g.png", f, bits=16, vmin=-1, vmax=1)
    _, info = rows_of(tmp_path / "g.png")
    assert info["greyscale"] and info["bitdepth"] == 16
    g = read_image(tmp_path / "g.png", vmin=-1, vmax=1)
    assert g.shape == (1, 4, 3)
    np.testing.assert_allclose(g[0], f, atol=1 / 65535)


def test_values_are_clipped_and_nans_rejected(tmp_path):
    write_image(tmp_path / "c.png", np.array([[-0.5], [0.25], [1.5]]))  # nx = 3, ny = 1
    rows, _ = rows_of(tmp_path / "c.png")
    assert rows.ravel().tolist() == [0, 64, 255]
    with pytest.raises(ValueError, match="NaN"):
        write_image(tmp_path / "n.png", np.array([[0.0, np.nan]]))


@pytest.mark.parametrize(
    "kwargs, shape",
    [({"bits": 12}, (3, 4, 4)), ({}, (5, 4, 4)), ({}, (4,)), ({"vmin": 1.0}, (4, 4))],
)
def test_bad_arguments(tmp_path, kwargs, shape):
    with pytest.raises(ValueError):
        write_image(tmp_path / "x.png", np.zeros(shape), **kwargs)


def test_read_color_from_gray_alpha_and_palette(tmp_path):
    gray = np.array([[0, 128], [255, 64]], np.uint8)  # 2 x 2, rows from the top
    with open(tmp_path / "g.png", "wb") as f:
        png.Writer(2, 2, greyscale=True).write(f, gray)
    c = read_color(tmp_path / "g.png")
    assert c.shape == (3, 2, 2)
    assert np.all(c[0] == c[1]) and np.all(c[1] == c[2])
    assert c[0, 0, 1] == 0 and c[0, 0, 0] == 1  # top-left, bottom-left

    rgba = np.array([[255, 0, 0, 10, 0, 255, 0, 255]], np.uint8)  # 2 x 1
    with open(tmp_path / "a.png", "wb") as f:
        png.Writer(2, 1, greyscale=False, alpha=True).write(f, rgba)
    c = read_color(tmp_path / "a.png")
    assert c[:, :, 0].T.tolist() == [[1, 0, 0], [0, 1, 0]]

    palette = [(255, 0, 0), (0, 0, 255)]
    with open(tmp_path / "p.png", "wb") as f:
        png.Writer(2, 1, palette=palette, bitdepth=1).write(f, [[1, 0]])
    c = read_color(tmp_path / "p.png")
    assert c[:, :, 0].T.tolist() == [[0, 0, 1], [1, 0, 0]]


def test_torch_tensors_are_written(tmp_path):
    torch = pytest.importorskip("torch")
    from vicflow.backends.torch_backend import default_device

    f = torch.rand((3, 5, 4), device=default_device())
    write_image(tmp_path / "t.png", f, bits=16)
    g = read_image(tmp_path / "t.png")
    np.testing.assert_allclose(g, f.cpu().numpy(), atol=1 / 65535)
    write_image(tmp_path / "b.png", f.to(torch.bfloat16))  # numpy has no bfloat16
    np.testing.assert_allclose(read_image(tmp_path / "b.png"), g, atol=2 / 255)


# resample


@pytest.mark.parametrize("bx", ["periodic", "wall"])
@pytest.mark.parametrize("by", ["periodic", "wall"])
def test_resample_keeps_a_field_on_the_grid(bx, by):
    grid = Grid(12, 8, bx, by)
    f = np.random.default_rng(0).random((2, *grid.shape))
    np.testing.assert_array_equal(resample(f, grid), f)
    np.testing.assert_array_equal(resample(f[0], grid), f[0])


@pytest.mark.parametrize("source", [(7, 5), (40, 9), (13, 64), (300, 200)])
@pytest.mark.parametrize("boundary", ["periodic", "wall"])
def test_resample_shapes_constants_and_range(source, boundary):
    grid = Grid(16, 12, boundary, boundary)
    f = np.random.default_rng(1).random((3, *source))
    g = resample(f, grid)
    assert g.shape == (3, *grid.shape)
    # positive weights: no overshoot, and constants are kept
    assert g.min() >= f.min() - 1e-12 and g.max() <= f.max() + 1e-12
    np.testing.assert_allclose(resample(np.full(source, 0.3), grid), 0.3, rtol=1e-14)


def test_resample_upscaling_samples_land_on_nodes():
    # periodic: sample k sits at k/s of the period; doubling puts it on node 2k
    f = np.random.default_rng(2).random((10, 6))
    g = resample(f, Grid(20, 12))
    np.testing.assert_allclose(g[::2, ::2], f, rtol=1e-14)
    # halfway between two samples, wrapping around the period: their mean
    np.testing.assert_allclose(g[19, ::2], (f[9] + f[0]) / 2, rtol=1e-14)
    # walls: the first and last samples sit on the walls
    f = np.random.default_rng(3).random((11, 5))
    g = resample(f, Grid(20, 8, "wall", "wall"))
    assert g.shape == (21, 9)
    np.testing.assert_allclose(g[::2, ::2], f, rtol=1e-14)
    # mixed: periodic x, walls in y
    f = np.random.default_rng(4).random((8, 5))
    g = resample(f, Grid(16, 8, "periodic", "wall"))
    assert g.shape == (16, 9)
    np.testing.assert_allclose(g[::2, ::2], f, rtol=1e-14)
    np.testing.assert_allclose(g[15, ::2], (f[7] + f[0]) / 2, rtol=1e-14)  # wraps in x
    np.testing.assert_allclose(g[::2, 1], (f[:, 0] + f[:, 1]) / 2, rtol=1e-14)


def test_resample_interpolates_linear_functions_between_walls():
    x = np.linspace(0, 1, 9)
    f = (2 + 3 * x)[:, None] * np.ones((1, 5))
    grid = Grid(32, 6, "wall", "wall")
    xg, _ = grid.coords()
    np.testing.assert_allclose(resample(f, grid), 2 + 3 * xg * 32 / 32, rtol=1e-12)
    # shrinking too, away from the walls (where the tent is cut)
    f = (2 + 3 * np.linspace(0, 1, 129))[:, None] * np.ones((1, 7))
    g = resample(f, Grid(16, 6, "wall", "wall"))
    xg = np.arange(17) / 16
    np.testing.assert_allclose(g[1:-1, 0], 2 + 3 * xg[1:-1], rtol=1e-12)


def test_resample_smooth_periodic_field():
    def wave(n, m):
        x = np.arange(n)[:, None] / n
        y = np.arange(m)[None, :] / m
        return np.sin(2 * np.pi * x + 0.3) * np.cos(4 * np.pi * y)

    # enlarging is linear interpolation: error at most (spacing^2 / 8) max|f''| per axis
    bound = ((2 * np.pi / 128) ** 2 + (4 * np.pi / 96) ** 2) / 8
    err = np.abs(resample(wave(128, 96), Grid(512, 384)) - wave(512, 384)).max()
    assert 0.5 * bound < err <= bound
    # shrinking averages over the coarse spacing: a slight smoothing of the same order
    assert np.abs(resample(wave(512, 384), Grid(128, 96)) - wave(128, 96)).max() < bound


def test_resample_averages_details_finer_than_the_grid():
    # one-pixel stripes shrunk 4x: their mean, not moiré
    f = np.tile([0.0, 1.0], 256)[:, None] * np.ones((1, 8))
    np.testing.assert_allclose(resample(f, Grid(128, 8)), 0.5, rtol=1e-12)
    # non-integer ratio: still close to the mean
    assert np.abs(resample(f, Grid(100, 8)) - 0.5).max() < 0.05


def test_resample_bad_shapes():
    grid = Grid.square(8)
    for shape in [(4,), (1, 2, 3, 4), (0, 5)]:
        with pytest.raises(ValueError, match="expected"):
            resample(np.zeros(shape), grid)


def test_read_with_grid_resamples(tmp_path):
    f = np.random.default_rng(4).random((3, 30, 20))
    write_image(tmp_path / "c.png", f, bits=16)
    grid = Grid(64, 32, "periodic", "wall")
    c = read_color(tmp_path / "c.png", grid=grid)
    assert c.shape == (3, *grid.shape)
    np.testing.assert_allclose(c, resample(read_color(tmp_path / "c.png"), grid))
    g = read_image(tmp_path / "c.png", vmin=-1, vmax=1, grid=grid)
    np.testing.assert_allclose(g, resample(read_image(tmp_path / "c.png", vmin=-1, vmax=1), grid))


@pytest.mark.parametrize("boundary", ["periodic", "wall"])
def test_resample_single_pixel(boundary):
    g = resample(np.full((3, 1, 1), 0.25), Grid(8, 6, boundary, boundary))
    np.testing.assert_allclose(g, 0.25)


def test_resample_warns_about_vic2d_images():
    grid = Grid(16, 8, "periodic", "wall")
    with pytest.warns(UserWarning, match="vic2d") as record:
        resample(np.zeros((17, 9)), grid)  # vic2d: n + 1 pixels on the periodic axis
    assert record[0].filename == __file__  # points at the caller, not at vicflow
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resample(np.zeros((16, 9)), grid)
        resample(np.zeros((40, 30)), grid)


def test_resample_rejects_non_finite_values():
    for bad in (np.nan, np.inf):
        f = np.zeros((16, 4))
        f[0, 0] = bad
        with pytest.raises(ValueError, match="NaN"):
            resample(f, Grid(8, 4))
    with pytest.raises(ValueError, match="numeric"):
        resample(np.full((4, 4), "a"), Grid(8, 8))


def test_resample_types_and_copies():
    grid = Grid(8, 6)
    f = np.random.default_rng(7).random(grid.shape)
    g = resample(f, grid)
    assert g is not f and g.dtype == np.float64
    g[0, 0] = 5.0
    assert f[0, 0] != 5.0
    # integer pixels are resampled without converting the whole image first
    u = (np.random.default_rng(8).random((3, 20, 15)) * 255).astype(np.uint8)
    np.testing.assert_allclose(resample(u, grid), resample(u.astype(float), grid), rtol=1e-14)
    assert resample(u[:, :8, :6], grid).dtype == np.float64
    assert resample([[1, 2], [3, 4]], Grid(4, 4)).dtype == np.float64


def test_resample_torch_tensor():
    torch = pytest.importorskip("torch")
    from vicflow.backends.torch_backend import default_device

    f = torch.rand((3, 10, 7), device=default_device())
    g = resample(f, Grid(16, 12, "periodic", "wall"))
    np.testing.assert_allclose(g, resample(f.cpu().numpy(), Grid(16, 12, "periodic", "wall")))


def test_reading_a_vic2d_image_with_a_grid_warns_the_caller(tmp_path):
    write_image(tmp_path / "v.png", np.zeros((3, 17, 9)))
    with pytest.warns(UserWarning, match="vic2d") as record:
        read_color(tmp_path / "v.png", grid=Grid(16, 8, "periodic", "wall"))
    assert record[0].filename == __file__

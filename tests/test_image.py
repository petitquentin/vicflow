"""PNG input and output of fields."""

import numpy as np
import png
import pytest

from vicflow.image import read_color, read_image, write_image


def rows_of(path):
    """The raw pixel rows of a PNG, top first, as an array (height, width * planes)."""
    _, _, rows, info = png.Reader(filename=str(path)).asDirect()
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

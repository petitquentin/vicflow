"""examples/galets.py: paints the stones of a run on its images."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from vicflow.cli import main
from vicflow.image import read_image

EXAMPLES = Path(__file__).parent.parent / "examples"

SCENE = """
n = 64
seed = 3
[grid]
aspect = 2.0
x = "open"
y = "periodic"
[simulation]
viscosity = 1e-3
freestream = [1.0, 0.0]
[[color]]
kind = "stripes"
palette = ["#1c1a17", "#d8d0bf", "#6b7f6a"]
width = [0.01, 0.03]
[obstacle]
kind = "python"
function = "painters.py:pebbles"
count = 4
radius = [0.04, 0.06]
box = [0.2, 0.0, 0.6, 0.5]
gap = 0.02
[run]
until = 0.02
frames = 1
backend = "numpy"
[[images]]
field = "color"
bits = 16
[[images]]
field = "obstacle"
"""


def test_galets_paints_the_stones(tmp_path):
    shutil.copy(EXAMPLES / "painters.py", tmp_path)
    (tmp_path / "s.toml").write_text(SCENE)
    run = tmp_path / "run"
    assert main(["run", str(tmp_path / "s.toml"), "--out", str(run), "--quiet"]) == 0
    out = subprocess.run(
        [sys.executable, str(EXAMPLES / "galets.py"), str(run), "--images", "color"],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert "4 stones" in out.stdout
    for frame in ("color_00000.png", "color_00001.png"):
        before = read_image(run / "images" / "color" / frame)[:3]
        after = read_image(run / "images" / "color-galets" / frame)[:3]
        assert after.shape == before.shape
        stone = read_image(run / "images" / "obstacle" / frame.replace("color", "obstacle"))[0]
        # painted inside the stones, the water left alone away from them and their shadows
        inside, far = stone > 0.99, stone == 0
        assert np.abs(after - before)[:, inside].mean() > 0.05
        changed = np.abs(after - before).max(axis=0) > 1e-6
        assert changed[far].mean() < 0.2

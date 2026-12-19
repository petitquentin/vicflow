"""The vicflow command."""

import json
import subprocess
import sys

import pytest

from vicflow.cli import EXIT_DIVERGED, EXIT_SCENE, main

SCENE = """
n = 16
seed = 2
[color]
kind = "bands"
palette = "ocean"
[vorticity]
kind = "turbulence"
[run]
until = 0.1
frames = 2
backend = "numpy"
[raw]
fields = ["color", "vorticity"]
"""


@pytest.fixture
def scene_file(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text(SCENE)
    return path


def test_run_resume_render(scene_file, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["run", str(scene_file), "--out", str(out), "--n", "24", "--quiet"]) == 0
    spec = json.loads((out / "scene.json").read_text())
    assert spec["n"] == 24
    assert len(list((out / "images" / "color").glob("*.png"))) == 3
    assert main(["resume", str(out), "--until", "0.2", "--quiet"]) == 0
    assert len(list((out / "images" / "color").glob("*.png"))) == 5
    args = ["render", str(out), "--field", "vorticity", "--palette", "#000,#fff", "--quiet"]
    assert main(args) == 0
    assert len(list((out / "renders" / "vorticity").glob("*.png"))) == 5
    assert "5 images written" in capsys.readouterr().out


def test_run_overrides_and_progress(scene_file, tmp_path, capsys):
    out = tmp_path / "out"
    args = ["run", str(scene_file), "--out", str(out), "--until", "0.2", "--seed", "7"]
    assert main([*args, "--set", "run.frames=4", "--set", "images.0.bits=16"]) == 1  # no images
    assert "no such item" in capsys.readouterr().err
    assert main([*args, "--set", "run.frames=4"]) == 0
    spec = json.loads((out / "scene.json").read_text())
    # --until keeps the frames as far apart as in the file (0.1 / 4)
    assert (spec["seed"], spec["run"]["until"], spec["run"]["interval"]) == (7, 0.2, 0.025)
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("grid 16 x 16 (periodic, periodic), seed 7, numpy on cpu")
    assert sum(line.startswith("frame ") for line in lines) == 9


def test_resume_with_nothing_left_says_how_to_go_on(scene_file, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["run", str(scene_file), "--out", str(out), "--until", "0.05", "--quiet"]) == 0
    info = (out / "run.json").read_text()
    stats = (out / "stats.csv").read_text()
    capsys.readouterr()
    # the run ends where --until put it: nothing runs, nothing changes, and it says why
    assert main(["resume", str(out)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    err = captured.err
    assert err.startswith(f"vicflow: nothing to resume: {out} ends at t = 0.05")
    assert f"vicflow resume {out} --until 0.1\n" in err  # the end in its scene.toml
    assert "an earlier --until set this run's end to 0.05" in err
    assert "scene-files/#the-run-directory" in err
    assert (out / "run.json").read_text() == info
    assert (out / "stats.csv").read_text() == stats
    # --until the same time: the same
    assert main(["resume", str(out), "--until", "0.05"]) == 0
    assert "nothing to resume" in capsys.readouterr().err
    # at the scene's own end there is no later end to suggest
    assert main(["resume", str(out), "--until", "0.1", "--quiet"]) == 0
    assert main(["resume", str(out)]) == 0
    err = capsys.readouterr().err
    assert "--until T, with T after 0.1\n" in err
    assert "earlier --until" not in err


def test_errors_are_one_line(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text("[run]\nuntil = 1\n[simulation]\nviscocity = 1\n")
    assert main(["check", str(bad)]) == EXIT_SCENE
    err = capsys.readouterr().err
    assert err.startswith("vicflow: [simulation]: unknown key 'viscocity'")
    assert "Traceback" not in err
    assert main(["resume", str(tmp_path)]) == EXIT_SCENE
    assert main(["render", str(tmp_path / "nope")]) == EXIT_SCENE


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_blow_up_exits_with_its_code(tmp_path, capsys):
    path = tmp_path / "s.toml"
    path.write_text(
        SCENE.replace(
            "[run]",
            "[simulation]\ncheck_finite_every = 1\n[[sources]]\n"
            'kind = "rate"\nfield = "vorticity"\nrate = { kind = "constant", '
            "value = inf }\n[run]",
        )
    )
    assert main(["run", str(path), "--out", str(tmp_path / "o"), "--quiet"]) == EXIT_DIVERGED
    assert "blew up" in capsys.readouterr().err


def test_check_and_list(scene_file, capsys):
    assert main(["check", str(scene_file), "--set", "simulation.viscosity=1e-5"]) == 0
    spec = json.loads(capsys.readouterr().out)
    assert spec["simulation"]["viscosity"] == 1e-5 and spec["seed"] == 2
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "stripes" in out and "ember" in out and "vortex: center, radius, strength" in out


def test_the_installed_command():
    out = subprocess.run(
        [sys.executable, "-m", "vicflow", "--version"], capture_output=True, text=True, check=True
    )
    assert out.stdout.startswith("vicflow ")

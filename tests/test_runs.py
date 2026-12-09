"""Run directories: what a run writes, resuming bit for bit, rendering again."""

import csv
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from vicflow import SimulationDiverged
from vicflow.image import read_image, write_image
from vicflow.runs import Run, auto_range, render, render_run
from vicflow.scenefile import Scene, SceneError

# everything a resume must rebuild: sources (with noise), particles released
# over time, trails, raw fields of every kind
FULL = """
n = 32
seed = 3

[grid]
y = "wall"

[simulation]
viscosity = "2e-3 h"

[density]
kind = "interface"
position = 0.5
thickness = 0.02
amplitude = 0.01

[color]
kind = "bands"
palette = "dusk"

[[sources]]
kind = "noise"
amplitude = 0.5
end = 0.3

[particles]
count = 50
tau = 0.01
palette = "ember"
release = { times = [0.0, 0.4], counts = [50, 200] }

[trails]
fade = 5.0
draws = 2

[run]
until = 0.4
interval = 0.05
backend = "numpy"
checkpoint_every = 2

[[images]]
field = "color"

[[images]]
field = "vorticity"
bits = 16

[[images]]
field = "trails"
every = 2

[raw]
fields = ["color", "density", "vorticity", "speed", "trails"]
"""


def make(text, tmp_path, name="run", **kwargs):
    scene_file = tmp_path / f"{name}.toml"
    scene_file.write_text(text)
    scene = Scene.from_file(scene_file, **kwargs)
    return Run.create(scene, tmp_path / name, scene_file=scene_file, command=["test"])


def raw(directory, frame):
    with np.load(directory / "raw" / f"frame_{frame:05d}.npz") as data:
        return {k: data[k] for k in data.files}


def test_a_run_writes_its_directory(tmp_path):
    run = make(FULL, tmp_path)
    assert run.go(progress=None) == "finished"
    d = run.directory
    assert (d / "scene.toml").read_text() == FULL
    spec = json.loads((d / "scene.json").read_text())
    assert spec["seed"] == 3 and spec["n"] == 32
    info = json.loads((d / "run.json").read_text())
    assert info["status"] == "finished"
    assert info["command"] == ["test"]
    assert info["environment"]["backend"] == "numpy"
    assert info["environment"]["vicflow"]
    assert info["checkpoint"]["frame"] == 8 and info["checkpoint"]["time"] == 0.4
    assert info["checkpoint"]["steps"] == run.sim.step_count
    assert len(info["sessions"]) == 1 and info["sessions"][0]["to_time"] == 0.4
    assert info["ranges"]["vorticity"][1] > 0
    for name, count in (("color", 9), ("vorticity", 9), ("trails", 5)):
        files = sorted((d / "images" / name).glob("*.png"))
        assert len(files) == count, name
    assert sorted(p.name for p in (d / "images" / "trails").glob("*.png"))[1] == "trails_00002.png"
    img = read_image(d / "images" / "vorticity" / "vorticity_00004.png")
    assert img.shape == (3, 32, 33)
    rows = list(csv.DictReader(open(d / "stats.csv")))
    assert [int(r["frame"]) for r in rows] == list(range(9))
    assert float(rows[-1]["time"]) == 0.4
    assert int(rows[-1]["particles"]) == 200
    frame = raw(d, 8)
    assert frame["color"].dtype == np.float32 and frame["color"].shape == (3, 32, 33)
    assert frame["trails"].shape == (3, 32, 33)
    assert float(frame["time"]) == 0.4 and int(frame["frame"]) == 8
    np.testing.assert_allclose(
        frame["speed"], np.hypot(*(run.sim.to_numpy(a) for a in (run.sim.u, run.sim.v))), rtol=1e-6
    )
    assert sorted(p.name for p in (d / "checkpoints").iterdir()) == ["frame_00008"]
    assert sorted(p.name for p in (d / "checkpoints" / "frame_00008").iterdir()) == [
        "checkpoint.json",
        "state.npz",
        "trails.npy",
    ]
    assert not list(d.rglob("*.tmp*"))


def test_the_same_scene_runs_the_same(tmp_path):
    a, b = make(FULL, tmp_path, "a"), make(FULL, tmp_path, "b")
    a.go(progress=None)
    b.go(progress=None)
    for k in (0, 4, 8):
        for name, value in raw(a.directory, k).items():
            np.testing.assert_array_equal(value, raw(b.directory, k)[name])


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_resume_is_bit_for_bit(tmp_path, backend):
    if backend == "torch":
        pytest.importorskip("torch")
    text = FULL.replace('backend = "numpy"', f'backend = "{backend}"')
    whole = make(text, tmp_path, "whole")
    whole.go(progress=None)
    # stopped at t = 0.2 (a checkpoint), then resumed to the end
    half = make(text, tmp_path, "half", overrides=[("run.until", 0.2)])
    half.go(progress=None)
    assert json.loads((half.directory / "run.json").read_text())["checkpoint"]["frame"] == 4
    resumed = Run.resume(half.directory, until=0.4)
    assert resumed.sim.time == 0.2
    resumed.go(progress=None)
    for k in range(9):
        a, b = raw(whole.directory, k), raw(half.directory, k)
        for name in a:
            if name == "trails" and backend == "torch":
                # atomic sums on a GPU: the last bits vary from run to run (resumed or not)
                np.testing.assert_allclose(a[name], b[name], rtol=1e-5, atol=1e-7)
            else:
                np.testing.assert_array_equal(a[name], b[name], err_msg=f"frame {k} {name}")
    info = json.loads((half.directory / "run.json").read_text())
    assert info["until"] == 0.4 and len(info["sessions"]) == 2
    rows = list(csv.DictReader(open(half.directory / "stats.csv")))
    assert [int(r["frame"]) for r in rows] == list(range(9))  # frame 4 once


def test_resume_from_an_interrupted_run(tmp_path):
    """A run stopped between checkpoints redoes the frames after the last one."""
    run = make(FULL.replace("checkpoint_every = 2", "checkpoint_every = 3"), tmp_path)
    frames = []

    def stop(line):
        frames.append(line)
        if len(frames) == 5:  # frames 0-4 written, checkpoint at 3
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run.go(progress=stop)
    info = json.loads((run.directory / "run.json").read_text())
    assert info["status"] == "interrupted" and info["checkpoint"]["frame"] == 3
    again = Run.resume(run.directory)
    assert again.go(progress=None) == "finished"
    rows = list(csv.DictReader(open(run.directory / "stats.csv")))
    assert [int(r["frame"]) for r in rows] == list(range(9))  # frame 4 once
    whole = make(FULL, tmp_path, "whole")
    whole.go(progress=None)
    for name, value in raw(whole.directory, 8).items():
        np.testing.assert_array_equal(value, raw(run.directory, 8)[name])


def test_resumed_images_after_an_interruption(tmp_path):
    """The vorticity's range grows: the frames redone after a resume use the
    range of the checkpoint, not the one the interrupted session had reached."""
    text = FULL.replace("checkpoint_every = 2", "checkpoint_every = 3").replace(
        '[[sources]]\nkind = "noise"\namplitude = 0.5\nend = 0.3',
        '[[sources]]\nkind = "rate"\nfield = "vorticity"\n'
        'rate = { kind = "vortex", center = [0.5, 0.5], radius = 0.2, strength = 400.0 }',
    )
    assert "strength = 400.0" in text
    whole = make(text, tmp_path, "whole")
    whole.go(progress=None)
    run = make(text, tmp_path, "cut")
    lines = []

    def stop(line):
        lines.append(line)
        if len(lines) == 6:  # frames 0-5 written, checkpoint at 3
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run.go(progress=stop)
    Run.resume(run.directory).go(progress=None)
    for k in range(9):
        name = f"vorticity_{k:05d}.png"
        a = read_image(whole.directory / "images" / "vorticity" / name)
        b = read_image(run.directory / "images" / "vorticity" / name)
        np.testing.assert_array_equal(a, b, err_msg=name)


def test_a_torn_checkpoint_is_ignored(tmp_path, monkeypatch):
    """Interrupted while writing a checkpoint: the previous one is used, whole."""
    import vicflow.runs

    run = make(FULL, tmp_path)
    real = vicflow.runs.np.save
    calls = []

    def save(path, *args, **kwargs):  # the trails of the checkpoint at frame 4
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(path, *args, **kwargs)

    monkeypatch.setattr(vicflow.runs.np, "save", save)
    with pytest.raises(KeyboardInterrupt):
        run.go(progress=None)
    monkeypatch.setattr(vicflow.runs.np, "save", real)
    assert [p.name for p in (run.directory / "checkpoints").iterdir()] == ["frame_00002"]
    again = Run.resume(run.directory)
    assert again.sim.time == pytest.approx(0.1) and again.resumed_at == 2
    again.go(progress=None)
    whole = make(FULL, tmp_path, "whole")
    whole.go(progress=None)
    for name, value in raw(whole.directory, 8).items():
        np.testing.assert_array_equal(value, raw(run.directory, 8)[name])
    rows = list(csv.DictReader(open(run.directory / "stats.csv")))
    assert [int(r["frame"]) for r in rows] == list(range(9))


def test_a_failed_start_leaves_nothing(tmp_path):
    bad = FULL.replace("[[images]]", '[obstacle]\nkind = "constant"\nvalue = 3.0\n\n[[images]]', 1)
    with pytest.raises(SceneError, match="cannot build"):
        make(bad, tmp_path)
    assert not (tmp_path / "run").exists()
    make(FULL, tmp_path)  # the same directory, again


def test_resume_refuses_to_go_back(tmp_path):
    run = make(FULL, tmp_path, overrides=[("run.until", 0.2)])
    run.go(progress=None)
    with pytest.raises(SceneError, match="before the checkpoint"):
        Run.resume(run.directory, until=0.1)


def test_a_blow_up_is_recorded(tmp_path):
    text = """
    n = 16
    [simulation]
    check_finite_every = 1
    [[sources]]
    kind = "rate"
    field = "vorticity"
    start = 0.05
    rate = { kind = "constant", value = nan }
    [run]
    until = 0.2
    frames = 4
    backend = "numpy"
    """
    run = make(text, tmp_path)
    with pytest.raises(SimulationDiverged):
        run.go(progress=None)
    info = json.loads((run.directory / "run.json").read_text())
    assert info["status"] == "diverged"
    assert "not finite" in info["sessions"][0]["error"]


def test_an_error_while_writing_stops_the_run(tmp_path, monkeypatch):
    import vicflow.runs

    calls = []

    def failing(path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 4:
            raise OSError("disk full")

    monkeypatch.setattr(vicflow.runs, "write_image", failing)
    run = make(FULL, tmp_path)
    with pytest.raises(OSError, match="disk full"):
        run.go(progress=None)
    info = json.loads((run.directory / "run.json").read_text())
    assert info["status"] == "failed"
    assert info["sessions"][0]["error"] == "OSError: disk full"
    assert len(calls) < 9  # stopped, not carried on to the end


def test_a_run_reads_its_own_inputs(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "helpers.py").write_text("def level(a):\n    return a\n")
    (tmp_path / "src" / "f.py").write_text(
        "import numpy as np\nfrom helpers import level\n"
        "def blob(grid, seed, a=1.0):\n    return np.full(grid.shape, level(a))\n"
    )
    write_image(tmp_path / "src" / "f.png", np.linspace(0, 1, 16 * 16).reshape(16, 16))
    text = """
    n = 16
    seed = 1
    [vorticity]
    kind = "python"
    function = "src/f.py:blob"
    a = 0.5
    [color]
    kind = "image"
    path = "src/f.png"
    [run]
    until = 0.1
    frames = 1
    backend = "numpy"
    """
    run = make(text, tmp_path)
    spec = json.loads((run.directory / "scene.json").read_text())
    assert spec["vorticity"][0]["function"] == "inputs/code/f.py:blob"
    assert spec["color"][0]["path"] == "inputs/f.png"
    # with the modules next to it, and no bytecode left behind
    assert sorted(p.name for p in (run.directory / "inputs" / "code").iterdir()) == [
        "f.py",
        "helpers.py",
    ]
    for name in ("f.py", "helpers.py", "f.png"):  # the run no longer needs the originals
        (tmp_path / "src" / name).unlink()
    again = Scene.from_file(run.directory / "scene.json")
    np.testing.assert_array_equal(again.initial()["vorticity"], 0.5)
    run.go(progress=None)


def test_scene_json_reruns_the_run(tmp_path):
    first = make(FULL, tmp_path, "first")
    first.go(progress=None)
    scene = Scene.from_file(first.directory / "scene.json")
    second = Run.create(
        scene, tmp_path / "second", scene_file=first.directory / "scene.json", command=["t"]
    )
    second.go(progress=None)
    assert (second.directory / "scene-original.json").exists()
    for name, value in raw(first.directory, 8).items():
        np.testing.assert_array_equal(value, raw(second.directory, 8)[name])


def test_a_run_refuses_a_directory_in_use(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "something").write_text("")
    with pytest.raises(SceneError, match="not empty"):
        make(FULL, tmp_path)
    with pytest.raises(SceneError, match="not a run directory"):
        Run.resume(tmp_path / "run")


def test_render_again(tmp_path):
    run = make(FULL, tmp_path)
    run.go(progress=None)
    images = Scene.from_dict(
        {**tomllib.loads(FULL), "images": [{"field": "density", "palette": "ember", "bits": 16}]}
    ).spec["images"]
    count = render_run(run.directory, images, progress=None)
    assert count == 9
    out = read_image(run.directory / "renders" / "density" / "density_00008.png")
    expected = render(raw(run.directory, 8)["density"].astype(float), images[0], None)
    np.testing.assert_allclose(out, expected, atol=1 / 65535)
    # the vorticity: one range over all the frames
    count = render_run(run.directory, None, tmp_path / "again", progress=None)
    assert count == 9 + 9 + 5
    top = max(np.abs(raw(run.directory, k)["vorticity"]).max() for k in range(9))
    got = read_image(tmp_path / "again" / "vorticity" / "vorticity_00000.png")
    mid = render(
        raw(run.directory, 0)["vorticity"].astype(float),
        {"name": "v", "field": "vorticity", "palette": ["#1f3d7a", "#f2efe8", "#8c2a22"]},
        (-top, top),
    )
    np.testing.assert_allclose(got, mid, atol=1 / 65535)


def test_render_needs_raw_fields(tmp_path):
    run = make(FULL.split("[raw]")[0], tmp_path)
    run.go(progress=None)
    with pytest.raises(SceneError, match="no raw fields"):
        render_run(run.directory, progress=None)


def test_float16_raw_and_downsampled_images(tmp_path):
    text = FULL.replace("[raw]", '[raw]\ndtype = "float16"').replace(
        "bits = 16", "bits = 16\ndownsample = 4"
    )
    run = make(text, tmp_path)
    run.go(progress=None)
    assert raw(run.directory, 2)["color"].dtype == np.float16
    img = read_image(run.directory / "images" / "vorticity" / "vorticity_00002.png")
    assert img.shape == (3, 8, 8)


def test_render_ranges():
    assert auto_range("vorticity", np.array([-2.0, 1.0])) == (-2.0, 2.0)
    assert auto_range("speed", np.array([0.0, 3.0]), (0.0, 5.0)) == (0.0, 5.0)
    assert auto_range("speed", np.zeros(3)) is None
    image = {"name": "c", "field": "color", "vmin": 0.0, "vmax": 2.0}
    np.testing.assert_allclose(render(np.ones((3, 4, 4)), image, None), 0.5)
    with pytest.raises(SceneError, match="2-channel"):
        render(np.ones((2, 4, 4)), image, None)
    gray = render(np.ones((1, 4, 4)), image, None)  # one channel: painted gray
    assert gray.shape == (3, 4, 4)


EXAMPLES = sorted((Path(__file__).parent.parent / "examples" / "scenes").glob("*.toml"))


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_example_scenes_run(path, tmp_path):
    scene = Scene.from_file(
        path, n=32, overrides=[("run.until", 0.05), ("run.frames", 1), ("run.backend", "numpy")]
    )
    run = Run.create(scene, tmp_path / "run", scene_file=path, command=["test"])
    assert run.go(progress=None) == "finished"
    for image in scene.spec["images"]:
        assert len(list((tmp_path / "run" / "images" / image["name"]).glob("*.png"))) == 2

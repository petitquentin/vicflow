"""Run directories: a scene run to disk, with everything needed to trust it later.

``vicflow run scene.toml`` (or :meth:`Run.create` and :meth:`Run.go`) makes::

    runs/stripes-20261209-143012/
        scene.toml        the scene file, as written
        scene.json        the scene with every default filled in (seed included):
                          a scene file itself, that reruns the same run
        inputs/           copies of the files the scene reads (images, Python)
        run.json          provenance: versions, device, command, times, status
        stats.csv         one line per frame: time, steps, speed, energy
        images/<name>/    the images, <name>_00000.png, ...
        raw/              the fields of each frame (float32 or float16), when
                          [raw] asks for them: `vicflow render` redraws them
        checkpoints/      frame_<k>/ the state for `vicflow resume`

A run is checkpointed at frame times, so ``vicflow resume DIR`` (also to a
later time) continues from the last checkpoint as if it had not stopped: on
the same machine, bit for bit (except the trails on a GPU, whose atomic sums
vary in their last bits from run to run, resumed or not). The sources and the particles' release are
rebuilt from ``scene.json``; the particles' trails image and the image
ranges are saved with the checkpoint, which is a folder written whole or
not at all.

This module is experimental: the layout may still change between minor
versions.
"""

from __future__ import annotations

import copy
import csv
import datetime
import json
import math
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import __version__
from .grid import Grid
from .image import write_image
from .palettes import colorize
from .scenefile import DEFAULT_RANGES, Scene, SceneError
from .solver import Simulation, SimulationDiverged

RUN_FORMAT = 1
STATS = (
    "frame",
    "time",
    "steps",
    "dt",
    "max_speed",
    "max_vorticity",
    "kinetic_energy",
    "particles",
    "wall_seconds",
)


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _strip_none(value):
    if isinstance(value, dict):
        return {k: _strip_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_strip_none(v) for v in value]
    return value


def _write_json(path: Path, data) -> None:
    """Write ``data`` atomically (a temporary file renamed over ``path``)."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(_strip_none(data), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def latest_checkpoint(directory: Path) -> Path | None:
    """The folder of a run's last complete checkpoint, or None."""
    folders = [p for p in (Path(directory) / "checkpoints").glob("frame_*") if p.name[6:].isdigit()]
    return max(folders, key=lambda p: int(p.name[6:]), default=None)


def read_info(directory: Path) -> dict:
    """The ``run.json`` of a run directory."""
    path = Path(directory) / "run.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SceneError(f"{directory} is not a run directory (no run.json)") from None
    except (OSError, ValueError) as e:
        raise SceneError(f"cannot read {path}: {e}") from None


def _git(directory: Path) -> dict | None:
    """The commit of the vicflow source tree, if it runs from a git checkout."""
    try:

        def git(*args):
            return subprocess.run(
                ["git", "-C", str(directory), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()

        top = Path(git("rev-parse", "--show-toplevel"))
        if not (top / "src" / "vicflow").is_dir():
            return None
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.SubprocessError):
        return None


def environment(sim: Simulation) -> dict:
    """Where a simulation runs: versions, backend, device, kernel."""
    b = sim._backend
    env = {
        "vicflow": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "backend": b.name,
        "device": str(b.device),
        "dtype": str(b.dtype).removeprefix("torch."),
        "fused_kernel": getattr(b, "fused_kernel_name", None),
    }
    if b.name == "torch":
        import torch

        env["torch"] = torch.__version__
        if str(b.device).startswith("cuda"):
            env["gpu"] = torch.cuda.get_device_name(b.device)
    git = _git(Path(__file__).parent)
    if git:
        env["git"] = git
    return env


# --- rendering -----------------------------------------------------------------


def field_array(sim: Simulation, name: str, trails=None) -> np.ndarray:
    """A field of a simulation for an image, as NumPy: ``(nx, ny)`` or ``(c, nx, ny)``."""
    if name == "speed":
        u, v = sim.to_numpy(sim.u), sim.to_numpy(sim.v)
        return np.hypot(u, v)
    if name == "trails":
        return sim.to_numpy(trails.image)
    value = getattr(sim, name)
    if value is None:
        raise SceneError(f"this simulation has no {name} field")
    return sim.to_numpy(value)


def auto_range(field: str, value: np.ndarray, previous=None) -> tuple[float, float] | None:
    """The range of a vorticity or speed image without ``vmin`` and ``vmax``.

    ``[-m, m]`` for the vorticity, ``[0, m]`` for the speed, ``m`` the
    field's largest magnitude, or the ``previous`` range's if larger: over
    a run, the range only grows, so a flow that dies down keeps its
    brightness and one that starts from rest does not saturate. None while
    the field is zero.
    """
    m = float(np.max(np.abs(value)))
    if previous is not None:
        m = max(m, float(previous[1]))
    if not (m > 0 and math.isfinite(m)):
        return None
    return (-m, m) if field == "vorticity" else (0.0, m)


def render(value: np.ndarray, image: dict, vrange: tuple[float, float] | None) -> np.ndarray:
    """An image ``(channels, px, py)`` in ``[0, 1]`` of a field, by an ``[[images]]`` spec.

    ``vrange`` is the field's range when the spec has none (``auto_range``),
    or None for a field that is still zero.
    """
    if "vmin" in image:
        lo, hi = image["vmin"], image["vmax"]
    elif vrange is not None:
        lo, hi = vrange
    else:  # a field still zero: any range shows it
        lo, hi = (-1.0, 1.0) if image["field"] == "vorticity" else (0.0, 1.0)
    if value.ndim == 3 and len(value) == 1:
        value = value[0]
    if value.ndim == 3:
        if len(value) not in (3, 4):
            raise SceneError(
                f"image {image['name']}: a {len(value)}-channel field has no colors to show; "
                "give it one or three channels"
            )
        if "palette" in image:
            raise SceneError(f"image {image['name']}: a palette only paints one-channel fields")
        out = (value[:3] - lo) / (hi - lo)
    else:
        out = colorize(value, image.get("palette", ["#000000", "#ffffff"]), lo, hi)
    np.clip(out, 0.0, 1.0, out=out)
    k = image.get("downsample", 1)
    if k > 1:
        c, nx, ny = out.shape
        if nx < k or ny < k:
            raise SceneError(f"image {image['name']}: downsample {k} is larger than the field")
        out = out[:, : nx // k * k, : ny // k * k].reshape(c, nx // k, k, ny // k, k).mean((2, 4))
    return out


def _frame_name(name: str, frame: int) -> str:
    return f"{name}_{frame:05d}.png"


# --- runs ----------------------------------------------------------------------


class _Writer:
    """Runs jobs (drawing and writing a frame) in a thread, while the simulation goes on.

    One job runs and one waits at most, so at most three frames are held in
    memory (the one being read included). PNG encoding takes about as long
    as tens of steps on a GPU, which would otherwise wait. An error in a job
    is raised by the next :meth:`submit`, :meth:`wait` or :meth:`close`; the
    jobs after it are skipped.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._work, name="vicflow-writer", daemon=True)
        self._thread.start()

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                if self._error is None:
                    job()
            except BaseException as e:  # raised in the main thread
                self._error = e
            finally:
                self._queue.task_done()

    def _raise(self) -> None:
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    def submit(self, job: Callable[[], None]) -> None:
        self._raise()
        self._queue.put(job)

    def wait(self) -> None:
        """Until every job submitted is done."""
        self._queue.join()
        self._raise()

    def close(self, raise_error: bool = True) -> None:
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join()
        if raise_error:
            self._raise()


def _relocate(scene: Scene, directory: Path) -> dict:
    """Copy the scene's input files into ``directory/inputs``; the spec pointing there.

    A Python file is copied with the other ``.py`` files of its folder (the
    modules it may import), into a folder of its own; not its subfolders
    (packages), which the run then still imports from where they are.
    """
    mapping = {}
    used: set[str] = set()
    code_folders: dict[Path, str] = {}

    def unique(name: str) -> str:
        stem, dot, suffix = name.partition(".")
        i = 1
        while name in used:
            name = f"{stem}-{i}{dot}{suffix}"
            i += 1
        used.add(name)
        return name

    for written in dict.fromkeys(scene.files):
        source = (scene.base / written).resolve()
        (directory / "inputs").mkdir(exist_ok=True)
        if source.suffix == ".py":
            if source.parent not in code_folders:
                folder = unique("code")
                code_folders[source.parent] = folder
                (directory / "inputs" / folder).mkdir()
                for module in source.parent.glob("*.py"):
                    shutil.copy2(module, directory / "inputs" / folder / module.name)
            mapping[written] = f"inputs/{code_folders[source.parent]}/{source.name}"
        else:
            name = unique(source.name)
            shutil.copy2(source, directory / "inputs" / name)
            mapping[written] = f"inputs/{name}"

    def walk(value):
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, str):
            if value in mapping:
                return mapping[value]
            module, sep, name = value.rpartition(":")
            if sep and module in mapping:
                return f"{mapping[module]}:{name}"
        return value

    return walk(scene.spec)


class Run:
    """A scene running into a directory (see the module's docstring).

    Make one with :meth:`create` (a new run) or :meth:`resume`, then
    :meth:`go`.
    """

    def __init__(self, directory: Path, scene: Scene, sim: Simulation, info: dict) -> None:
        self.directory = Path(directory)
        self.scene = scene
        self.sim = sim
        self.info = info
        self.release = scene.release()
        spec = scene.spec
        self.images = spec["images"]
        self.raw = spec.get("raw")
        self.trails = None
        if "trails" in spec:
            from .particles import Trails

            t = spec["trails"]
            self.trails = Trails(
                sim,
                fade=t["fade"],
                background=t["background"],
                blur=t["blur"],
                obstacle_shade=t["obstacle_shade"],
                channels=(3 if sim.particles.color is None else int(sim.particles.color.shape[1])),
            )
        self.draws = spec["trails"]["draws"] if self.trails is not None else 1
        # the image ranges so far, and the frame a resumed run starts after
        self.ranges: dict[str, list[float]] = {}
        self.resumed_at: int | None = None

    # -- making one --

    @classmethod
    def create(
        cls,
        scene: Scene,
        directory: str | Path,
        *,
        scene_file: str | Path | None = None,
        backend: str | None = None,
        device: str | None = None,
        dtype=None,
        command: list[str] | None = None,
    ) -> Run:
        """A new run of ``scene`` into ``directory``, which must not exist or be empty.

        ``scene_file`` is copied as ``scene.toml`` (the file as written;
        ``scene-original.json`` for the ``scene.json`` of another run).
        """
        directory = Path(directory)
        if directory.exists() and any(directory.iterdir()):
            raise SceneError(f"{directory} is not empty: choose another --out, or resume it")
        existed = directory.exists()
        directory.mkdir(parents=True, exist_ok=True)
        try:
            return cls._create(scene, directory, scene_file, backend, device, dtype, command)
        except BaseException:
            # nothing half made left behind: the same --out can be used again
            if existed:
                for child in directory.iterdir():
                    shutil.rmtree(child) if child.is_dir() else child.unlink()
            else:
                shutil.rmtree(directory, ignore_errors=True)
            raise

    @classmethod
    def _create(cls, scene, directory, scene_file, backend, device, dtype, command) -> Run:
        if scene_file is not None:
            suffix = Path(scene_file).suffix
            name = "scene.toml" if suffix == ".toml" else f"scene-original{suffix}"
            shutil.copy2(scene_file, directory / name)
        spec = _relocate(scene, directory)
        _write_json(directory / "scene.json", spec)
        # the scene as the run will rebuild it: from its own copies
        scene = Scene.from_file(directory / "scene.json")
        sim = scene.simulation(backend=backend, device=device, dtype=dtype)
        info = {
            "format": RUN_FORMAT,
            "status": "created",
            "created": _now(),
            "command": command if command is not None else sys.argv,
            "until": scene.spec["run"]["until"],
            "grid": {
                "nx": sim.grid.nx,
                "ny": sim.grid.ny,
                "x_boundary": sim.grid.x_boundary,
                "y_boundary": sim.grid.y_boundary,
            },
            "parameters": {
                "viscosity": sim.viscosity,
                "dt": sim.dt,
                "courant": sim.courant,
                "time_order": sim.time_order,
                "limiter": sim.limiter,
            },
            "environment": environment(sim),
            "sessions": [],
        }
        run = cls(directory, scene, sim, info)
        if run.release is not None:
            run.release(sim)  # the particles of time 0
            if run.trails is not None:
                run.trails.reset()
        _write_json(directory / "run.json", info)
        return run

    @classmethod
    def resume(
        cls,
        directory: str | Path,
        *,
        until: float | None = None,
        backend: str | None = None,
        device: str | None = None,
        dtype=None,
    ) -> Run:
        """The run in ``directory``, from its last checkpoint; ``until`` changes its end."""
        directory = Path(directory)
        info = read_info(directory)
        folder = latest_checkpoint(directory)
        if folder is None:
            raise SceneError(f"{directory} has no checkpoint to resume from")
        try:
            meta = json.loads((folder / "checkpoint.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise SceneError(f"cannot read {folder / 'checkpoint.json'}: {e}") from None
        scene = Scene.from_file(directory / "scene.json")
        sim = Simulation.load(
            folder / "state.npz",
            backend=backend,
            device=device,
            dtype=dtype,
            sources=scene.sources(Grid(**info["grid"])),
        )
        if until is not None:
            if until < sim.time:
                raise SceneError(f"--until {until} is before the checkpoint, at t = {sim.time}")
            info["until"] = float(until)
        run = cls(directory, scene, sim, info)
        if run.trails is not None:
            run.trails.image = sim._backend.asarray(np.load(folder / "trails.npy"))
        run.ranges = {k: list(v) for k, v in meta["ranges"].items()}
        run.resumed_at = meta["frame"]
        info["checkpoint"] = meta
        info["environment"] = environment(sim)
        return run  # nothing changed on disk until go()

    def last_frame(self) -> int:
        """The number of the run's last frame, at or before its end."""
        return math.floor(self.info["until"] / self.scene.spec["run"]["interval"] + 1e-9)

    # -- running --

    def _save_info(self) -> None:
        self.info["ranges"] = self.ranges
        _write_json(self.directory / "run.json", self.info)

    def _value(self, field: str) -> np.ndarray:
        return field_array(self.sim, field, self.trails)

    def _write_frame(self, frame: int, writer: _Writer | None = None) -> None:
        """Write a frame's images and raw fields: read here, drawn and written by ``writer``."""
        values: dict[str, np.ndarray] = {}

        def value(field):
            if field not in values:
                values[field] = self._value(field)  # a NumPy copy (to_numpy)
            return values[field]

        images = []
        for image in self.images:
            if frame % image["every"]:
                continue
            field = image["field"]
            if "vmin" not in image and DEFAULT_RANGES[field] is None:
                r = auto_range(field, value(field), self.ranges.get(field))
                if r is not None:
                    self.ranges[field] = list(r)
            images.append((image, value(field), self.ranges.get(field)))
        raw = None
        if self.raw is not None and frame % self.raw["every"] == 0:
            raw = {f: value(f) for f in self.raw["fields"]}
        when = {"time": np.float64(self.sim.time), "step": np.int64(self.sim.step_count)}

        def job():
            for image, v, vrange in images:
                folder = self.directory / "images" / image["name"]
                folder.mkdir(parents=True, exist_ok=True)
                rgb = render(v, image, vrange)
                write_image(folder / _frame_name(image["name"], frame), rgb, bits=image["bits"])
            if raw is not None:
                folder = self.directory / "raw"
                folder.mkdir(exist_ok=True)
                arrays = {f: v.astype(self.raw["dtype"]) for f, v in raw.items()}
                path = folder / f"frame_{frame:05d}.npz"
                tmp = folder / f".{path.name}.{uuid.uuid4().hex}.tmp.npz"
                try:
                    np.savez(tmp, **arrays, **when, frame=np.int64(frame))
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)

        if writer is None:
            job()
        else:
            writer.submit(job)

    def _stats(self, frame: int, wall: float) -> dict:
        sim = self.sim
        return {
            "frame": frame,
            "time": f"{sim.time:.9g}",
            "steps": sim.step_count,
            "dt": "" if sim.last_dt is None else f"{sim.last_dt:.6g}",
            "max_speed": f"{sim.max_speed():.6g}",
            "max_vorticity": f"{sim.max_vorticity():.6g}",
            "kinetic_energy": f"{sim.kinetic_energy():.9g}",
            "particles": 0 if sim.particles is None else len(sim.particles),
            "wall_seconds": f"{wall:.3f}",
        }

    def _checkpoint(self, frame: int) -> None:
        """Write ``checkpoints/frame_<frame>/`` whole, or not at all.

        The state, the trails image and ``checkpoint.json`` (frame, time,
        image ranges) are written into a temporary folder, renamed into
        place at once: an interrupted checkpoint leaves the previous one.
        """
        root = self.directory / "checkpoints"
        root.mkdir(exist_ok=True)
        tmp = root / f".frame_{frame:05d}.{uuid.uuid4().hex}.tmp"
        final = root / f"frame_{frame:05d}"
        meta = {
            "frame": frame,
            "time": self.sim.time,
            "steps": self.sim.step_count,
            "ranges": copy.deepcopy(self.ranges),
        }
        try:
            tmp.mkdir()
            self.sim.save(tmp / "state.npz")
            if self.trails is not None:
                np.save(tmp / "trails.npy", self.sim.to_numpy(self.trails.image))
            (tmp / "checkpoint.json").write_text(json.dumps(meta, indent=2) + "\n")
            if final.exists():
                shutil.rmtree(final)
            os.replace(tmp, final)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if not self.scene.spec["run"]["keep_checkpoints"]:
            for old in root.glob("frame_*"):
                if old != final and old.is_dir():
                    shutil.rmtree(old, ignore_errors=True)
        self.info["checkpoint"] = meta
        self._save_info()

    def go(self, progress: Callable[[str], None] | None = print) -> str:
        """Run to the end, writing frames; returns the status, ``"finished"``.

        A blow-up (:class:`~vicflow.SimulationDiverged`), Ctrl-C or another
        error is recorded in ``run.json`` (status ``"diverged"``,
        ``"interrupted"`` or ``"failed"``), then raised again: the last
        checkpoint stays. Frames are drawn and written in a thread while the
        simulation goes on; a checkpoint waits until its frames are on disk.
        """
        info, sim, spec = self.info, self.sim, self.scene.spec
        interval = spec["run"]["interval"]
        until = info["until"]
        every = spec["run"]["checkpoint_every"]
        last = self.last_frame()
        session = {"started": _now(), "from_time": sim.time, "from_steps": sim.step_count}
        info["sessions"].append(session)
        info["status"] = "running"
        self._save_info()
        stats_path = self.directory / "stats.csv"
        resumed_at = self.resumed_at
        if resumed_at is not None and stats_path.exists():
            # the frames after the checkpoint are done again: drop their lines
            with open(stats_path, newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if int(r["frame"]) <= resumed_at]
            with open(stats_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, STATS)
                writer.writeheader()
                writer.writerows(rows)
        new_stats = not stats_path.exists()
        start = time.perf_counter()
        start_time, start_steps = sim.time, sim.step_count
        status = "interrupted"
        writer = _Writer()
        try:
            with open(stats_path, "a", newline="", encoding="utf-8") as f:
                stats = csv.DictWriter(f, STATS)
                if new_stats:
                    stats.writeheader()
                first = True
                for j in sim.frames(interval / self.draws, until=until, callback=self.release):
                    if first and resumed_at is not None and j == resumed_at * self.draws:
                        first = False
                        continue  # written before the checkpoint
                    first = False
                    if self.trails is not None:
                        self.trails.draw(spec["trails"]["strength"], spec["trails"]["speed_power"])
                    if j % self.draws:
                        continue
                    frame = j // self.draws
                    self._write_frame(frame, writer)
                    wall = time.perf_counter() - start
                    stats.writerow(self._stats(frame, wall))
                    f.flush()
                    if frame == last or (every and frame % every == 0 and frame > 0):
                        writer.wait()  # a checkpoint's frames are on disk
                        self._checkpoint(frame)
                    if progress is not None:
                        progress(self._progress(frame, last, wall, start_time, start_steps))
            writer.close()
            status = "finished"
        except SimulationDiverged as e:
            status = "diverged"
            session["error"] = str(e)
            raise
        except Exception as e:
            status = "failed"
            session["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            writer.close(raise_error=False)  # the frames already read reach the disk
            info["status"] = status
            session.update(
                ended=_now(),
                to_time=sim.time,
                to_steps=sim.step_count,
                wall_seconds=round(time.perf_counter() - start, 3),
            )
            self._save_info()
        return status

    def _progress(self, frame, last, wall, start_time, start_steps) -> str:
        sim = self.sim
        done = sim.time - start_time
        left = self.info["until"] - sim.time
        eta = ""
        if done > 0 and left > 0:
            eta = f", {_duration(wall * left / done)} left"
        return (
            f"frame {frame}/{last}  t = {sim.time:.4g}  {sim.step_count - start_steps} steps  "
            f"max|u| {sim.max_speed():.3g}  {_duration(wall)}{eta}"
        )


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def default_directory(scene_file: str | Path, root: str | Path = "runs") -> Path:
    """``runs/<scene name>-<date>-<time>``."""
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(root) / f"{Path(scene_file).stem}-{stamp}"


# --- rendering a run again ----------------------------------------------------


def render_run(
    directory: str | Path,
    images: list[dict] | None = None,
    out: str | Path | None = None,
    progress: Callable[[str], None] | None = print,
) -> int:
    """Draw the images of a run again from its raw fields; returns the number written.

    ``images`` are ``[[images]]`` specs (as in ``scene.json``), by default
    the run's own; ``out`` defaults to ``<run>/renders``. A vorticity or
    speed image without ``vmin`` and ``vmax`` takes the largest magnitude
    over all the frames (the run's own images grew their range as they
    went, see :func:`auto_range`).
    """
    directory = Path(directory)
    read_info(directory)
    scene = Scene.from_file(directory / "scene.json")
    raw = scene.spec.get("raw")
    files = sorted((directory / "raw").glob("frame_*.npz"))
    if raw is None or not files:
        raise SceneError(f"{directory} has no raw fields: add [raw] to the scene to keep them")
    images = scene.spec["images"] if images is None else images
    for image in images:
        if image["field"] not in raw["fields"]:
            raise SceneError(
                f"image {image['name']}: the run kept {raw['fields']}, not {image['field']}"
            )
    out = directory / "renders" if out is None else Path(out)
    # one range for the whole run: the largest over its frames
    ranges: dict = {}
    auto = {i["field"] for i in images if "vmin" not in i and DEFAULT_RANGES[i["field"]] is None}
    for path in files if auto else ():
        with np.load(path) as data:
            for field in auto:
                ranges[field] = auto_range(field, data[field], ranges.get(field))
    written = 0
    for path in files:
        with np.load(path) as data:
            frame = int(data["frame"])
            for image in images:
                if frame % image.get("every", 1):
                    continue
                field = image["field"]
                rgb = render(data[field].astype(np.float64), image, ranges.get(field))
                folder = out / image["name"]
                folder.mkdir(parents=True, exist_ok=True)
                write_image(folder / _frame_name(image["name"], frame), rgb, bits=image["bits"])
                written += 1
        if progress is not None:
            progress(f"frame {frame} ({path.name})")
    return written


__all__ = [
    "Run",
    "auto_range",
    "default_directory",
    "environment",
    "field_array",
    "render",
    "render_run",
]

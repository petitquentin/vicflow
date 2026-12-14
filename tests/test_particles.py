"""Particles carried by the flow, and their trails."""

import math

import numpy as np
import pytest

from vicflow import Grid, Simulation
from vicflow.backends.numpy_backend import NumpyBackend
from vicflow.particles import Particles, Release, Trails, colors_from, inside, uniform


def attached(grid, positions, **kw):
    return Particles(positions, **kw)._copy_to(NumpyBackend(grid, "fd2"), grid)


def rotation(grid, omega, center):
    x, y = grid.coords()
    return -omega * (y - center[1]), omega * (x - center[0])


def test_tracers_in_a_solid_rotation_converge_at_second_order():
    """A linear velocity field is interpolated exactly; Heun's error over a turn
    is then the integrator's alone, O(dt^2)."""
    grid = Grid(64, 64, "wall", "wall")
    c = (0.5, 0.5)
    u, v = rotation(grid, 2 * np.pi, c)
    errors = []
    for steps in (50, 100, 200):
        p = attached(grid, [[0.75, 0.5]])
        dt = 1.0 / steps
        for _ in range(steps):  # one turn
            p._move(u, v, u, v, dt, (0, -1))
        errors.append(np.hypot(*(p.positions[0] - [0.75, 0.5])))
    assert errors[0] < 0.01
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.1)
    assert errors[1] / errors[2] == pytest.approx(4, rel=0.1)


def test_tracers_use_the_velocity_at_both_ends_of_the_step():
    """u(t) = 1 + 3 t: the displacement over a step is exact."""
    grid = Grid(32, 32, "wall", "wall")
    one = np.ones(grid.shape)
    p = attached(grid, [[0.2, 0.5]])
    t, dt = 0.0, 0.1
    for _ in range(3):
        p._move(1 + 3 * t * one, 0 * one, 1 + 3 * (t + dt) * one, 0 * one, dt, (0, -1))
        t += dt
    assert p.positions[0, 0] == pytest.approx(0.2 + 0.3 + 1.5 * 0.09, abs=1e-12)
    assert p.velocity[0, 0] == pytest.approx(1 + 3 * 0.25, abs=1e-12)  # mean of the last step


@pytest.mark.parametrize("dt", [0.01, 0.3])
def test_heavy_particles_catch_up_with_the_flow_exactly(dt):
    """From rest in a uniform stream: v = U (1 - exp(-t / tau)), at any step."""
    grid = Grid(32, 32, "periodic", "periodic")
    one = np.ones(grid.shape)
    tau, speed = 0.2, 0.05
    p = attached(grid, [[0.1, 0.5]], tau=tau)
    steps = round(0.6 / dt)
    for _ in range(steps):
        p._move(speed * one, 0 * one, speed * one, 0 * one, dt, (0, -1))
    t = steps * dt
    e = math.exp(-t / tau)
    assert p.velocity[0, 0] == pytest.approx(speed * (1 - e), rel=1e-12)
    assert p.positions[0, 0] == pytest.approx(0.1 + speed * (t - tau * (1 - e)), rel=1e-12)


def test_settling_falls_along_gravity():
    grid = Grid(32, 32, "periodic", "periodic")
    zero = np.zeros(grid.shape)
    p = attached(grid, [[0.5, 0.8], [0.5, 0.8]], tau=[0.0, 0.05], settling=0.1)
    for _ in range(100):
        p._move(zero, zero, zero, zero, 0.01, (3.0, -4.0))  # normalized: (0.6, -0.8)
    np.testing.assert_allclose(p.velocity[0], [0.06, -0.08], atol=1e-12)
    np.testing.assert_allclose(p.velocity[1], [0.06, -0.08], rtol=1e-8)  # terminal speed
    np.testing.assert_allclose(p.positions[0], [0.5 + 0.06, 0.8 - 0.08], atol=1e-12)


def test_boundaries_wrap_bounce_and_let_out():
    grid = Grid(32, 16, "periodic", "wall")  # 1 x 0.5
    one = np.ones(grid.shape)
    p = attached(grid, [[0.95, 0.45], [0.5, 0.25]], tau=[0.0, 0.0])
    u, v = 0.1 * one, 0.1 * one  # up and right
    p._move(u, v, u, v, 1.0, (0, -1))
    # wrapped in x, the trail's start moved along; bounced off the top wall
    np.testing.assert_allclose(p.positions[0], [0.05, 0.5 - 0.05], atol=1e-12)
    np.testing.assert_allclose(p.marked[0], [0.95 - 1.0, 0.45], atol=1e-12)
    np.testing.assert_allclose(p.velocity[0], [0.1, -0.1], atol=1e-12)
    np.testing.assert_allclose(p.positions[1], [0.6, 0.35], atol=1e-12)

    grid = Grid(32, 32, "open", "periodic")
    p = attached(grid, [[0.95, 0.5], [0.5, 0.5]])
    one = np.ones(grid.shape)
    p._move(0.1 * one, 0 * one, 0.1 * one, 0 * one, 1.0, (0, -1))
    assert len(p) == 1
    np.testing.assert_allclose(p.positions[0], [0.6, 0.5], atol=1e-12)


def flow(grid):
    x, y = grid.coords()
    return np.sin(2 * np.pi * x) * np.sin(4 * np.pi * y) + 0.5 * np.cos(2 * np.pi * (x + y))


def particle_run(grid, backend="numpy", steps=20, **kw):
    rng = np.random.default_rng(1)
    pos = uniform(grid, 300, seed=2)
    parts = Particles(pos, tau=rng.random(300) * 0.05, settling=0.02, color=rng.random((300, 3)))
    sim = Simulation(
        grid, flow(grid), viscosity=1e-3, dt=0.01, particles=parts, backend=backend, **kw
    )
    sim.run(steps)
    return sim


GRIDS = [Grid(48, 32), Grid(48, 32, "wall", "periodic"), Grid(40, 32, "open", "wall")]


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_torch_cpu_float64_moves_particles_like_numpy(grid):
    pytest.importorskip("torch")
    kw = {"freestream": (0.3, 0.0)} if grid.open[0] else {}
    ref = particle_run(grid, **kw)
    sim = particle_run(grid, "torch", device="cpu", dtype=np.float64, **kw)
    a, b = sim.particles, ref.particles
    assert len(a) == len(b) and (not grid.open[0] or len(b) < 300)
    for name in ("positions", "velocity", "marked", "color", "tau"):
        np.testing.assert_allclose(sim.to_numpy(getattr(a, name)), getattr(b, name), atol=1e-10)


def test_gpu_float32_moves_particles_like_numpy():
    pytest.importorskip("torch")
    from vicflow.backends.torch_backend import default_device

    if default_device().type == "cpu":
        pytest.skip("no GPU")
    grid = Grid(48, 32, "wall", "periodic")
    ref, sim = particle_run(grid), particle_run(grid, "torch")
    np.testing.assert_allclose(
        sim.to_numpy(sim.particles.positions), ref.particles.positions, atol=1e-5
    )


def test_particles_follow_the_flow_through_a_simulation():
    """Tracers released along a closed streamline of a steady flow stay on it."""
    grid = Grid.square(128)
    x, y = grid.coords()
    w = 2 * (2 * np.pi) ** 2 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)  # Taylor-Green
    start = np.array([[0.25, 0.1], [0.25, 0.2], [0.1, 0.25]])
    sim = Simulation(grid, w, viscosity=0.0, dt=0.002, particles=Particles(start))
    sim.run(200)
    p = sim.particles.positions
    level = np.sin(2 * np.pi * p[:, 0]) * np.sin(2 * np.pi * p[:, 1])
    level0 = np.sin(2 * np.pi * start[:, 0]) * np.sin(2 * np.pi * start[:, 1])
    assert np.abs(p - start).max() > 0.05  # they moved
    np.testing.assert_allclose(level, level0, atol=2e-3)


def test_add_and_remove():
    grid = Grid.square(16)
    sim = Simulation(
        grid, np.zeros(grid.shape), viscosity=0, dt=0.1, particles=Particles(np.zeros((0, 2)))
    )
    assert len(sim.particles) == 0
    sim.particles.add([[0.1, 0.2], [0.3, 0.4]], color=[[1, 0, 0], [0, 1, 0]], tau=0.5)
    sim.particles.add([[0.5, 0.5]], color=[[0, 0, 1]])
    assert len(sim.particles) == 3
    np.testing.assert_allclose(sim.particles.tau, [0.5, 0.5, 0])
    with pytest.raises(ValueError, match="channels"):
        sim.particles.add([[0.5, 0.5]])
    sim.particles.remove(np.array([False, True, False]))
    np.testing.assert_allclose(sim.particles.positions, [[0.1, 0.2], [0.5, 0.5]])
    np.testing.assert_allclose(sim.particles.marked, sim.particles.positions)
    sim.run(2)  # still moves


def test_particles_are_checked():
    with pytest.raises(ValueError, match="shape"):
        Particles(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="tau"):
        Particles(np.zeros((2, 2)), tau=-1)
    with pytest.raises(ValueError, match="NaN"):
        Particles([[np.nan, 0.0]])
    with pytest.raises(TypeError, match="Particles"):
        Simulation(Grid.square(16), np.zeros((16, 16)), viscosity=0, dt=0.1, particles=[[0, 0]])


def test_the_simulation_moves_a_copy():
    grid = Grid.square(16)
    x, y = grid.coords()
    p = Particles([[0.5, 0.5]])
    a = Simulation(grid, np.sin(2 * np.pi * x), viscosity=0, dt=0.1, particles=p)
    b = Simulation(grid, np.sin(2 * np.pi * x), viscosity=0, dt=0.1, particles=p)
    a.run(3)
    np.testing.assert_array_equal(p.positions, [[0.5, 0.5]])
    assert a.particles is not p and a.particles.positions[0, 1] != 0.5
    np.testing.assert_array_equal(b.particles.positions, [[0.5, 0.5]])


def test_uniform_and_inside():
    grid = Grid(64, 32, "wall", "wall")
    pos = uniform(grid, 1000, seed=0)
    assert pos.shape == (1000, 2) and pos.min() >= 0
    assert pos[:, 0].max() <= 1 and pos[:, 1].max() <= 0.5
    np.testing.assert_array_equal(uniform(grid, 10, seed=3), uniform(grid, 10, seed=3))
    x, _ = grid.coords()
    left = inside(grid, x < 0.25, 1000, seed=1)
    assert left[:, 0].max() < 0.25 + grid.h


def lone_particle(grid, position, velocity=(0.0, 0.0), **kw):
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=0,
        dt=0.1,
        particles=Particles([position], [velocity], **kw),
    )
    return sim


def test_a_still_particle_blends_its_color_into_the_trails():
    grid = Grid.square(16)
    sim = lone_particle(grid, (5 / 16, 7 / 16), color=[[1.0, 0.5, 0.0]])
    trails = Trails(sim, fade=1e9, background=0.2)
    trails.draw(strength=3.0, speed_power=0.0)
    img = trails.image
    # on a node: one segment, all its weight on that pixel
    np.testing.assert_allclose(img[:, 5, 7], (0.2 + 3 * np.array([1.0, 0.5, 0.0])) / 4)
    rest = np.ones(grid.shape, bool)
    rest[5, 7] = False
    np.testing.assert_allclose(img[:, rest], 0.2)


def test_trails_fade_towards_the_background():
    grid = Grid.square(16)
    sim = lone_particle(grid, (0.5, 0.5))
    trails = Trails(sim, fade=2.0, background=[0.0, 0.5, 1.0])
    trails.image = trails.image * 0 + 1.0
    sim.particles.remove(np.array([True]))
    trails.draw()
    e = math.exp(-0.5)
    np.testing.assert_allclose(trails.image[:, 0, 0], [e, 0.5 + 0.5 * e, 1.0])


def test_a_moving_particle_draws_its_segment_and_wraps_without_a_streak():
    grid = Grid(32, 16)  # periodic, 1 x 0.5
    sim = lone_particle(grid, (0.9, 0.25), velocity=(1.0, 0.0))
    trails = Trails(sim, fade=1e9)
    one = np.ones(grid.shape)
    sim.particles._move(0.5 * one, 0 * one, 0.5 * one, 0 * one, 0.4, (0, -1))  # to x = 1.1 -> 0.1
    trails.draw(speed_power=0.0)
    img = trails.image[0]
    drawn = img[:, 8] > 0
    # from pixel 28.8 to 35.2, wrapped: 28..31 and 0..3, nothing in between
    assert drawn[29:].all() and drawn[:3].all() and not drawn[5:27].any()
    np.testing.assert_allclose(sim.particles.marked, sim.particles.positions)


def test_trails_on_torch_match_numpy():
    pytest.importorskip("torch")
    grid = Grid(40, 32, "wall", "periodic")
    images = []
    for backend in ("numpy", "torch"):
        sim = particle_run(
            grid,
            backend,
            steps=5,
            **({"device": "cpu", "dtype": np.float64} if backend == "torch" else {}),
        )
        trails = Trails(sim, shape=(60, 50), fade=10)
        trails.draw(strength=50.0)
        sim.run(3)
        trails.draw(strength=50.0)
        images.append(sim.to_numpy(trails.image))
    assert images[0].max() > 0.05
    np.testing.assert_allclose(images[1], images[0], atol=1e-10)


def test_trails_start_where_the_particles_are_when_created():
    """After a warm-up without trails, the first draw must not draw the whole
    unwrapped journey since the release (once ~1500 pixels for one particle)."""
    grid = Grid.square(64)
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=0,
        dt=0.01,
        freestream=(1.0, 0.3),
        particles=Particles([[0.5, 0.5]]),
    )
    sim.run(1000)
    trails = Trails(sim, fade=1e9)
    sim.run(1)
    trails.draw(speed_power=0.0)
    drawn = int((trails.image[0] > 0).sum())
    assert 1 <= drawn <= 6  # the last step's 1.2-cell segment: a few pixels


def test_a_path_longer_than_half_the_image_is_not_drawn():
    grid = Grid.square(32)
    sim = lone_particle(grid, (0.1, 0.5))
    trails = Trails(sim, fade=1e9)
    sim.particles.marked = sim.particles.marked - [3.0, 0.0]  # three laps since
    trails.draw(speed_power=0.0)
    assert trails.image.max() == 0


@pytest.mark.parametrize("what", ["settling", "tau"])
def test_settling_and_heavy_particles_converge_at_second_order(what):
    """The predictor must move like the corrector (settling, drag), or Heun
    falls back to first order."""
    grid = Grid(64, 64, "wall", "wall")
    u, v = rotation(grid, 2 * np.pi, (0.5, 0.5))
    kw = {"settling": 0.2} if what == "settling" else {"tau": 0.05}
    finals = []
    for steps in (40, 80, 160, 320):
        p = attached(grid, [[0.7, 0.5]], **kw)
        for _ in range(steps):
            p._move(u, v, u, v, 0.5 / steps, (0, -1))
        finals.append(p.positions[0].copy())
    d = [np.hypot(*(finals[i] - finals[i + 1])) for i in range(3)]
    assert d[0] / d[1] == pytest.approx(4, rel=0.15)
    assert d[1] / d[2] == pytest.approx(4, rel=0.15)


def test_particles_settle_on_obstacles():
    grid = Grid(32, 32, "wall", "wall")
    x, y = grid.coords()
    block = ((np.abs(x - 0.5) < 0.2) & (np.abs(y - 0.3) < 0.1)).astype(float)
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=1e-3,
        dt=0.01,
        obstacle=block,
        particles=Particles([[0.5, 0.8], [0.9, 0.8]], settling=0.2),
    )
    sim.run(450)
    p = sim.particles.positions
    # resting on top of the block (its top at y = 0.4, to within a cell: the
    # solid fraction is interpolated, and a particle stops where it exceeds 1/2)
    assert 0.4 - grid.h <= p[0, 1] <= 0.42
    assert p[1, 1] < 0.05  # beside it: down to the floor
    np.testing.assert_allclose(sim.particles.velocity[0], 0, atol=1e-12)


def test_settling_without_density_keeps_its_direction_through_save(tmp_path):
    grid = Grid.square(32)
    kw = {"viscosity": 1e-3, "dt": 0.01, "gravity": (1.0, 0.0)}
    sim = Simulation(
        grid, np.zeros(grid.shape), particles=Particles([[0.5, 0.5]], settling=0.2), **kw
    )
    with pytest.raises(ValueError, match="gravity"):
        Simulation(grid, np.zeros(grid.shape), **kw)
    sim.run(2)
    sim.save(tmp_path / "s.npz")
    resumed = Simulation.load(tmp_path / "s.npz")
    assert resumed.gravity == (1.0, 0.0)
    sim.run(2)
    resumed.run(2)
    np.testing.assert_array_equal(resumed.particles.positions, sim.particles.positions)
    np.testing.assert_allclose(sim.particles.positions[0], [0.5 + 4 * 0.002, 0.5])


def test_inside_fills_the_domain_evenly_up_to_its_ends():
    for grid in (Grid.square(32), Grid(32, 32, "wall", "wall")):
        pos = inside(grid, np.ones(grid.shape), 200_000, seed=0)
        size = grid.nx * grid.h
        assert pos.min() >= 0 and pos.max() <= size
        assert (pos == 0).sum() == 0 and (pos == size).sum() == 0
        counts, _ = np.histogram(pos[:, 0], bins=16, range=(0, size))
        np.testing.assert_allclose(counts / counts.mean(), 1, atol=0.05)


def test_particles_outside_the_domain():
    grid = Grid(32, 32, "periodic", "wall")
    sim = Simulation(
        grid, np.zeros(grid.shape), viscosity=0, dt=0.1, particles=Particles([[1.25, 0.5]])
    )
    np.testing.assert_allclose(sim.particles.positions, [[0.25, 0.5]])  # wrapped
    with pytest.raises(ValueError, match="outside the domain"):
        Simulation(
            grid, np.zeros(grid.shape), viscosity=0, dt=0.1, particles=Particles([[0.5, 1.5]])
        )


def test_speed_runs_a_particles_time_faster():
    grid = Grid(32, 32, "periodic", "periodic")
    one = np.ones(grid.shape)
    tau, speed, dt = 0.2, 0.05, 0.1
    p = attached(grid, [[0.1, 0.5], [0.1, 0.5]], speed=[2.0, 0.5], tau=[0.0, tau])
    for _ in range(3):
        p._move(speed * one, 0 * one, speed * one, 0 * one, dt, (0, -1))
    assert p.positions[0, 0] == pytest.approx(0.1 + 2 * speed * 0.3, rel=1e-12)
    t = 0.5 * 0.3  # the heavy one lives at half speed
    e = math.exp(-t / tau)
    assert p.positions[1, 0] == pytest.approx(0.1 + speed * (t - tau * (1 - e)), rel=1e-12)
    with pytest.raises(ValueError, match="speed"):
        Particles([[0, 0]], speed=-1)


@pytest.mark.parametrize("bounds", [("periodic", "periodic"), ("wall", "open")])
def test_blur_diffuses_the_trails_without_losing_ink(bounds):
    grid = Grid(16, 16, *bounds)
    sim = lone_particle(grid, (0.5, 0.5))
    trails = Trails(sim, fade=1e12, blur=1.0)
    sim.particles.remove(np.array([True]))
    img = np.zeros(trails.image.shape)
    img[:, 8, 8] = 1.0
    img[:, 0, 5] = 1.0  # on an edge
    trails.image = img
    trails.draw()
    np.testing.assert_allclose(trails.image.sum(), 6.0, rtol=1e-9)  # no flux out
    np.testing.assert_allclose(trails.image[0, 8, 8], 1 - 4 * 0.124)
    np.testing.assert_allclose(trails.image[0, 9, 8], 0.124)
    trails.blur = 3.0  # sub-stepped
    trails.draw()
    assert trails.image.min() >= 0


def test_blur_on_torch_matches_numpy():
    pytest.importorskip("torch")
    images = []
    for backend in ("numpy", "torch"):
        grid = Grid(20, 12, "periodic", "wall")
        kw = {"device": "cpu", "dtype": np.float64} if backend == "torch" else {}
        sim = Simulation(
            grid,
            np.zeros(grid.shape),
            viscosity=0,
            dt=0.1,
            backend=backend,
            particles=Particles(np.zeros((0, 2))),
            **kw,
        )
        trails = Trails(sim, shape=(30, 17), fade=5, blur=2.5)
        trails.image = sim._backend.asarray(np.random.default_rng(1).random((3, 30, 17)))
        trails.draw()
        images.append(sim.to_numpy(trails.image))
    np.testing.assert_allclose(images[1], images[0], atol=1e-12)


@pytest.mark.parametrize("shape", [None, (66, 50)])
def test_obstacles_darken_the_trails(shape):
    grid = Grid(32, 32, "wall", "wall")
    x, y = grid.coords()
    chi = ((np.abs(x - 0.5) < 0.2) & (np.abs(y - 0.5) < 0.2)).astype(float)
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=0,
        dt=0.1,
        obstacle=chi,
        particles=Particles(np.zeros((0, 2))),
    )
    trails = Trails(sim, shape=shape, fade=1e12, obstacle_shade=3.0)
    trails.image = trails.image * 0 + 1.0
    trails.draw()
    trails.draw()
    px, py = trails.shape
    assert trails.image[0, px // 2, py // 2] == pytest.approx(1 / 16)  # (1 / (1 + 3))^2
    assert trails.image[0, 1, 1] == pytest.approx(1.0)
    trails.obstacle_shade = 1.0  # changed between draws: taken into account
    trails.draw()
    assert trails.image[0, px // 2, py // 2] == pytest.approx(1 / 32)
    no_shade = Trails(sim, fade=1e12, obstacle_shade=0.0)
    no_shade.image = no_shade.image * 0 + 1.0
    no_shade.draw()
    assert no_shade.image.min() == pytest.approx(1.0)


def test_colors_from_an_image():
    img = np.zeros((3, 40, 10))
    img[0, :10] = 1.0  # a quarter red
    img[2, 10:] = 1.0  # the rest blue
    colors = colors_from(img, 20_000, seed=1)
    assert colors.shape == (20_000, 3)
    assert set(map(tuple, colors)) == {(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)}
    assert (colors[:, 0] == 1).mean() == pytest.approx(0.25, abs=0.01)
    np.testing.assert_array_equal(colors_from(img, 5, seed=2), colors_from(img, 5, seed=2))


def test_release_follows_its_schedule(tmp_path):
    grid = Grid.square(32)
    x, y = grid.coords()
    w = np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)

    def make(sim, count, rng):
        return {"positions": uniform(sim.grid, count, rng), "color": rng.random((count, 3))}

    release = Release([0.1, 0.3, 0.5, 0.6], [0, 300, 300, 100], make, seed=4)
    assert release.count(0.0) == 0 and release.count(0.2) == 150 and release.count(1.0) == 100
    sim = Simulation(grid, w, viscosity=1e-3, dt=0.01)
    seen = {}

    def watch(s):
        release(s)
        seen[round(s.time, 6)] = len(s.particles)

    sim.run_until(0.4, callback=watch)
    assert seen[0.2] == 150 and seen[0.4] == 300
    oldest = sim.to_numpy(sim.particles.positions[:100]).copy()
    sim.save(tmp_path / "r.npz")
    resumed = Simulation.load(tmp_path / "r.npz")
    for s in (sim, resumed):
        s.run_until(0.7, callback=release)
    assert len(sim.particles) == 100
    np.testing.assert_array_equal(resumed.particles.positions, sim.particles.positions)
    # the newest left first: the oldest hundred are still there (moved on)
    assert np.abs(sim.particles.positions - oldest).max() < 0.2

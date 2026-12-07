"""Obstacles by Brinkman penalization."""

import math

import numpy as np
import pytest

from vicflow import Grid, Simulation
from vicflow.obstacles import curl


def slab(grid: Grid, y0: float, y1: float) -> np.ndarray:
    """Solid between y0 and y1, with a one-cell linear edge (0.5 at y0 and y1)."""
    _, y = grid.coords()
    return np.clip(0.5 + np.minimum(y - y0, y1 - y) / grid.h, 0, 1)


def disk(grid: Grid, center, radius) -> np.ndarray:
    x, y = grid.coords()
    r = np.hypot(x - center[0], y - center[1])
    return np.clip(0.5 - (r - radius) / (2 * grid.h), 0, 1)


def test_stokes_first_problem():
    """A slab put into a uniform stream: the boundary layer on each face grows as
    u = U erf(d / (2 sqrt(nu t))), d the distance from the face. The penalized
    face sits a little inside the solid, by up to about sqrt(nu dt): the velocity
    diffuses into the solid during a step, before it is removed (a small slip)."""
    grid = Grid(8, 512, "periodic", "open")
    nu, t, dt, speed = 1e-3, 0.2, 0.002, 1.0
    chi = slab(grid, 0.4, 0.6)
    sim = Simulation(
        grid, np.zeros(grid.shape), viscosity=nu, dt=dt, freestream=(speed, 0), obstacle=chi
    )
    sim.run_until(t)
    _, y = grid.coords()
    u = sim.u[0]
    d = np.maximum(0.4 - y[0], y[0] - 0.6)
    fluid = d > 0

    def error(offset):  # the face moved by offset into the solid
        s = np.maximum(d[fluid] + offset, 0) / (2 * math.sqrt(nu * t))
        return np.abs(u[fluid] - speed * np.array([math.erf(x) for x in s])).max()

    offsets = np.linspace(-grid.h, 3 * grid.h, 81)
    errors = [error(o) for o in offsets]
    best = offsets[int(np.argmin(errors))]
    assert min(errors) < 0.005 * speed  # the erf profile
    assert 0 < best < math.sqrt(nu * dt) + grid.h / 2
    assert error(0) < 0.05 * speed
    assert np.abs(sim.u[chi == 1]).max() == 0  # no velocity in the solid
    # both faces alike
    np.testing.assert_allclose(u, u[::-1], atol=1e-12)


def test_velocity_vanishes_in_the_solid_and_the_flow_goes_around():
    grid = Grid(96, 64, "open", "open")
    chi = disk(grid, (0.4, 1 / 3), 0.08)
    sim = Simulation(
        grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.004, freestream=(1, 0), obstacle=chi
    )
    sim.run(50)
    solid = chi == 1
    assert sim.u[solid].max() == 0 and sim.v[solid].max() == 0
    assert np.abs(sim.u[(1 - chi) < 0.5]).max() < 0.2  # slow across the edge
    # symmetric about the cylinder's axis: no lift, drag downstream
    np.testing.assert_allclose(sim.vorticity[:, ::-1], -sim.vorticity, atol=1e-9)
    fx, fy = sim.obstacle_force()
    assert fx > 0 and abs(fy) < 1e-9 * fx


def test_obstacle_force_is_the_momentum_removed():
    grid = Grid(32, 32, "open", "open")
    chi = disk(grid, (0.5, 0.5), 0.15)
    sim = Simulation(
        grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.01, freestream=(1, 0), obstacle=chi
    )
    with pytest.raises(ValueError, match="no step"):
        sim.obstacle_force()
    sim.step()
    fx, _ = sim.obstacle_force()
    assert fx == pytest.approx(sim._u_solid.sum() * grid.h**2 / 0.01)


def test_curl_of_a_linear_shear():
    grid = Grid(16, 16, "open", "wall")
    x, y = grid.coords()
    # u = 3y, v = 2x: curl = 2 - 3 everywhere, one-sided differences included
    np.testing.assert_allclose(curl(3 * y, 2 * x, grid.h, grid.boundaries), -1.0, atol=1e-12)


def test_obstacle_is_checked():
    grid = Grid(16, 16)
    w = np.zeros(grid.shape)
    with pytest.raises(ValueError, match="shape"):
        Simulation(grid, w, viscosity=0, dt=0.1, obstacle=np.zeros((4, 4)))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Simulation(grid, w, viscosity=0, dt=0.1, obstacle=np.full(grid.shape, 1.5))
    with pytest.raises(ValueError, match="NaN"):
        Simulation(grid, w, viscosity=0, dt=0.1, obstacle=np.full(grid.shape, np.nan))
    sim = Simulation(grid, w, viscosity=0, dt=0.1)
    assert sim.obstacle is None
    with pytest.raises(ValueError, match="no obstacle"):
        sim.obstacle = np.zeros(grid.shape)
    with pytest.raises(ValueError, match="no obstacle"):
        sim.obstacle_force()


def test_assigning_the_obstacle_updates_the_velocity():
    grid = Grid(32, 32)
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=0,
        dt=0.1,
        freestream=(1, 0),
        obstacle=np.zeros(grid.shape),
    )
    np.testing.assert_allclose(sim.u, 1.0)
    chi = disk(grid, (0.5, 0.5), 0.2)
    sim.obstacle = chi
    assert sim.u[chi == 1].max() == 0
    np.testing.assert_allclose(sim.obstacle, chi)

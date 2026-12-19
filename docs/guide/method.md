# The method

Vicflow solves the two-dimensional incompressible Navier-Stokes equations in
vorticity form. The state of the flow is its vorticity $\omega$ on a uniform
grid. The velocity $\mathbf{u} = (u, v)$ follows from it:

$$
\frac{\partial \omega}{\partial t} + \mathbf{u} \cdot \nabla \omega = \nu \nabla^2 \omega,
\qquad
\nabla^2 \psi = -\omega,
\qquad
u = \frac{\partial \psi}{\partial y},\quad v = -\frac{\partial \psi}{\partial x}.
$$

## One time step

Each step follows vic2d's order of operations:

1. **Forcing.** With a density field, add the vorticity buoyancy creates
   over the step. With an obstacle, add the vorticity of the velocity it
   removed. Add what the [sources](sources.md) give.
2. **Walls.** Set the vorticity on the walls from the slip velocity next to
   them (no-slip).
3. **Diffusion.** Diffuse the vorticity with an explicit 5-point scheme,
   sub-stepped when the step is too long for it. This is how the walls feed
   vorticity into the fluid. The density and the color diffuse too.
4. **Advection.** Every grid node traces its fluid back along the velocity
   with RK4, and interpolates the vorticity, density and color there with the
   fourth-order M4′ kernel (semi-Lagrangian advection).
5. **Velocity.** Solve $\nabla^2 \psi = -\omega$ with FFTs and differentiate
   $\psi$. On walls $\psi = 0$ (a sine transform, done as an FFT of the odd
   extension).

This is vic2d's scheme. Semi-Lagrangian advection has no time-step limit
from the flow speed, and M4′ adds very little numerical diffusion, which is
what makes Reynolds numbers in the millions possible.

## Boundaries

Each axis is periodic, bounded by no-slip walls or open
(see [Domains](domains.md)):

- **Walls** carry $\psi = 0$ and create vorticity: at every step the wall
  vorticity is set from the slip velocity next to it, then diffuses into the
  fluid.
- **Open axes** are a window on an unbounded plane: $\psi$ is the
  convolution of $\omega$ with the Green's function of the discrete
  Laplacian on an infinite lattice, done as an FFT of twice the size
  (Hockney and Eastwood's method), so nothing is imposed on the edges.
- **Obstacles** anywhere in the flow are penalized (Brinkman): the velocity
  is multiplied by $1 - \chi$ after each solve, $\chi$ the solid fraction,
  and the vorticity this removes enters the next step, with no extra solve.

## Differences from vic2d

A few defaults differ from vic2d's, chosen for long runs at large time
steps. The choices of vic2d remain available as options (see
[Vicflow and vic2d](vic2d.md)).

- **Second order in time** (`time_order=2`). The velocity is extrapolated
  in time from the last two steps during the backtrace, instead of frozen
  over the step (`time_order=1`, vic2d's choice). The kinetic energy then
  follows the physical viscous decay even at large time steps, where the
  frozen velocity lets it drift upwards. It costs about 25 % more per step.
- **A limiter on the scalars** (`limiter="scalars"`). At a sharp interface,
  M4′ overshoots and leaves grid-scale ripples. Each interpolated value of
  the density and the color is clipped to the range of the four nodes of
  its cell (Bermejo and Staniforth, 1992). The vorticity is left alone.
- **Gravity points down** (`gravity=(0, -1)`): positive density is heavy.
- **Mean flow.** The freestream is added to the velocity the vorticity
  induces. In vic2d the mean velocity is set over its own nodes, which ties
  it to where the grid's origin is (`vic2d_mean_flow=True`).

## Units

The domain's longer side has length 1: node $(i, j)$ sits at $(i h, j h)$
with $h = 1 / \max(n_x, n_y)$. Lengths, times and viscosities are in these
units, so a scene keeps its look when its resolution changes. With a flow
of unit speed, `viscosity` is the inverse of the Reynolds number based on the
domain size.

## Validation

`tests/reference/` holds vic2d runs (a shear layer, an elliptical vortex,
Rayleigh-Taylor) that the test suite compares against, and the NumPy
backend is checked against analytic solutions (Taylor-Green decay,
Lamb-Oseen vortices, convergence orders). A 1024² decaying turbulence
stays 0.999 correlated with vic2d at t = 2. The cylinder wake at Re = 140
gives a Strouhal number of 0.179-0.182 and a drag coefficient of 1.33-1.35,
against 0.181 and 1.33-1.35 in the literature (see
[Domains](domains.md#a-cylinder-wake)).

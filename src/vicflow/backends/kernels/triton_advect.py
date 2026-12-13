"""Fused semi-Lagrangian advection kernel in Triton (CUDA and ROCm GPUs).

One program instance handles a block of nodes. For each node it runs the
whole RK4 backtrace and the final M4' interpolations in registers, so the
only memory traffic is the gathered velocity and field values (mostly cache
hits) and one store per field. This replaces the ~400 elementwise kernels
and their temporaries of the pure-PyTorch path. The maths is the same as
``vicflow.advect``; see there for details.

Node indices are 32-bit, so grids are limited to 46340^2 nodes; offsets
between fields are 64-bit, so any number of fields fits.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...grid import boundary_kind

BLOCK = 256


# boundary modes of an axis, a constexpr of the kernel
MODES = {"periodic": 0, "wall": 1, "open": 2}

# Compile options of every launch. Fusing a * b + c into one FMA instruction is Triton's
# default up to 3.9, but 3.10 turns it off: pin it so that results and speed do not
# depend on the Triton version (and Triton 3.9 does not warn about the coming change).
# TRITON_FORCE_DISABLE_FP_FUSION=1 still overrides it.
LAUNCH_OPTIONS = {"enable_fp_fusion": True}


@triton.jit
def _index(i, n, MODE: tl.constexpr):
    """Wrap (periodic, 0), reflect about both walls (1) or clamp (open, 2) a node index."""
    if MODE == 1:
        period = 2 * (n - 1)
        r = i % period
        r = tl.where(r < 0, r + period, r)
        r = tl.where(r >= n, period - r, r)
    elif MODE == 2:
        r = tl.minimum(tl.maximum(i, 0), n - 1)
    else:
        r = i % n
        r = tl.where(r < 0, r + n, r)
    return r


@triton.jit
def _inside(i, n, MODE: tl.constexpr):
    """1 for a node index in the domain, 0 beyond an open end (always 1 otherwise)."""
    if MODE == 2:
        return tl.where((i >= 0) & (i < n), 1.0, 0.0)
    else:
        return 1.0


@triton.jit
def _m4p(t):
    """M4' weights of the nodes at offsets -1, 0, 1, 2 from floor(x)."""
    t2 = t * t
    t3 = t2 * t
    w0 = 0.5 * (-t3 + 2.0 * t2 - t)
    w1 = 1.5 * t3 - 2.5 * t2 + 1.0
    w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w3 = 0.5 * (t3 - t2)
    return w0, w1, w2, w3


@triton.jit
def _row(ptr, row, y0, y1, y2, y3, wy0, wy1, wy2, wy3):
    return (
        wy0 * tl.load(ptr + row + y0)
        + wy1 * tl.load(ptr + row + y1)
        + wy2 * tl.load(ptr + row + y2)
        + wy3 * tl.load(ptr + row + y3)
    )


@triton.jit
def _interp(
    ptr, ix, iy, dx, dy, nx, ny, WX: tl.constexpr, WY: tl.constexpr, ZERO: tl.constexpr = False
):
    """M4' interpolation of one (nx, ny) field at (ix + dx, iy + dy).

    ix, iy are integer node indices and dx, dy float offsets in cells: a small
    offset keeps its float32 precision whatever the grid size. With ZERO, the
    field reads 0 beyond open ends (the vorticity) instead of its edge values.
    """
    fx = tl.floor(dx)
    fy = tl.floor(dy)
    wx0, wx1, wx2, wx3 = _m4p(dx - fx)
    wy0, wy1, wy2, wy3 = _m4p(dy - fy)
    x0 = ix + fx.to(tl.int32) - 1
    y0 = iy + fy.to(tl.int32) - 1
    if ZERO:
        wx0 = wx0 * _inside(x0, nx, WX)
        wx1 = wx1 * _inside(x0 + 1, nx, WX)
        wx2 = wx2 * _inside(x0 + 2, nx, WX)
        wx3 = wx3 * _inside(x0 + 3, nx, WX)
        wy0 = wy0 * _inside(y0, ny, WY)
        wy1 = wy1 * _inside(y0 + 1, ny, WY)
        wy2 = wy2 * _inside(y0 + 2, ny, WY)
        wy3 = wy3 * _inside(y0 + 3, ny, WY)
    y1 = _index(y0 + 1, ny, WY)
    y2 = _index(y0 + 2, ny, WY)
    y3 = _index(y0 + 3, ny, WY)
    y0 = _index(y0, ny, WY)
    r0 = _row(ptr, _index(x0, nx, WX) * ny, y0, y1, y2, y3, wy0, wy1, wy2, wy3)
    r1 = _row(ptr, _index(x0 + 1, nx, WX) * ny, y0, y1, y2, y3, wy0, wy1, wy2, wy3)
    r2 = _row(ptr, _index(x0 + 2, nx, WX) * ny, y0, y1, y2, y3, wy0, wy1, wy2, wy3)
    r3 = _row(ptr, _index(x0 + 3, nx, WX) * ny, y0, y1, y2, y3, wy0, wy1, wy2, wy3)
    return wx0 * r0 + wx1 * r1 + wx2 * r2 + wx3 * r3


@triton.jit
def _advect_kernel(
    fields,  # (n_fields, nx, ny) input
    out,  # (n_fields, nx, ny) output
    u_now,  # velocity at t, interpolated at the last RK4 stage
    v_now,
    u_mid,  # velocity at t + dt/2, interpolated at stages 2 and 3
    v_mid,
    u_end,  # velocity at t + dt, read at the nodes (stage 1)
    v_end,
    s,  # dt / h: displacement in cells per unit velocity
    nx,
    ny,
    N_FIELDS: tl.constexpr,
    LIMIT_FROM: tl.constexpr,  # fields from this one on are limited (N_FIELDS: none)
    ZERO_UNTIL: tl.constexpr,  # fields before this one read 0 beyond open ends
    WX: tl.constexpr,  # boundary mode of the x axis (MODES)
    WY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = nx * ny
    mask = offs < n
    offs = tl.where(mask, offs, 0)  # keep inactive lanes on a valid node
    ix = offs // ny
    iy = offs % ny

    # displacements from the node, not absolute positions (see torch_backend)
    k1u = tl.load(u_end + offs)
    k1v = tl.load(v_end + offs)
    k2u = _interp(u_mid, ix, iy, -0.5 * s * k1u, -0.5 * s * k1v, nx, ny, WX, WY)
    k2v = _interp(v_mid, ix, iy, -0.5 * s * k1u, -0.5 * s * k1v, nx, ny, WX, WY)
    k3u = _interp(u_mid, ix, iy, -0.5 * s * k2u, -0.5 * s * k2v, nx, ny, WX, WY)
    k3v = _interp(v_mid, ix, iy, -0.5 * s * k2u, -0.5 * s * k2v, nx, ny, WX, WY)
    k4u = _interp(u_now, ix, iy, -s * k3u, -s * k3v, nx, ny, WX, WY)
    k4v = _interp(v_now, ix, iy, -s * k3u, -s * k3v, nx, ny, WX, WY)
    dx = -s * (k1u + 2.0 * k2u + 2.0 * k3u + k4u) / 6.0
    dy = -s * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0

    if LIMIT_FROM < N_FIELDS:
        # the 4 nodes of the cell the departure point falls in
        cx = ix + tl.floor(dx).to(tl.int32)
        cy = iy + tl.floor(dy).to(tl.int32)
        c00 = _index(cx, nx, WX) * ny + _index(cy, ny, WY)
        c01 = _index(cx, nx, WX) * ny + _index(cy + 1, ny, WY)
        c10 = _index(cx + 1, nx, WX) * ny + _index(cy, ny, WY)
        c11 = _index(cx + 1, nx, WX) * ny + _index(cy + 1, ny, WY)

    n64 = n.to(tl.int64)  # k * n can exceed 2^31 with several fields
    for f in tl.static_range(N_FIELDS):
        ptr = fields + f * n64
        if f < ZERO_UNTIL:
            val = _interp(ptr, ix, iy, dx, dy, nx, ny, WX, WY, True)
        else:
            val = _interp(ptr, ix, iy, dx, dy, nx, ny, WX, WY, False)
        if f >= LIMIT_FROM:
            a = tl.load(ptr + c00)
            b = tl.load(ptr + c01)
            c = tl.load(ptr + c10)
            d = tl.load(ptr + c11)
            if f < ZERO_UNTIL:
                ix0 = _inside(cx, nx, WX)
                ix1 = _inside(cx + 1, nx, WX)
                iy0 = _inside(cy, ny, WY)
                iy1 = _inside(cy + 1, ny, WY)
                a = a * (ix0 * iy0)
                b = b * (ix0 * iy1)
                c = c * (ix1 * iy0)
                d = d * (ix1 * iy1)
            lo = tl.minimum(tl.minimum(a, b), tl.minimum(c, d))
            hi = tl.maximum(tl.maximum(a, b), tl.maximum(c, d))
            # a NaN anywhere in the stencil makes val NaN: keep it, as np.clip would
            val = tl.where(val != val, val, tl.minimum(tl.maximum(val, lo), hi))
        tl.store(out + f * n64 + offs, val, mask=mask)


# m (the particle count) may be 1: Triton would make it a constant without .to()
@triton.jit(do_not_specialize=["m"])
def _sample_kernel(
    fields,  # (n_fields, nx, ny)
    px,  # (m,) positions in grid-index units
    py,
    out,  # (n_fields, m)
    nx,
    ny,
    m,
    N_FIELDS: tl.constexpr,
    WX: tl.constexpr,
    WY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < m
    x = tl.load(px + offs, mask=mask, other=0.0)
    y = tl.load(py + offs, mask=mask, other=0.0)
    fx = tl.floor(x)
    fy = tl.floor(y)
    ix = fx.to(tl.int32)
    iy = fy.to(tl.int32)
    n64 = (nx * ny).to(tl.int64)
    m64 = m.to(tl.int64)
    for f in tl.static_range(N_FIELDS):
        val = _interp(fields + f * n64, ix, iy, x - fx, y - fy, nx, ny, WX, WY)
        tl.store(out + f * m64 + offs, val, mask=mask)


def sample(
    fields: torch.Tensor,
    px: torch.Tensor,
    py: torch.Tensor,
    boundaries: tuple = ("periodic", "periodic"),
) -> torch.Tensor:
    """M4' interpolation of contiguous float32 fields ``(k, nx, ny)`` at positions
    ``px, py`` (grid-index units, any shape): ``(k, *px.shape)``."""
    k, nx, ny = fields.shape
    if nx * ny >= 2**31:
        raise ValueError(f"grid too large for 32-bit indices: {nx}x{ny}")
    fields = fields.contiguous()
    shape = px.shape
    px, py = px.reshape(-1).contiguous(), py.reshape(-1).contiguous()
    m = px.numel()
    out = torch.empty((k, m), dtype=fields.dtype, device=fields.device)
    if m:
        with torch.cuda.device(fields.device):
            _sample_kernel[(triton.cdiv(m, BLOCK),)](
                fields,
                px,
                py,
                out,
                nx,
                ny,
                m,
                N_FIELDS=k,
                WX=MODES[boundary_kind(boundaries[0])],
                WY=MODES[boundary_kind(boundaries[1])],
                BLOCK=BLOCK,
                **LAUNCH_OPTIONS,
            )
    return out.reshape(k, *shape)


def advect(
    fields: torch.Tensor,
    vel_now: tuple[torch.Tensor, torch.Tensor],
    vel_mid: tuple[torch.Tensor, torch.Tensor],
    vel_end: tuple[torch.Tensor, torch.Tensor],
    s: float,
    boundaries: tuple = ("periodic", "periodic"),
    limit_from: int | None = None,
    zero_outside: int = 0,
) -> torch.Tensor:
    """Advect contiguous float32 fields ``(k, nx, ny)``; velocities are ``(nx, ny)``.

    ``boundaries`` are the boundary types of the x and y axes (or bools:
    walls or periodic): mirror nodes beyond walls, edge nodes beyond open
    ends, or zero for the first ``zero_outside`` fields.
    Fields ``limit_from`` onwards are clipped to the range of their cell's
    nodes (see vicflow.advect).
    """
    if limit_from is not None and limit_from < 0:
        raise ValueError(f"limit_from must be >= 0, got {limit_from}")
    k, nx, ny = fields.shape
    if nx * ny >= 2**31:
        raise ValueError(f"grid too large for 32-bit indices: {nx}x{ny}")
    fields = fields.contiguous()
    out = torch.empty_like(fields)
    vels = [t.contiguous() for t in (*vel_now, *vel_mid, *vel_end)]
    grid = (triton.cdiv(nx * ny, BLOCK),)
    # Triton launches on the current CUDA device and stream: make them the tensors'
    with torch.cuda.device(fields.device):
        _advect_kernel[grid](
            fields,
            out,
            *vels,
            float(s),
            nx,
            ny,
            N_FIELDS=k,
            LIMIT_FROM=k if limit_from is None else min(int(limit_from), k),
            ZERO_UNTIL=min(int(zero_outside), k),
            WX=MODES[boundary_kind(boundaries[0])],
            WY=MODES[boundary_kind(boundaries[1])],
            BLOCK=BLOCK,
            **LAUNCH_OPTIONS,
        )
    return out

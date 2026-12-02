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

BLOCK = 256


@triton.jit
def _wrap(i, n):
    r = i % n
    return tl.where(r < 0, r + n, r)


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
def _interp(ptr, px, py, nx, ny):
    """M4' interpolation of one periodic (nx, ny) field at grid-index positions."""
    fx = tl.floor(px)
    fy = tl.floor(py)
    wx0, wx1, wx2, wx3 = _m4p(px - fx)
    wy0, wy1, wy2, wy3 = _m4p(py - fy)
    ix = fx.to(tl.int32) - 1
    iy = fy.to(tl.int32) - 1
    y0 = _wrap(iy, ny)
    y1 = _wrap(iy + 1, ny)
    y2 = _wrap(iy + 2, ny)
    y3 = _wrap(iy + 3, ny)
    r0 = _row(ptr, _wrap(ix, nx) * ny, y0, y1, y2, y3, wy0, wy1, wy2, wy3)
    r1 = _row(ptr, _wrap(ix + 1, nx) * ny, y0, y1, y2, y3, wy0, wy1, wy2, wy3)
    r2 = _row(ptr, _wrap(ix + 2, nx) * ny, y0, y1, y2, y3, wy0, wy1, wy2, wy3)
    r3 = _row(ptr, _wrap(ix + 3, nx) * ny, y0, y1, y2, y3, wy0, wy1, wy2, wy3)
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
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = nx * ny
    mask = offs < n
    offs = tl.where(mask, offs, 0)  # keep inactive lanes on a valid node
    x = (offs // ny).to(tl.float32)
    y = (offs % ny).to(tl.float32)

    k1u = tl.load(u_end + offs)
    k1v = tl.load(v_end + offs)
    px = x - 0.5 * s * k1u
    py = y - 0.5 * s * k1v
    k2u = _interp(u_mid, px, py, nx, ny)
    k2v = _interp(v_mid, px, py, nx, ny)
    px = x - 0.5 * s * k2u
    py = y - 0.5 * s * k2v
    k3u = _interp(u_mid, px, py, nx, ny)
    k3v = _interp(v_mid, px, py, nx, ny)
    px = x - s * k3u
    py = y - s * k3v
    k4u = _interp(u_now, px, py, nx, ny)
    k4v = _interp(v_now, px, py, nx, ny)
    px = x - s * (k1u + 2.0 * k2u + 2.0 * k3u + k4u) / 6.0
    py = y - s * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0

    n64 = n.to(tl.int64)  # k * n can exceed 2^31 with several fields
    for f in tl.static_range(N_FIELDS):
        val = _interp(fields + f * n64, px, py, nx, ny)
        tl.store(out + f * n64 + offs, val, mask=mask)


def advect(
    fields: torch.Tensor,
    vel_now: tuple[torch.Tensor, torch.Tensor],
    vel_mid: tuple[torch.Tensor, torch.Tensor],
    vel_end: tuple[torch.Tensor, torch.Tensor],
    s: float,
) -> torch.Tensor:
    """Advect contiguous float32 fields ``(k, nx, ny)``; velocities are ``(nx, ny)``."""
    k, nx, ny = fields.shape
    if nx * ny >= 2**31:
        raise ValueError(f"grid too large for 32-bit indices: {nx}x{ny}")
    fields = fields.contiguous()
    out = torch.empty_like(fields)
    vels = [t.contiguous() for t in (*vel_now, *vel_mid, *vel_end)]
    grid = (triton.cdiv(nx * ny, BLOCK),)
    # Triton launches on the current CUDA device and stream: make them the tensors'
    with torch.cuda.device(fields.device):
        _advect_kernel[grid](fields, out, *vels, float(s), nx, ny, N_FIELDS=k, BLOCK=BLOCK)
    return out

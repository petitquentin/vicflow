"""Fused semi-Lagrangian advection kernel in Metal (Apple Silicon GPUs).

Same algorithm as ``triton_advect``: one GPU thread per node runs the RK4
backtrace and the final M4' interpolations in registers. Compiled at first
use through ``torch.mps.compile_shader``.

Node indices are 32-bit, so grids are limited to 46340^2 nodes; offsets
between fields are 64-bit, so any number of fields fits.
"""

from __future__ import annotations

import torch

from ...grid import boundary_kind

# boundary modes of an axis, as the kernel takes them
MODES = {"periodic": 0, "wall": 1, "open": 2}

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

// wrap (periodic, mode 0), reflect about both walls (1) or clamp (open, 2) a node index
inline int node_index(int i, int n, int mode) {
    if (mode == 2) return clamp(i, 0, n - 1);
    bool wall = mode == 1;
    int period = wall ? 2 * (n - 1) : n;
    int r = i % period;
    if (r < 0) r += period;
    return (wall && r >= n) ? period - r : r;
}

// M4' weights of the nodes at offsets -1, 0, 1, 2 from floor(x)
inline void m4p(float t, thread float w[4]) {
    float t2 = t * t;
    float t3 = t2 * t;
    w[0] = 0.5f * (-t3 + 2.0f * t2 - t);
    w[1] = 1.5f * t3 - 2.5f * t2 + 1.0f;
    w[2] = -1.5f * t3 + 2.0f * t2 + 0.5f * t;
    w[3] = 0.5f * (t3 - t2);
}

struct Stencil {
    int row[4];   // wrapped x index times ny
    int col[4];   // wrapped y index
    float wx[4];
    float wy[4];
    float inx[4];  // 1 if the node is in the domain along x, 0 beyond an open end
    float iny[4];
};

// stencil at (ix + dx, iy + dy): integer node indices plus float offsets in
// cells, so that a small offset keeps its float32 precision at any grid size
inline Stencil stencil(int ix, int iy, float dx, float dy, int nx, int ny, int wx, int wy) {
    Stencil s;
    float fx = floor(dx);
    float fy = floor(dy);
    m4p(dx - fx, s.wx);
    m4p(dy - fy, s.wy);
    int x0 = ix + int(fx) - 1;
    int y0 = iy + int(fy) - 1;
    for (int a = 0; a < 4; ++a) {
        s.row[a] = node_index(x0 + a, nx, wx) * ny;
        s.col[a] = node_index(y0 + a, ny, wy);
        s.inx[a] = (wx != 2 || (x0 + a >= 0 && x0 + a < nx)) ? 1.0f : 0.0f;
        s.iny[a] = (wy != 2 || (y0 + a >= 0 && y0 + a < ny)) ? 1.0f : 0.0f;
    }
    return s;
}

// zero: the field reads 0 beyond open ends (the vorticity), else its edge values
inline float gather(device const float* f, thread const Stencil& s, bool zero = false) {
    float acc = 0.0f;
    for (int a = 0; a < 4; ++a) {
        float r = 0.0f;
        for (int b = 0; b < 4; ++b) {
            float v = f[s.row[a] + s.col[b]];
            r += s.wy[b] * (zero ? v * s.iny[b] : v);
        }
        acc += s.wx[a] * (zero ? r * s.inx[a] : r);
    }
    return acc;
}

inline float corner(device const float* f, thread const Stencil& s, int a, int b, bool zero) {
    float v = f[s.row[a] + s.col[b]];
    return zero ? v * (s.inx[a] * s.iny[b]) : v;
}

kernel void advect(device const float* fields [[buffer(0)]],
                   device float* out [[buffer(1)]],
                   device const float* u_now [[buffer(2)]],
                   device const float* v_now [[buffer(3)]],
                   device const float* u_mid [[buffer(4)]],
                   device const float* v_mid [[buffer(5)]],
                   device const float* u_end [[buffer(6)]],
                   device const float* v_end [[buffer(7)]],
                   constant float& s [[buffer(8)]],
                   constant long& nx_ [[buffer(9)]],      // torch passes Python ints as int64
                   constant long& ny_ [[buffer(10)]],
                   constant long& nfields [[buffer(11)]],
                   constant long& walls_x [[buffer(12)]],  // 0 periodic, 1 walls, 2 open
                   constant long& walls_y [[buffer(13)]],
                   constant long& limit_from [[buffer(14)]],  // first limited field
                   constant long& zero_until [[buffer(15)]],  // fields before: 0 beyond open ends
                   uint gid [[thread_position_in_grid]]) {
    int wx = int(walls_x);
    int wy = int(walls_y);
    int nx = int(nx_);
    int ny = int(ny_);
    int n = nx * ny;
    int i = int(gid);
    if (i >= n) return;
    int ix = i / ny;
    int iy = i % ny;

    // displacements from the node, not absolute positions (see torch_backend)
    float k1u = u_end[i];
    float k1v = v_end[i];
    Stencil st = stencil(ix, iy, -0.5f * s * k1u, -0.5f * s * k1v, nx, ny, wx, wy);
    float k2u = gather(u_mid, st);
    float k2v = gather(v_mid, st);
    st = stencil(ix, iy, -0.5f * s * k2u, -0.5f * s * k2v, nx, ny, wx, wy);
    float k3u = gather(u_mid, st);
    float k3v = gather(v_mid, st);
    st = stencil(ix, iy, -s * k3u, -s * k3v, nx, ny, wx, wy);
    float k4u = gather(u_now, st);
    float k4v = gather(v_now, st);
    float dx = -s * (k1u + 2.0f * k2u + 2.0f * k3u + k4u) / 6.0f;
    float dy = -s * (k1v + 2.0f * k2v + 2.0f * k3v + k4v) / 6.0f;

    st = stencil(ix, iy, dx, dy, nx, ny, wx, wy);
    for (long f = 0; f < nfields; ++f) {
        long base = f * long(n);  // k * n can exceed 2^31 with several fields
        device const float* g = fields + base;
        bool zero = f < zero_until;
        float val = gather(g, st, zero);
        if (f >= limit_from && !isnan(val)) {
            // clip to the range of the 4 nodes of the cell. A NaN anywhere in
            // the 4 x 4 stencil makes val NaN: keep it, as np.clip would
            float a = corner(g, st, 1, 1, zero);
            float b = corner(g, st, 1, 2, zero);
            float c = corner(g, st, 2, 1, zero);
            float d = corner(g, st, 2, 2, zero);
            val = clamp(val, min(min(a, b), min(c, d)), max(max(a, b), max(c, d)));
        }
        out[base + i] = val;
    }
}

// M4' interpolation of fields (nfields, nx, ny) at m positions (px, py), in
// grid-index units (particles): out is (nfields, m)
kernel void sample(device const float* fields [[buffer(0)]],
                   device const float* px [[buffer(1)]],
                   device const float* py [[buffer(2)]],
                   device float* out [[buffer(3)]],
                   constant long& nx_ [[buffer(4)]],
                   constant long& ny_ [[buffer(5)]],
                   constant long& nfields [[buffer(6)]],
                   constant long& m_ [[buffer(7)]],
                   constant long& walls_x [[buffer(8)]],
                   constant long& walls_y [[buffer(9)]],
                   uint gid [[thread_position_in_grid]]) {
    int nx = int(nx_);
    int ny = int(ny_);
    long m = m_;
    long i = long(gid);
    if (i >= m) return;
    float x = px[i];
    float y = py[i];
    float fx = floor(x);
    float fy = floor(y);
    Stencil st = stencil(int(fx), int(fy), x - fx, y - fy, nx, ny, int(walls_x), int(walls_y));
    for (long f = 0; f < nfields; ++f) {
        out[f * m + i] = gather(fields + f * long(nx * ny), st);
    }
}
"""

_library = None


def _lib():
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(SOURCE)
    return _library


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
        wx, wy = (MODES[boundary_kind(b)] for b in boundaries)
        _lib().sample(fields, px, py, out, nx, ny, k, m, wx, wy, threads=m)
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
    wx, wy = (MODES[boundary_kind(b)] for b in boundaries)
    first = k if limit_from is None else min(int(limit_from), k)
    zero = min(int(zero_outside), k)
    _lib().advect(fields, out, *vels, float(s), nx, ny, k, wx, wy, first, zero, threads=nx * ny)
    return out

"""Fused semi-Lagrangian advection kernel in Metal (Apple Silicon GPUs).

Same algorithm as ``triton_advect``: one GPU thread per node runs the RK4
backtrace and the final M4' interpolations in registers. Compiled at first
use through ``torch.mps.compile_shader``.

Node indices are 32-bit, so grids are limited to 46340^2 nodes; offsets
between fields are 64-bit, so any number of fields fits.
"""

from __future__ import annotations

import torch

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

inline int wrap(int i, int n) {
    int r = i % n;
    return r < 0 ? r + n : r;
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
};

inline Stencil stencil(float px, float py, int nx, int ny) {
    Stencil s;
    float fx = floor(px);
    float fy = floor(py);
    m4p(px - fx, s.wx);
    m4p(py - fy, s.wy);
    int ix = int(fx) - 1;
    int iy = int(fy) - 1;
    for (int a = 0; a < 4; ++a) {
        s.row[a] = wrap(ix + a, nx) * ny;
        s.col[a] = wrap(iy + a, ny);
    }
    return s;
}

inline float gather(device const float* f, thread const Stencil& s) {
    float acc = 0.0f;
    for (int a = 0; a < 4; ++a) {
        float r = 0.0f;
        for (int b = 0; b < 4; ++b) {
            r += s.wy[b] * f[s.row[a] + s.col[b]];
        }
        acc += s.wx[a] * r;
    }
    return acc;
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
                   uint gid [[thread_position_in_grid]]) {
    int nx = int(nx_);
    int ny = int(ny_);
    int n = nx * ny;
    int i = int(gid);
    if (i >= n) return;
    float x = float(i / ny);
    float y = float(i % ny);

    float k1u = u_end[i];
    float k1v = v_end[i];
    Stencil st = stencil(x - 0.5f * s * k1u, y - 0.5f * s * k1v, nx, ny);
    float k2u = gather(u_mid, st);
    float k2v = gather(v_mid, st);
    st = stencil(x - 0.5f * s * k2u, y - 0.5f * s * k2v, nx, ny);
    float k3u = gather(u_mid, st);
    float k3v = gather(v_mid, st);
    st = stencil(x - s * k3u, y - s * k3v, nx, ny);
    float k4u = gather(u_now, st);
    float k4v = gather(v_now, st);
    float px = x - s * (k1u + 2.0f * k2u + 2.0f * k3u + k4u) / 6.0f;
    float py = y - s * (k1v + 2.0f * k2v + 2.0f * k3v + k4v) / 6.0f;

    st = stencil(px, py, nx, ny);
    for (long f = 0; f < nfields; ++f) {
        long base = f * long(n);  // k * n can exceed 2^31 with several fields
        out[base + i] = gather(fields + base, st);
    }
}
"""

_library = None


def _lib():
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(SOURCE)
    return _library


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
    _lib().advect(fields, out, *vels, float(s), nx, ny, k, threads=nx * ny)
    return out

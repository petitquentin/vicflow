# Vicflow

**A GPU-accelerated 2D vortex-in-cell fluid simulator for generative art.**

[![Jardin: grey and moss-green stripes swept past stones by a current, rolled into wakes and eddies](assets/gallery/jardin.webp){ .vf-hero width=2560 height=1280 }](gallery.md)

*Jardin*, 16 384 × 8 192 cells on one GPU. More in the [gallery](gallery.md).

Vicflow simulates incompressible flows at Reynolds numbers in the millions,
on NVIDIA GPUs, Apple Silicon or the CPU. It turns them into
images: marbled colors, buoyant plumes, Rayleigh-Taylor fingers, vortex
streets, particle trails.

Vicflow builds on the numerical method of Mark J. Stock's
[vic2d](https://github.com/markstock/vic2d) and draws its inspiration from
the images he has made with that simulator. The same method is available
here in Python, as a library and a command-line tool that are easy to
install. A NumPy backend serves as the reference and a PyTorch backend runs
the advection as a fused native kernel on GPUs (Triton on NVIDIA, Metal on
Apple Silicon). See [Vicflow and vic2d](guide/vic2d.md).

```bash
pip install "vicflow[torch]"
```

```python
from vicflow import Simulation, recipes
from vicflow.image import write_image

scene = recipes.stripes(1024, seed=3)
sim = Simulation(**scene, backend="torch")
for frame in sim.frames(0.05, until=recipes.DURATIONS["stripes"]):
    write_image(f"frame{frame:03d}.png", sim.color, bits=16)
```

Or, without writing Python, from a [scene file](scene-files.md):

```bash
vicflow run stripes.toml --n 256     # a quick look at 256 cells
vicflow preview stripes.toml         # live, stirred with the mouse
```

## What it does

<div class="grid cards" markdown>

- **Periodic, walled or open domains.** Each axis is periodic, bounded by
  no-slip walls or open onto an unbounded plane. Solid obstacles anywhere
  in the flow. [Domains](guide/domains.md)
- **Density and color.** A buoyant density field (Boussinesq) and any number
  of passive color channels, carried in the same pass, read from and
  written to 16-bit PNGs. [Density and color](guide/density-and-color.md)
- **Particles and trails.** Tracers, heavy and settling particles (two-way
  coupled if they have mass) and the fading trails they draw.
  [Particles](guide/particles.md)
- **Sources.** Vortices dropped mid-run, heat and dye poured in, noise that
  keeps the flow stirred, colors fed back from an image.
  [Sources](guide/sources.md)
- **Long runs.** Adaptive time steps, animation frames evenly spaced in time,
  bit-for-bit checkpoints, clear errors on blow-ups.
  [Saving and resuming](guide/saving.md)
- **Ready-made scenes.** Recipes with tested parameters, building blocks,
  palettes interpolated in Oklab, TOML scene files and a `vicflow` command.
  [Recipes](guide/recipes.md)

</div>

## Speed

One time step at 1024² takes 0.32 ms on an NVIDIA RTX 5000 Ada and 2.2 ms on
an Apple M5. 4096² takes 10 ms and 45 ms.
See [Running on a GPU](guide/gpu.md).

## Status

Vicflow 1.0 is stable: the solver, its fields and `vicflow.image` form the
[public API](reference/index.md), kept within 1.x. Scenes, palettes,
recipes, sources, particles, scene files and the command line are public but
experimental: they may still change between minor versions and with them
the images they make. See [Compatibility](compatibility.md) and
the [changelog](changelog.md).

Vicflow is free software, under the GPL-3.0-or-later license, like vic2d.
If you use it in your work, please [cite it](citing.md).

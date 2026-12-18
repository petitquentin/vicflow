---
hide:
  - toc
---

# Gallery

Images made with Vicflow, straight from the simulation's color field (or
its particle trails), with no retouching unless the caption says so. Click
an image to see it at full size.

## Large canvases

These pieces are [scene files](scene-files.md), just like the examples
below, simply run much bigger: 14 336 to 20 480 cells on a side,
each on a single Apple M5 Max (128 GB). A few also call small Python
functions of their own to paint their starting patterns, which any scene
file can do. Click one to explore it in more detail, up to 2 560 pixels wide.

<div class="vf-gallery" markdown>

<figure class="wide" markdown>
[![Grey and moss-green stripes swept past stones by a current, rolled into wakes and eddies](assets/gallery/thumbs/jardin.webp){ width=1440 height=720 loading=lazy }](assets/gallery/jardin.webp){ .glightbox data-type="image" data-title="Jardin" data-description="16 384 × 8 192 cells, t = 2.67, 87 440 steps, 13.7 h" }
<figcaption markdown>
**Jardin.** Thin grey and moss-green stripes carried by a steady current past
fourteen stones: wakes, trapped eddies, threads rolled up and torn apart.
16 384 × 8 192 cells, open at both ends; t = 2.67 after 87 440 steps,
13.7 hours. The stones are solid obstacles in the simulation; their look is
painted on the image afterwards.
</figcaption>
</figure>

<figure markdown>
[![A spiral of orange, cream and blue stripes in a square basin, broken into fine turbulence](assets/gallery/thumbs/gyre.webp){ width=720 height=720 loading=lazy }](assets/gallery/gyre.webp){ .glightbox data-type="image" data-title="Gyre" data-description="14 336² cells, t = 2.5, 8 368 steps, 1.5 h" }
<figcaption markdown>
**Gyre.** One large vortex in a closed basin winds hundreds of stripes into a
spiral; their buoyancy (light colors are light fluid) and the walls break it
into fine turbulence. 14 336² cells, t = 2.5, 8 368 steps, 1.5 hours.
</figcaption>
</figure>

<figure markdown>
[![Drops of saturated colors on a black background, stretched into filaments and spirals](assets/gallery/thumbs/nebuleuse.webp){ width=720 height=720 loading=lazy }](assets/gallery/nebuleuse.webp){ .glightbox data-type="image" data-title="Nébuleuse" data-description="16 384² cells, t = 3, 24 266 steps, 3.6 h" }
<figcaption markdown>
**Nébuleuse.** 110 drops of saturated color on a night background, torn
apart by a swarm of vortices of every size. 16 384² cells, periodic, t = 3,
24 266 steps, 3.6 hours.
</figcaption>
</figure>

<figure markdown>
[![Bands of orange, grey and brown lava mixed by rising and sinking plumes](assets/gallery/thumbs/magma.webp){ width=720 height=720 loading=lazy }](assets/gallery/magma.webp){ .glightbox data-type="image" data-title="Magma" data-description="14 336² cells, t = 3.2, 9 539 steps, 2.6 h" }
<figcaption markdown>
**Magma.** The [`stripes` recipe](guide/recipes.md) in lava colors: the
density follows the lightness, so light rock rises and dark red sinks.
14 336² cells between walls, t = 3.2, 9 539 steps, 2.6 hours.
</figcaption>
</figure>

<figure class="wide" markdown>
[![Glowing yellow plumes rising through dark red layers](assets/gallery/thumbs/magma-convection.webp){ width=1440 height=720 loading=lazy }](assets/gallery/magma-convection.webp){ .glightbox data-type="image" data-title="Convection" data-description="20 480 × 10 240 cells, t = 5, 33 147 steps, 8.5 h" }
<figcaption markdown>
**Convection.** A basin heated from below and cooled from above: glowing
plumes rise without end through layers of basalt and carmine.
20 480 × 10 240 cells, walls at the top and bottom; t = 5 after 33 147 steps,
8.5 hours. The heating and cooling are [sources](guide/sources.md) that
relax the density and color of thin bands along the walls.
</figcaption>
</figure>

<figure class="wide" markdown>
[![Green, yellow, violet and pink curtains folded into turbulent mushrooms](assets/gallery/thumbs/aurore.webp){ width=1152 height=720 loading=lazy }](assets/gallery/aurore.webp){ .glightbox data-type="image" data-title="Aurore" data-description="16 384 × 10 240 cells, t = 3.06, 21 954 steps, 3.4 h" }
<figcaption markdown>
**Aurore.** Vertical curtains of color on both sides of a heavy-over-light
interface, folded by the Rayleigh-Taylor fingers into mushrooms, then into
turbulence. 16 384 × 10 240 cells, t = 3.06, 21 954 steps, 3.4 hours.
</figcaption>
</figure>

</div>

## Examples you can run

Each of these comes from a scene file of
[`examples/scenes/`](https://github.com/petitquentin/vicflow/tree/main/examples/scenes),
run at 2 048 cells along the longer side on an Apple M5 laptop (16 GB).
The caption gives the command; `python examples/gallery.py render` runs them
all. Flows this turbulent are chaotic, so another GPU, or another
resolution, gives an image of the same flow rather than the same pixels.

<div class="vf-gallery" markdown>

<figure class="wide" markdown>
[![Bands of red, orange, cream and blue overturned into mushroom-shaped plumes](assets/gallery/thumbs/rayleigh-taylor.webp){ width=1439 height=720 loading=lazy }](assets/gallery/rayleigh-taylor.webp){ .glightbox data-type="image" data-title="Rayleigh-Taylor" data-description="2 048 × 1 024 cells, t = 1.8, 1 283 steps, 31 s" }
<figcaption markdown>
**Rayleigh-Taylor.** Heavy fluid over light in a channel, painted with
color bands: the wavy interface grows into fingers and mushrooms that
drag every band along. 2 048 × 1 024 cells, t = 1.8, 1 283 steps, 31 s.
`vicflow run examples/scenes/rayleigh_taylor.toml --n 2048 --until 1.8`
</figcaption>
</figure>

<figure markdown>
[![Thin red and brown stripes overturned by their buoyancy into rising and sinking plumes](assets/gallery/thumbs/stripes.webp){ width=720 height=720 loading=lazy }](assets/gallery/stripes.webp){ .glightbox data-type="image" data-title="Stripes" data-description="2 048² cells, t = 6, 2 256 steps, 2 min 50 s" }
<figcaption markdown>
**Stripes.** Hundreds of thin stripes whose density follows their
lightness overturn on their own (the [`stripes` recipe](guide/recipes.md),
after vic2d's images). 2 048² cells, t = 6, 2 256 steps, 2 min 50 s.
`vicflow run examples/scenes/stripes.toml --n 2048`
</figcaption>
</figure>

<figure markdown>
[![Blue, cream and rust bands of ink stirred into marbled swirls](assets/gallery/thumbs/marbling.webp){ width=720 height=720 loading=lazy }](assets/gallery/marbling.webp){ .glightbox data-type="image" data-title="Marbling" data-description="2 048² cells, t = 3.3, 943 steps, 31 s" }
<figcaption markdown>
**Marbling.** Bands of ink with a faint grain, stirred by a few slow
eddies. 2 048² cells, t = 3.3, 943 steps, 31 s.
`vicflow run examples/scenes/marbling.toml --n 2048 --until 3.3`
</figcaption>
</figure>

<figure markdown>
[![Red and grey particle trails wrapped around dark vortex cores](assets/gallery/thumbs/particles.webp){ width=720 height=720 loading=lazy }](assets/gallery/particles.webp){ .glightbox data-type="image" data-title="Particle trails" data-description="2 048² cells, 800 000 particles, t = 1.8, 1 670 steps, 1 min 41 s" }
<figcaption markdown>
**Particle trails.** 800 000 heavy particles in decaying turbulence draw
their paths; the eddies fling them out of their cores. 2 048² cells,
t = 1.8, 1 670 steps, 1 min 41 s.
`vicflow run examples/scenes/particles.toml --n 2048 --until 1.8 --set particles.count=800000`
</figcaption>
</figure>

<figure class="wide" markdown>
[![Teal color bands rolled into a von Kármán vortex street behind a cylinder](assets/gallery/thumbs/cylinder.webp){ width=1439 height=720 loading=lazy }](assets/gallery/cylinder.webp){ .glightbox data-type="image" data-title="Cylinder wake" data-description="2 048 × 1 024 cells, t = 1.5, 6 153 steps, 3 min 21 s" }
<figcaption markdown>
**Cylinder wake.** A stream flows past a cylinder in an open box and
sheds the first vortices of a von Kármán street (Reynolds number 1 000).
2 048 × 1 024 cells, t = 1.5, 6 153 steps, 3 min 21 s.
`vicflow run examples/scenes/cylinder.toml --n 2048 --until 1.5`
</figcaption>
</figure>

</div>

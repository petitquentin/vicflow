# Scene files and runs

The [scene file format](../scene-files.md) is the main interface; these
classes run scene files from Python.

```python
from vicflow.scenefile import Scene

scene = Scene.from_file("stripes.toml", n=256, overrides=["recipe.palette=dusk"])
sim = scene.simulation(backend="torch")  # sources and particles included
sim.run_until(1.0, callback=scene.release())  # the particles' release schedule, or None
```

::: vicflow.scenefile.Scene

::: vicflow.scenefile.SceneError

::: vicflow.runs.Run

# Development

Vicflow is developed on [GitHub](https://github.com/petitquentin/vicflow)
with [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # create the environment (PyTorch included)
uv run pytest                            # tests, including the comparison with vic2d
uv run ruff check . && uv run ruff format .
uv run python benchmarks/step_time.py    # ms per step for every available backend
```

The test header shows the device and the fused kernel in use. On a GPU, the
kernel tests fail, rather than skip, when no fused kernel is found. Set
`VICFLOW_ALLOW_NO_FUSED_KERNEL=1` only if that is expected.
`VICFLOW_LARGE_TESTS=1` also runs the kernel tests on stacks of fields of
more than 2³¹ and 2³² elements in all. They need about 40 GiB of GPU memory
and skip when it is not free.

## Documentation

This site is built with [MkDocs](https://www.mkdocs.org) and
[Material for MkDocs](https://squidfunk.github.io/mkdocs-material/). The API
reference is generated from the docstrings by
[mkdocstrings](https://mkdocstrings.github.io). The sources are in `docs/`
and `mkdocs.yml`.

```bash
uv run --group docs mkdocs serve           # live preview on http://127.0.0.1:8000
uv run --group docs mkdocs build --strict  # what CI runs: warnings are errors
```

Every pull request and push builds the site in CI. Pushes to `main` publish
it to GitHub Pages.

## Branches and releases

Work happens on feature branches from `dev`, merged into `dev` once the tests
pass and a review is done. `main` only receives stable versions, tagged
`vX.Y.Z`. Pushing a tag publishes that version to PyPI, then, for a final
version (not a pre-release), creates the GitHub release, which Zenodo archives
with a DOI. The release
checklist, GPU tests included, is
[`RELEASING.md`](https://github.com/petitquentin/vicflow/blob/main/RELEASING.md).

## Design rules

- The NumPy backend (`advect.py`, `diffusion.py`, `poisson.py`) is the
  reference oracle, kept simple and readable. New physics goes there first,
  with tests (analytic cases, and vic2d reference cases when they apply),
  then into the PyTorch backend, tested against NumPy, and into the fused
  kernels, tested against the PyTorch path.
- Defaults favour stable, artefact-free runs. Matching vic2d is an option.
- Any state a step depends on is saved and restored by `save`/`load`:
  resuming is bit for bit.

## Testing against vic2d

[`tests/reference/`](https://github.com/petitquentin/vicflow/tree/main/tests/reference)
holds the vic2d runs used as an oracle and the scripts that regenerate them.
[`validation/turbulence_vs_legacy.py`](https://github.com/petitquentin/vicflow/blob/main/validation/turbulence_vs_legacy.py)
runs a larger case (decaying turbulence, 1024²) with both codes and draws
them side by side.

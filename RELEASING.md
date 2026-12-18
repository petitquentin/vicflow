# Releasing Vicflow

The checklist for publishing a version. CI covers Linux and macOS on the CPU
only: the GPU paths (the fused Metal and Triton kernels) are checked by hand,
on real hardware, before every release. Versions follow the
[compatibility rules](https://petitquentin.github.io/vicflow/compatibility/):
a changed default result waits for a major version; a bug fix that changes
results goes under "Changed results" in the CHANGELOG.

`X.Y.Z` below stands for the new version: `1.2.0`, or `1.0.0rc1` for a
release candidate (tag `v1.0.0rc1`, installed with `pip install --pre`).

## 1. Prepare the release branch

From an up-to-date `dev`:

```bash
git switch -c release/X.Y.Z dev
uv version X.Y.Z                      # pyproject.toml and uv.lock
```

- `CHANGELOG.md`: move the `[Unreleased]` entries under `## [X.Y.Z] - YYYY-MM-DD`
  with a one-line summary (for a final version, this section becomes the GitHub release notes); "Changed results" and "Migrating" sections when they
  apply; update the compare links at the bottom.
- `ROADMAP.md`: drop what this version does.
- For `1.0.0rc1` and later: classifier `Development Status :: 5 - Production/Stable`.

Then, locally:

```bash
uv run ruff check . && uv run ruff format --check .
uv lock --check
uv run pytest
uv run --group docs mkdocs build --strict
uv build && uvx twine check --strict dist/*
```

## 2. Test on the GPUs

On each machine, from a clean checkout of the release branch (`git archive`
rather than a copy of a working tree), with the full suite:

- **Apple Silicon** (MPS, Metal kernel), torch from the lock: `uv sync && uv run pytest`.
- **NVIDIA** (CUDA, Triton kernel), torch from the lock (CUDA 13 wheels, driver
  ≥ 580). When possible, also the oldest supported torch (2.14, CUDA 12.6
  wheels) on an older driver. Never `uv sync` on a machine whose driver is too
  old for the lock's torch: build a venv with the matching torch wheel and
  install the tree with `pip install --no-deps`.

For each run:

- the test header shows the expected device and kernel (`device mps, fused
  kernel metal` or `device cuda, fused kernel triton`). On a GPU the kernel
  tests fail when no fused kernel is found; do not set
  `VICFLOW_ALLOW_NO_FUSED_KERNEL` for a release run;
- the only skips are the expected ones (`pytest -rs`): the other device's tests,
  and the large tests below unless they were asked for;
- `uv run python benchmarks/step_time.py` runs, and its timings are in line
  with the previous release (on a GPU nobody else is using; otherwise note it).

When the kernels changed, also run the large tests (fields of more than 2³¹
and 2³² elements, ~40 GiB of GPU memory) on each GPU:
`VICFLOW_LARGE_TESTS=1 uv run pytest tests/test_kernels.py -k more_than_2_31`.

The first CUDA run after a change to `triton_advect.py` compiles every kernel
variant the suite uses and takes tens of minutes; later runs are fast.

On a shared GPU, check that it is free first (`nvidia-smi`) and pick one with
`CUDA_VISIBLE_DEVICES`; if none is free, cap the process's memory
(`torch.cuda.set_per_process_memory_fraction`) so that nobody else is pushed
out. The timings of such a run are not meaningful.

## 3. Dry run on TestPyPI

Required for every major or minor version (`X.Y.0`) and every pre-release
(`1.0.0rc1`); optional for a patch version (`X.Y.Z`, Z > 0).

Push the release branch, then run the Publish workflow by hand on it (Actions →
Publish → Run workflow → `release/X.Y.Z`). It runs CI, then publishes
`X.Y.Z.devN` (N = the run number) to TestPyPI. Repeat as needed: each run gets
a new number.

Install it in a clean virtual environment on each GPU machine, with the
dependencies from PyPI and only vicflow from TestPyPI:

```bash
python -m venv /tmp/vf && . /tmp/vf/bin/activate
pip install numpy pypng torch matplotlib pytest   # dependencies, from PyPI
pip install --no-deps --index-url https://test.pypi.org/simple/ "vicflow==X.Y.Z.devN"
mkdir /tmp/vf-src && git archive release/X.Y.Z | tar -x -C /tmp/vf-src
cd /tmp/vf-src && python -m pytest -rs            # the tests, against the installed wheel
```

(Take the dependency list from `pyproject.toml`; on an older NVIDIA driver,
the matching torch wheel.) With the `src/` layout the tests import the
installed package, so a file missing from the wheel shows up here. Same
checks as in step 2.

## 4. Publish

1. Merge `release/X.Y.Z` into `dev` (`--no-ff`) and push `dev`.
2. Open a pull request `dev` → `main`. Wait for a fully green CI: the `ci-ok`
   job passes only if every job succeeded (if the macOS jobs get no runner,
   rerun them). Merge it.
3. Tag the merge commit on `main` and push the tag:

   ```bash
   git switch main && git pull
   git tag -a vX.Y.Z -m "Vicflow X.Y.Z" && git push origin vX.Y.Z
   ```

   The Publish workflow checks that the tag matches the version in
   `pyproject.toml`, runs CI, builds, and waits for approval of the `pypi`
   environment before uploading. **Tags `v*` cannot be moved or deleted**
   (repository ruleset): check the tagged commit before pushing. A mistake
   after that is fixed by a new patch version.
4. Approve the `pypi` deployment. Once PyPI serves the version, the workflow
   creates the GitHub release itself: the tag's CHANGELOG section as notes,
   the wheel and sdist attached. Zenodo archives GitHub *releases*, not
   tags: that release is what gives the version its DOI. Pre-releases
   (`rc`, `a`, `b`) get no GitHub release, so that Zenodo does not archive
   them; TestPyPI runs never create one either. Do not create one by hand. The notes are extracted before anything
   is published: a missing CHANGELOG section fails the build, not the
   release. If the release job fails after PyPI succeeded, rerun it from the
   Actions page (delete first any draft release it left behind: `gh release
   create` uploads the files to a draft, then publishes it).

## 5. Check the published version

- On each GPU machine, in a clean virtual environment:
  `pip install "vicflow[torch,preview]==X.Y.Z"` (`--pre` for a release
  candidate), then the tests of `git archive vX.Y.Z` as in step 3. PyPI's
  index and uv's cache can lag a few minutes (`uv pip install --refresh`).
- The GitHub release exists, with the right notes (none for a pre-release).
- The documentation site (published from `main` by the Docs workflow) shows
  the new version.
- Zenodo lists the new version under the concept DOI, with the right title,
  authors and licence (not for a pre-release).

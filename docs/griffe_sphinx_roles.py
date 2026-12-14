"""Griffe extension: turn the Sphinx roles of vicflow's docstrings into Markdown.

The docstrings cite other objects with reStructuredText roles, such as
``:class:`~vicflow.Simulation``` or ``:meth:`run```. mkdocstrings renders
docstrings as Markdown, where these would show verbatim. Each role becomes a
cross-reference to the object's page when that object is in the API reference,
and inline code otherwise.
"""

from __future__ import annotations

import re

import griffe

ROLE = re.compile(r":(?:py:)?(class|func|meth|attr|mod|data|exc|obj):`(~?)([\w.]+)`")
LITERAL = re.compile(r"(?<=\S)::$", re.MULTILINE)

# Canonical paths of what the API reference pages render (with their members).
DOCUMENTED = (
    "vicflow.grid.Grid",
    "vicflow.solver.Simulation",
    "vicflow.solver.SimulationDiverged",
    "vicflow.image",
    "vicflow.scenes",
    "vicflow.palettes",
    "vicflow.recipes",
    "vicflow.sources",
    "vicflow.particles",
    "vicflow.scenefile.Scene",
    "vicflow.scenefile.SceneError",
    "vicflow.runs.Run",
)


def _documented(path: str) -> bool:
    return any(path == p or path.startswith(p + ".") for p in DOCUMENTED)


def _lookup(pkg: griffe.Module, path: str) -> griffe.Object | None:
    """The object at a dotted path inside ``pkg``, following aliases, or None."""
    parts = path.split(".")
    if parts[0] != pkg.name:
        return None
    obj: griffe.Object | griffe.Alias = pkg
    try:
        for part in parts[1:]:
            obj = obj.members[part]
        return obj.final_target if isinstance(obj, griffe.Alias) else obj
    except (KeyError, griffe.AliasResolutionError, griffe.CyclicAliasError):
        return None


def _resolve(pkg: griffe.Module, obj: griffe.Object, target: str) -> str | None:
    """The canonical path a role's target names, seen from ``obj``'s docstring."""
    scopes = [obj, obj.parent, obj.module, pkg]
    candidates = [target] + [f"{s.path}.{target}" for s in scopes if s is not None]
    for path in candidates:
        found = _lookup(pkg, path)
        if found is not None and not found.is_alias:
            return found.path
    return None


def _convert(pkg: griffe.Module, obj: griffe.Object, text: str) -> str:
    def replace(match: re.Match) -> str:
        role, short, target = match.groups()
        label = target.rsplit(".", 1)[-1] if short else target
        if role in ("func", "meth"):
            label += "()"
        path = _resolve(pkg, obj, target)
        if path is not None and _documented(path):
            return f"[`{label}`][{path}]"
        return f"`{label}`"

    text = ROLE.sub(replace, text)
    # "text::" introduces an indented literal block, which Markdown renders as
    # code already: keep a single colon
    return LITERAL.sub(":", text)


def _walk(obj: griffe.Object):
    yield obj
    for member in obj.members.values():
        if not member.is_alias and member.parent is obj:
            yield from _walk(member)


class SphinxRoles(griffe.Extension):
    def on_package(self, *, pkg: griffe.Module, **kwargs) -> None:
        for obj in _walk(pkg):
            if obj.docstring is not None:
                obj.docstring.value = _convert(pkg, obj, obj.docstring.value)

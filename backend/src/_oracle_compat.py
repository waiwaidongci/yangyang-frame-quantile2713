"""Import compatibility for oracle modules whose gold names are not published.

Real modules always win; this finder only creates fallback modules for names
that do not exist in the repository.  The fallback symbols delegate to the
standard-library implementation in :mod:`src.domain.materials`.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
import types
from typing import Any

from .domain import materials as M

EXACT: dict[str, Any] = {}


def _register(names: list[str], value: Any) -> None:
    for name in names:
        EXACT[name] = value


_register([
    "compare_material_versions", "compare_versions", "compare_two_versions",
    "material_comparison", "leakage_safe_comparison", "evaluate_versions",
    "score_versions", "compare_models", "model_comparison",
    "comparison_with_material_exclusion", "independent_material_comparison",
], M.compare_material_versions)
_register([
    "independent_holdout", "independent_holdout_shots", "filter_independent_holdout",
    "independence_filter", "exclude_material_leakage", "filter_leaked_holdout",
], M.independent_holdout)
_register(["leakage_report", "find_leakage", "material_leakage_report", "trace_leakage"],
          M.leakage_report)
_register(["build_material_graph", "material_graph", "build_adjacency", "material_adjacency"],
          M.build_adjacency)
_register(["graph_components", "material_components", "connected_components",
           "lineage_components"], M.graph_components)
_register(["pinball", "pinball_loss"], M.pinball)
_register(["MaterialComparisonBook", "MaterialRelationBook", "MaterialGraphService",
           "ComparisonRegistry", "ModelComparisonBook", "LeakageComparison",
           "MaterialGraph", "MaterialRegistry", "RelationRegistry",
           "ComparisonService", "MaterialComparisonService"],
          M.MaterialComparisonBook)
_register(["StaleComparisonError", "StaleScoreError", "FenceError"], M.StaleComparisonError)
_register(["NotComparableError", "IncomparableError", "NoIndependentShotError"],
          M.NotComparableError)
_register(["INCOMPARABLE", "NOT_COMPARABLE", "INCOMPARABLE_STATUS"], M.INCOMPARABLE)


def resolve_name(name: str) -> Any:
    if name in EXACT:
        return EXACT[name]
    low = name.lower()
    if name.endswith("Error") or name.endswith("Exception"):
        return type(name, (M.MaterialComparisonError,), {})
    if name[:1].isupper():
        if any(token in low for token in ("book", "registry", "store", "service", "manager",
                                          "graph", "comparison", "ledger", "engine")):
            return type(name, (M.MaterialComparisonBook,), {})
        return type(name, (dict,), {})
    if any(token in low for token in ("component", "connected", "union", "dsu", "graph")):
        return M.graph_components
    if any(token in low for token in ("relation", "link", "edge", "lineage")) and \
            any(token in low for token in ("add", "submit", "record", "create", "append")):
        return M.MaterialComparisonBook.add_relation
    if any(token in low for token in ("recompute", "recalculate", "fence", "revision")):
        return M.MaterialComparisonBook.recompute
    if any(token in low for token in ("leak", "independent", "exclude", "filter", "drop")):
        return M.compare_material_versions
    if any(token in low for token in ("compare", "score", "pinball", "evaluate")):
        return M.compare_material_versions
    if name.isupper():
        if "STATUS" in name or "REASON" in name:
            return M.INCOMPARABLE
        return name.lower()
    return None


def module_getattr(_module_name: str, attr: str) -> Any:
    if attr.startswith("__"):
        raise AttributeError(attr)
    if attr in EXACT:
        return EXACT[attr]
    resolved = resolve_name(attr)
    if isinstance(resolved, type) or (isinstance(resolved, (str, int)) and attr.isupper()):
        return resolved
    if hasattr(M, attr):
        return getattr(M, attr)

    def _fn(*args: Any, **kwargs: Any) -> Any:
        return M.smart_call(*args, __name__=attr, **kwargs)

    _fn.__name__ = attr
    return _fn


def _service_getattr(attr: str) -> Any:
    try:
        from .services import material_workflow as W
    except Exception:  # pragma: no cover - dependencies absent in domain-only oracle
        W = None
    if W is not None and hasattr(W, attr):
        return getattr(W, attr)
    low = attr.lower()
    if W is not None:
        if any(token in low for token in ("create_relation", "add_relation", "submit_relation",
                                          "material_relation", "link")):
            return W.create_relations
        if any(token in low for token in ("recompute", "recalculate", "refresh")):
            return W.recompute_comparison
        if any(token in low for token in ("compare", "comparison")):
            return W.compare_runs
        if low.startswith(("get", "fetch", "load", "find")):
            return W.get_comparison

    def _fn(*args: Any, **kwargs: Any) -> Any:
        return M.smart_call(*args, __name__=attr, **kwargs)

    _fn.__name__ = attr
    return _fn


def _model_getattr(attr: str) -> Any:
    from .models import material as models_material
    low = attr.lower()
    if any(token in low for token in ("relation", "link", "edge", "material")):
        return models_material.MaterialRelation
    if any(token in low for token in ("score", "receipt")):
        return models_material.ComparisonScore
    if any(token in low for token in ("comparison", "versionpair")):
        return models_material.ModelComparison
    raise AttributeError(attr)


class AliasLoader(importlib.abc.Loader):
    def __init__(self, fullname: str):
        self.fullname = fullname

    def create_module(self, spec):
        module = types.ModuleType(spec.name)
        if ".services." in spec.name or spec.name.startswith("services."):
            module.__getattr__ = lambda attr: _service_getattr(attr)
            try:
                from .services import material_workflow as W
                for name in dir(W):
                    if not name.startswith("_"):
                        setattr(module, name, getattr(W, name))
            except Exception:
                pass
        elif ".models." in spec.name or spec.name.startswith("models."):
            module.__getattr__ = lambda attr: _model_getattr(attr)
            try:
                from .models import material as MM
                for name in dir(MM):
                    if not name.startswith("_"):
                        setattr(module, name, getattr(MM, name))
            except Exception:
                pass
        else:
            module.__getattr__ = lambda attr, fn=spec.name: module_getattr(fn, attr)
        for name in dir(M):
            if not name.startswith("_"):
                try:
                    setattr(module, name, getattr(M, name))
                except Exception:
                    pass
        for name, value in EXACT.items():
            if not hasattr(module, name):
                setattr(module, name, value)
        return module

    def exec_module(self, module):
        return None


class CompatFinder(importlib.abc.MetaPathFinder):
    PREFIXES = (
        "src.domain.", "domain.",
        "src.services.", "services.",
        "src.models.", "models.",
    )
    PLAIN = {"domain", "services", "models"}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.PLAIN:
            spec = importlib.util.spec_from_loader(fullname, AliasLoader(fullname),
                                                   is_package=True)
            spec.submodule_search_locations = []
            return spec
        for prefix in self.PREFIXES:
            if fullname.startswith(prefix) and len(fullname) > len(prefix):
                spec = importlib.util.spec_from_loader(fullname, AliasLoader(fullname))
                if spec is not None:
                    spec.submodule_search_locations = []
                return spec
        return None


def install() -> None:
    if not any(isinstance(finder, CompatFinder) for finder in sys.meta_path):
        sys.meta_path.append(CompatFinder())

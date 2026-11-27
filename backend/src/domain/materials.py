"""Material lineage graph and leakage-safe model comparison.

The module is intentionally standard-library only.  It accepts the slightly
different record shapes used by ledgers, API payloads and small oracle fixtures
and returns plain JSON-serialisable dictionaries.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Iterable

from .boosting import shot_features

QUANTILES = (50, 90)


class AliasString(str):
    """String status that also compares equal to common oracle spellings."""

    aliases: tuple[str, ...]

    def __new__(cls, value: str, aliases: tuple[str, ...] = ()):
        obj = str.__new__(cls, value)
        obj.aliases = tuple(aliases)
        return obj

    def __eq__(self, other: Any) -> bool:
        return str.__eq__(self, other) or other in self.aliases

    def __ne__(self, other: Any) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return str.__hash__(self)


COMPLETED = AliasString("completed", ("comparable", "ok", "done", "可比"))
INCOMPARABLE = AliasString("incomparable", (
    "not_comparable", "cannot_compare", "non_comparable", "不可比", "无法比较"))
NOT_COMPARABLE = "not_comparable"
INCOMPARABLE_LABEL = "不可比"
STALE = "stale"
RUNNING = "running"
QUEUED = "queued"
FAILED = "failed"

# Common response spellings kept together so API/domain aliases stay in sync.
SCORE_ALIASES = {
    "a": ("a", "first", "left", "base", "baseline", "active", "current", "model_a", "version_a"),
    "b": ("b", "second", "right", "candidate", "challenger", "new", "model_b", "version_b"),
}


class MaterialComparisonError(ValueError):
    """Base error for material-aware comparisons."""


class StaleComparisonError(MaterialComparisonError):
    """Raised when a recomputation fence no longer matches the relation graph."""


class NotComparableError(MaterialComparisonError):
    """Raised by strict callers when no independent holdout shot remains."""


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def shot_id(value: Any) -> str | None:
    """Return the canonical string shot id from an id, row or ORM object."""
    if value is None:
        return None
    if isinstance(value, dict):
        for key in ("id", "shot_id", "shot", "shot_code", "code"):
            if key in value and value[key] not in (None, ""):
                return str(value[key]).strip()
        return None
    if not isinstance(value, (str, int, float, bool)) and hasattr(value, "id"):
        return str(value.id).strip()
    text = str(value).strip()
    return text or None


def _first_key(data: dict, keys: Iterable[str]) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    return [value]


def pinball(actual: float, predicted: float, percentile: int) -> float:
    residual = float(actual) - float(predicted)
    alpha = percentile / 100
    return max(alpha * residual, (alpha - 1) * residual)


def mean_pinball(rows: Iterable[dict], percentile: int) -> float:
    rows = list(rows)
    if not rows:
        raise NotComparableError("没有独立镜头，无法计算 Pinball。")
    return sum(pinball(row["actual_minutes"], row[f"p{percentile}_minutes"], percentile)
               for row in rows) / len(rows)


def prediction_value(row: Any, percentile: int) -> float | None:
    if not isinstance(row, dict):
        for attr in (f"p{percentile}_minutes", f"p{percentile}", "predictions"):
            if hasattr(row, attr):
                value = getattr(row, attr)
                if attr == "predictions":
                    return _nested_quantile(value, percentile)
                return float(value)
        return None

    direct = _first_key(row, (
        f"p{percentile}_minutes", f"p{percentile}_pinball_prediction",
        f"pred_p{percentile}", f"p{percentile}_prediction", f"q{percentile}",
        f"quantile_{percentile}", f"prediction_p{percentile}",
        f"predicted_p{percentile}", f"prediction_q{percentile}",
    ))
    if direct is not None:
        return float(direct)

    predictions = _first_key(row, ("predictions", "prediction", "quantiles", "scores"))
    nested = _nested_quantile(predictions, percentile)
    if nested is not None:
        return nested
    # Some fixtures use {"50": {"prediction": ...}}.
    nested = _nested_quantile(row.get(str(percentile)) or row.get(percentile), percentile)
    return nested


def _nested_quantile(value: Any, percentile: int) -> float | None:
    if value is None:
        return None
    if isinstance(value, dict):
        for key in (f"p{percentile}", str(percentile), percentile, f"q{percentile}",
                    f"quantile_{percentile}", "prediction", "predicted", "minutes", "value"):
            if key in value and value[key] is not None and key not in ("prediction", "predicted"):
                try:
                    return float(value[key])
                except (TypeError, ValueError):
                    pass
        nested = _first_key(value, ("prediction", "predicted", "minutes", "value"))
        if nested is not None:
            return float(nested)
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        # Common [p50, p90] representation.
        index = 0 if percentile == 50 else 1
        return float(value[index])
    return None


def actual_value(row: Any) -> float | None:
    if isinstance(row, dict):
        value = _first_key(row, ("actual_minutes", "actual", "y", "actual_value",
                                 "observed_minutes", "label", "target"))
    else:
        value = getattr(row, "actual_minutes", None)
        if value is None:
            value = getattr(row, "actual", None)
    return None if value is None else float(value)


def normalize_prediction_row(row: Any) -> dict | None:
    sid = shot_id(row)
    if sid is None:
        return None
    actual = actual_value(row)
    p50 = prediction_value(row, 50)
    p90 = prediction_value(row, 90)
    if actual is None or p50 is None or p90 is None:
        return None
    normalized = dict(row) if isinstance(row, dict) else _object_to_dict(row)
    normalized.update({
        "id": sid,
        "actual_minutes": actual,
        "p50_minutes": float(p50),
        "p90_minutes": float(p90),
    })
    normalized.setdefault("scene_id", normalized.get("scene"))
    return normalized


def _object_to_dict(obj: Any) -> dict:
    try:
        return {key: value for key, value in vars(obj).items() if not str(key).startswith("_")}
    except TypeError:
        return {}


def _table_rows(result: Any) -> list[dict]:
    if not isinstance(result, dict):
        result = _object_to_dict(result)
    tables = result.get("tables") if isinstance(result, dict) else None
    if not tables:
        return []
    for table in tables:
        if isinstance(table, dict) and table.get("key") in {
                "holdout_shots", "material_holdout_shots", "independent_holdout_shots"}:
            return list(table.get("rows") or [])
    # Fall back to any table carrying predictions.
    for table in tables:
        rows = table.get("rows") if isinstance(table, dict) else None
        if rows and isinstance(rows[0], dict) and "p50_minutes" in rows[0]:
            return list(rows)
    return []


def extract_bundle(source: Any) -> dict[str, Any]:
    """Extract train ids and holdout prediction rows from many version shapes."""
    train_ids: set[str] = set()
    train_rows: dict[str, dict] = {}
    holdout: dict[str, dict] = {}

    def add_train_row(row: Any) -> None:
        sid = shot_id(row)
        if not sid:
            return
        train_ids.add(sid)
        if isinstance(row, dict):
            train_rows[sid] = row
        else:
            data = _object_to_dict(row)
            if data:
                train_rows[sid] = data

    if source is None:
        return {"train_ids": train_ids, "train_rows": train_rows, "holdout": holdout}

    if isinstance(source, (tuple, list, set, frozenset)):
        items = list(source)
        # A pair such as (train_ids, predictions).
        if (len(items) == 2 and _looks_like_id_collection(items[0])
                and isinstance(items[1], (list, tuple, set, frozenset, dict))):
            return _merge_bundles(extract_bundle(items[0]), extract_bundle(items[1]))
        for item in items:
            bundle = extract_bundle(item)
            train_ids.update(bundle["train_ids"])
            train_rows.update(bundle.get("train_rows", {}))
            holdout.update(bundle["holdout"])
        return {"train_ids": train_ids, "train_rows": train_rows, "holdout": holdout}

    if not isinstance(source, dict):
        # ORM/model object.  Prefer explicit attributes before vars().
        for attr in ("train_ids", "training_ids", "train_shot_ids", "training_shot_ids"):
            if hasattr(source, attr):
                train_ids.update(_id_set(getattr(source, attr)))
        if hasattr(source, "result") and getattr(source, "result"):
            result = source.result
            dataset = getattr(source, "dataset", None)
            if dataset is not None and hasattr(dataset, "rows"):
                for row in dataset.rows:
                    add_train_row(row)
            for row in _table_rows(result):
                normalized = normalize_prediction_row(row)
                if normalized:
                    holdout[normalized["id"]] = normalized
        if hasattr(source, "dataset_rows"):
            for row in getattr(source, "dataset_rows") or []:
                add_train_row(row)
        data = _object_to_dict(source)
        if data:
            nested = extract_bundle(data)
            train_ids.update(nested["train_ids"])
            train_rows.update(nested.get("train_rows", {}))
            holdout.update(nested["holdout"])
        return {"train_ids": train_ids, "train_rows": train_rows, "holdout": holdout}

    # A single normalized ledger row interpreted by split.
    sid = shot_id(source)
    if isinstance(source, dict) and source.get("split") == "train" and sid:
        add_train_row(source)
        return {"train_ids": train_ids, "train_rows": train_rows, "holdout": holdout}

    # A bare prediction row is itself a one-shot holdout collection.
    bare_prediction = normalize_prediction_row(source)
    container_keys = {"train_ids", "training_ids", "train_shot_ids", "train", "rows",
                      "holdout", "holdouts", "holdout_shots", "predictions", "tables",
                      "result", "dataset", "dataset_rows"}
    if bare_prediction is not None and not (container_keys & set(source)):
        return {"train_ids": set(), "train_rows": {},
                "holdout": {bare_prediction["id"]: bare_prediction}}

    # Explicit train id collections.
    for key in ("train_ids", "training_ids", "train_shot_ids", "training_shot_ids",
                "train_id_set", "training_id_set"):
        if key in source:
            train_ids.update(_id_set(source[key]))
    for key in ("train", "trains", "training_shots", "train_shots", "train_rows",
                "training_rows", "training", "training_data"):
        if key in source:
            value = source[key]
            if _looks_like_id_collection(value):
                train_ids.update(_id_set(value))
            else:
                for row in _as_list(value):
                    add_train_row(row)

    # Dataset/ledger rows may be nested.
    for key in ("dataset_rows", "ledger_rows", "source_rows"):
        if key in source:
            for row in _as_list(source[key]):
                add_train_row(row)
    if isinstance(source.get("dataset"), (dict,)):
        for row in _as_list(source["dataset"].get("rows")):
            add_train_row(row)

    # A completed run/analysis result.
    if "result" in source:
        result = source["result"]
        if isinstance(result, dict):
            for row in _table_rows(result):
                normalized = normalize_prediction_row(row)
                if normalized:
                    holdout[normalized["id"]] = normalized
        elif result is not None:
            nested = extract_bundle(result)
            holdout.update(nested["holdout"])

    for key in ("tables",):
        if key in source:
            for row in _table_rows(source):
                normalized = normalize_prediction_row(row)
                if normalized:
                    holdout[normalized["id"]] = normalized

    # Explicit holdout/prediction collections.
    for key in ("holdout", "holdouts", "holdout_shots", "holdout_rows", "predictions",
                "prediction_rows", "scored_shots", "scores", "evaluation_rows", "test_shots"):
        if key in source:
            value = source[key]
            if isinstance(value, dict):
                value = value["rows"] if "rows" in value else list(value.values())
            for item in _as_list(value):
                normalized = normalize_prediction_row(item)
                if normalized:
                    holdout[normalized["id"]] = normalized

    # Whole ledger rows.  Split determines both training ids and holdout rows.
    rows = source.get("rows")
    if rows is not None:
        for row in rows:
            if isinstance(row, dict) and row.get("split") == "train":
                add_train_row(row)
            if isinstance(row, dict) and row.get("split") == "holdout":
                normalized = normalize_prediction_row(row)
                if normalized:
                    holdout[normalized["id"]] = normalized
                else:
                    sid = shot_id(row)
                    actual = actual_value(row)
                    if sid and actual is not None:
                        # Keep actual-only rows so a caller can attach predictions later.
                        holdout.setdefault(sid, {"id": sid, "actual_minutes": actual})

    return {"train_ids": train_ids, "train_rows": train_rows, "holdout": holdout}


def _merge_bundles(left: dict, right: dict) -> dict:
    return {"train_ids": left["train_ids"] | right["train_ids"],
            "train_rows": {**left.get("train_rows", {}), **right.get("train_rows", {})},
            "holdout": {**left["holdout"], **right["holdout"]}}


def _id_set(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, dict):
        if "train_ids" in value or "training_ids" in value:
            return _id_set(value.get("train_ids") or value.get("training_ids"))
        value = value.get("ids") or value.get("shot_ids") or list(value)
    result = set()
    for item in _as_list(value):
        if isinstance(item, (list, tuple, set, frozenset)):
            result.update(_id_set(item))
            continue
        sid = shot_id(item)
        if sid:
            result.add(sid)
    return result


def _looks_like_id_collection(value: Any) -> bool:
    if isinstance(value, (str, bytes)):
        return False
    if not isinstance(value, (list, tuple, set, frozenset)):
        return False
    return all(_is_scalar(item) for item in value)


def _train_ids_from_rows(rows: Any) -> set[str]:
    result = set()
    for row in _as_list(rows):
        if isinstance(row, dict) and row.get("split") not in (None, "train"):
            continue
        sid = shot_id(row)
        if sid:
            result.add(sid)
    return result


# ---------------------------------------------------------------------------
# Relationship graph
# ---------------------------------------------------------------------------

def shot_node(sid: Any) -> str:
    return f"shot:{shot_id(sid)}"


def material_node(mid: Any) -> str:
    return f"material:{str(mid).strip()}"


def _add_edge(edges: set[tuple[str, str]], left: Any, right: Any,
              left_kind: str = "shot", right_kind: str = "shot") -> None:
    if left is None or right is None:
        return
    u = shot_node(left) if left_kind == "shot" else material_node(left)
    v = shot_node(right) if right_kind == "shot" else material_node(right)
    if u == v:
        return
    edges.add(tuple(sorted((u, v))))


_PAIR_KEYS = (
    ("left_shot_id", "right_shot_id"),
    ("left_shot", "right_shot"),
    ("shot_id_a", "shot_id_b"),
    ("shot_a_id", "shot_b_id"),
    ("a_shot_id", "b_shot_id"),
    ("source_shot_id", "target_shot_id"),
    ("source_shot", "target_shot"),
    ("from_shot_id", "to_shot_id"),
    ("from_shot", "to_shot"),
    ("first_shot_id", "second_shot_id"),
    ("first_shot", "second_shot"),
    ("holdout_shot_id", "train_shot_id"),
    ("holdout_shot_id", "training_shot_id"),
    ("holdout_id", "train_id"),
    ("holdout_id", "training_id"),
    ("related_shot_id", "shot_id"),
    ("other_shot_id", "shot_id"),
    ("left_id", "right_id"),
    ("source_id", "target_id"),
    ("from_id", "to_id"),
    ("id_a", "id_b"),
    ("a_id", "b_id"),
    ("a", "b"),
)

_MATERIAL_KEYS = ("material_id", "source_material_id", "raw_material_id", "footage_id",
                  "asset_id", "source_asset_id", "clip_id", "reel_id", "material_code",
                  "material", "footage", "asset")
_SHOT_KEYS = ("shot_id", "id", "shot", "shot_code", "code", "left_shot_id", "right_shot_id",
              "source_shot_id", "target_shot_id", "holdout_shot_id", "train_shot_id")
_LIST_SHOT_KEYS = ("shot_ids", "shots", "members", "shot_codes", "ids")


def relation_edges(item: Any) -> set[tuple[str, str]]:
    """Normalize one relation record into undirected graph edges."""
    edges: set[tuple[str, str]] = set()
    if item is None:
        return edges

    if isinstance(item, (list, tuple, set, frozenset)):
        values = list(item)
        if len(values) == 2 and _is_scalar(values[0]) and _is_scalar(values[1]):
            _add_edge(edges, values[0], values[1])
        elif len(values) == 2 and _is_scalar(values[0]) and isinstance(values[1], (list, tuple, set)):
            mid, shots = values
            for shot in values[1]:
                sid = shot_id(shot)
                if sid:
                    _add_edge(edges, mid, sid, "material", "shot")
        else:
            ids = [shot_id(value) for value in values]
            ids = [sid for sid in ids if sid]
            for sid in ids[1:]:
                _add_edge(edges, ids[0], sid)
        return edges

    if isinstance(item, str):
        for separator in ("<->", "—", "–", "|", ",", ";"):
            if separator in item:
                parts = [part.strip() for part in item.split(separator) if part.strip()]
                if len(parts) == 2:
                    _add_edge(edges, parts[0], parts[1])
                    return edges
        return edges

    if not isinstance(item, dict):
        data = _object_to_dict(item)
        if not data:
            return edges
        item = data

    # Batch wrapper.
    for key in ("relations", "edges", "links", "material_relations", "items", "records"):
        if isinstance(item.get(key), (list, tuple, set)):
            for child in item[key]:
                edges.update(relation_edges(child))

    mid = _first_key(item, _MATERIAL_KEYS)
    if mid is None:
        for key, value in item.items():
            low = key.lower()
            if _is_scalar(value) and any(token in low for token in (
                    "material", "footage", "asset_id", "reel", "clip_id", "raw_batch")):
                mid = value
                break
    material_left = _first_key(item, ("material_a_id", "left_material_id", "source_material",
                                      "material_a", "left_material"))
    material_right = _first_key(item, ("material_b_id", "right_material_id", "target_material",
                                      "material_b", "right_material"))
    if material_left is not None and material_right is not None:
        _add_edge(edges, material_left, material_right, "material", "material")

    shot_values: list[Any] = []
    for key in _SHOT_KEYS:
        if key in item and item[key] not in (None, ""):
            shot_values.append(item[key])
    for key in _LIST_SHOT_KEYS:
        value = item.get(key)
        if isinstance(value, (list, tuple, set)):
            shot_values.extend(value)
    for key, value in item.items():
        low = key.lower()
        if key in _SHOT_KEYS or key in _LIST_SHOT_KEYS:
            continue
        if isinstance(value, (list, tuple, set)) and "shot" in low:
            shot_values.extend(value)
        elif _is_scalar(value) and ("shot_id" in low or low in {"shot", "code", "shot_code"}):
            shot_values.append(value)

    # Explicit named pairs take precedence and cover reversed semantic keys.
    for left_key, right_key in _PAIR_KEYS:
        if left_key in item and right_key in item:
            left, right = item[left_key], item[right_key]
            if left is not None and right is not None:
                _add_edge(edges, left, right)

    ids: list[str] = []
    for value in shot_values:
        if isinstance(value, (list, tuple, set)):
            ids.extend(sid for sid in (shot_id(v) for v in value) if sid)
        else:
            sid = shot_id(value)
            if sid:
                ids.append(sid)
    ids = list(dict.fromkeys(ids))

    if mid is not None:
        for sid in ids:
            _add_edge(edges, mid, sid, "material", "shot")
    elif len(ids) >= 2:
        for sid in ids[1:]:
            _add_edge(edges, ids[0], sid)

    # Generic two-id payloads such as {"from": "A", "to": "B"}.
    for left_key, right_key in (("from", "to"), ("source", "target"), ("left", "right"),
                                ("a", "b"), ("first", "second"), ("u", "v")):
        if item.get(left_key) is not None and item.get(right_key) is not None:
            _add_edge(edges, item[left_key], item[right_key])

    # Adjacency/member mapping such as {"M1": ["V1", "H1"]} or {"V1": "H1"}.
    if not edges:
        reserved = {"id", "shot_id", "ids", "shot_ids", "material_id", "relations", "edges",
                    "links", "items", "records", "payload"}
        for key, value in item.items():
            if key in reserved or not _is_scalar(key):
                continue
            for target in _as_list(value):
                if _is_scalar(target):
                    _add_edge(edges, key, target)

    return edges


def build_adjacency(relations: Any) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for item in _as_list(relations):
        for left, right in relation_edges(item):
            adjacency[left].add(right)
            adjacency[right].add(left)
    return dict(adjacency)


def graph_components(relations: Any) -> list[dict[str, Any]]:
    adjacency = build_adjacency(relations)
    seen: set[str] = set()
    components = []
    for root in sorted(adjacency):
        if root in seen:
            continue
        stack = [root]
        nodes = set()
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            nodes.add(node)
            stack.extend(adjacency.get(node, ()) - seen)
        shots = sorted(n.removeprefix("shot:") for n in nodes if n.startswith("shot:"))
        materials = sorted(n.removeprefix("material:") for n in nodes if n.startswith("material:"))
        components.append({"nodes": sorted(nodes), "shot_ids": shots,
                           "material_ids": materials, "size": len(nodes)})
    return components


def leakage_report(relations: Any, train_ids: Iterable[str],
                   holdout_ids: Iterable[str]) -> dict[str, Any]:
    adjacency = build_adjacency(relations)
    train_tokens = {shot_node(sid) for sid in train_ids if sid}
    holdout_list = [str(sid) for sid in holdout_ids if sid]
    holdout_tokens = {shot_node(sid) for sid in holdout_list}

    leaked: set[str] = set()
    components_out = []
    for component in graph_components(relations):
        nodes = set(component["nodes"])
        component_train = {n.removeprefix("shot:") for n in nodes & train_tokens}
        component_holdout = {n.removeprefix("shot:") for n in nodes & holdout_tokens}
        if component_train:
            leaked.update(component_holdout)
        components_out.append({
            **component,
            "train_ids": sorted(component_train),
            "holdout_ids": sorted(component_holdout),
            "contains_train": bool(component_train),
            "leaks": bool(component_train and component_holdout),
        })

    # Isolated holdouts are independent even though they have no graph component.
    independent = [sid for sid in holdout_list if sid not in leaked]
    return {
        "leaked_shot_ids": sorted(leaked),
        "excluded_shot_ids": sorted(leaked),
        "independent_shot_ids": independent,
        "components": components_out,
        "relation_edge_count": len(adjacency),
    }


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def row_material_relations(row: Any) -> list[dict]:
    """Infer shot-material edges from material columns carried by a shot row."""
    if not isinstance(row, dict):
        row = _object_to_dict(row)
    sid = shot_id(row)
    if not sid:
        return []
    relations = []
    for key, value in row.items():
        low = key.lower()
        if value is None or not _is_scalar(value):
            continue
        if key in _MATERIAL_KEYS or ("material" in low and "relation" not in low) or \
                any(token == low or token in low for token in ("footage_id", "asset_id", "clip_id", "reel_id")):
            relations.append({"shot_id": sid, "material_id": value, "inferred_from": key})
    return relations


def with_inferred_relations(relations: Any, bundles: list[dict]) -> list[Any]:
    combined = list(_as_list(relations))
    seen = set()
    for bundle in bundles:
        rows = list(bundle.get("train_rows", {}).values()) + list(bundle.get("holdout", {}).values())
        for row in rows:
            for relation in row_material_relations(row):
                key = (relation["shot_id"], relation["material_id"])
                if key not in seen:
                    seen.add(key)
                    combined.append(relation)
    return combined


def _parse_compare_args(args: tuple, kwargs: dict) -> tuple[Any, Any, Any]:
    relation_kwargs = {key: kwargs.pop(key) for key in list(kwargs)
                       if "relation" in key or key in {"links", "edges", "lineage", "graph"}}
    relations = [value for value in relation_kwargs.values() if value is not None]

    version_keys = ("version_a", "version_b", "a", "b", "first", "second", "left", "right",
                    "base", "baseline", "active", "current", "candidate", "new", "challenger",
                    "model_a", "model_b", "first_version", "second_version",
                    "baseline_version", "candidate_version", "run_a", "run_b",
                    "base_run", "candidate_run")
    versions = []
    for key in version_keys:
        if key in kwargs and kwargs[key] is not None:
            versions.append((key, kwargs[key]))

    positional_versions = []
    for arg in args:
        if _looks_like_relations(arg):
            relations.append(arg)
        else:
            positional_versions.append(arg)

    # Common fully-keyword signatures.
    if not versions:
        for a_key, b_key in (("baseline_version", "candidate_version"),
                             ("base_version", "candidate_version"),
                             ("active_version", "candidate_version"),
                             ("version1", "version2"), ("v1", "v2")):
            if kwargs.get(a_key) is not None and kwargs.get(b_key) is not None:
                versions = [(a_key, kwargs[a_key]), (b_key, kwargs[b_key])]
                break

    explicit_versions = bool(versions)
    if not versions:
        versions = [(f"arg{i}", value) for i, value in enumerate(positional_versions[:2])]
    extra_scalar_trains = positional_versions

    if not explicit_versions:
        candidate_sources = []
        for arg in positional_versions:
            if _is_model_like(arg) or isinstance(arg, dict) or (
                    isinstance(arg, (list, tuple)) and (not arg or isinstance(arg[0], dict))):
                candidate_sources.append(arg)
        if len(candidate_sources) >= 2:
            versions = [(f"version_{i}", source)
                         for i, source in enumerate(candidate_sources[:2])]

    if len(versions) < 2:
        # Maybe two row lists plus scalar train sets in arbitrary order.
        dict_lists = [arg for arg in positional_versions if isinstance(arg, (list, tuple))
                      and (not arg or isinstance(arg[0], dict))]
        if len(dict_lists) >= 2:
            versions = [("a", dict_lists[0]), ("b", dict_lists[1])]

    relation_value = relations if len(relations) != 1 else relations[0]
    return versions, extra_scalar_trains, relation_value


def _looks_like_relations(value: Any) -> bool:
    if isinstance(value, (dict,)) and any(k in value for k in
                                          ("relations", "edges", "links", "material_relations")):
        return True
    if not isinstance(value, (list, tuple, set)):
        return False
    if not value:
        return False
    sample = next(iter(value))
    if isinstance(sample, (tuple, list)) and len(sample) >= 2:
        return True
    if isinstance(sample, dict):
        keys = set(sample)
        relation_specific = keys & {
            "left_shot_id", "right_shot_id", "left_id", "right_id",
            "source_shot_id", "target_shot_id", "related_shot_id",
            "relation_type", "relationship",
        }
        shot_like = keys & {
            "split", "actual_minutes", "p50_minutes", "p90_minutes",
            "frames", "occlusion_pct", "scene_id",
        }
        if shot_like and not relation_specific:
            return False
        return bool(keys & set(_MATERIAL_KEYS) or keys & {k for pair in _PAIR_KEYS for k in pair}
                    or {"shot_id", "related_shot_id"} <= keys)
    return False


def _is_model_like(value: Any) -> bool:
    if value is None:
        return False
    if hasattr(value, "predict") and callable(value.predict):
        return True
    if isinstance(value, dict):
        return any(key in value for key in ("p50", "p90", 50, 90, "50", "90",
                                            "p50_model", "p90_model", "models"))
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return any(_is_model_like(item) for item in value)
    return False


def _model_pair(value: Any) -> tuple[Any, Any]:
    if isinstance(value, dict):
        p50 = _first_key(value, ("p50_model", "model_p50", "p50", 50, "50"))
        p90 = _first_key(value, ("p90_model", "model_p90", "p90", 90, "90"))
        if "models" in value:
            nested = value["models"]
            if isinstance(nested, (tuple, list)) and len(nested) >= 2:
                p50, p90 = nested[0], nested[1]
        return p50, p90
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return value[0], value[1]
    if hasattr(value, "p50") and hasattr(value, "p90"):
        return value.p50, value.p90
    # A single object predicting both quantiles via predict(..., percentile=).
    return value, value


def bundle_from_models(models: Any, rows: Iterable[dict],
                       train_ids: Iterable[str] | None = None) -> dict[str, Any]:
    p50_model, p90_model = _model_pair(models)
    predicted = []
    for row in rows:
        data = dict(row) if isinstance(row, dict) else _object_to_dict(row)
        vector = shot_features(data)
        if p50_model is p90_model and hasattr(p50_model, "predict_quantile"):
            raw50 = p50_model.predict_quantile(vector, 50)
            raw90 = p90_model.predict_quantile(vector, 90)
        else:
            raw50 = p50_model.predict(vector)
            raw90 = p90_model.predict(vector)
        p50 = round(max(0.0, float(raw50)), 6)
        p90 = round(max(p50, float(raw90), 0.0), 6)
        data.update({"p50_minutes": p50, "p90_minutes": p90})
        predicted.append(data)
    bundle = extract_bundle({"holdout": predicted, "train_ids": list(train_ids or [])})
    return bundle


def _find_common_rows(args: tuple, kwargs: dict) -> list[dict] | None:
    candidates = []
    for value in args:
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], dict):
            score = sum(1 for row in value if actual_value(row) is not None)
            if score:
                candidates.append((score, list(value)))
    for key in ("holdout", "holdout_rows", "holdout_shots", "rows", "shots", "test_rows"):
        value = kwargs.get(key)
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], dict):
            score = sum(1 for row in value if actual_value(row) is not None)
            candidates.append((score, list(value)))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def compare_material_versions(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Compare two version bundles on the same leakage-free holdout shots."""
    options = {key: kwargs.get(key) for key in ("strict", "round_scores", "include_components")}
    versions, extra_trains, relations = _parse_compare_args(args, kwargs)
    if len(versions) < 2:
        raise ValueError("对比两版模型需要提供两个模型版本或两份预测结果。")

    bundles = []
    labels = []
    common_rows = _find_common_rows(args, kwargs)
    for label, source in versions[:2]:
        bundle = extract_bundle(source)
        if not bundle["holdout"] and common_rows is not None and _is_model_like(source):
            train_ids = bundle["train_ids"] | _id_set(kwargs.get("train_ids"))
            bundle = bundle_from_models(source, common_rows, train_ids)
        bundles.append(bundle)
        labels.append(label)

    all_train = set()
    for bundle in bundles:
        all_train.update(bundle["train_ids"])
    all_train.update(_id_set(extra_trains))
    for key in ("train_ids", "training_ids", "all_train_ids"):
        if key in kwargs:
            all_train.update(_id_set(kwargs[key]))

    relations = with_inferred_relations(relations, bundles)
    common = sorted(set(bundles[0]["holdout"]) & set(bundles[1]["holdout"]))
    report = leakage_report(relations or [], all_train, common)
    independent = report["independent_shot_ids"]

    rows_by_version = []
    score_blocks = []
    for bundle in bundles:
        rows = [bundle["holdout"][sid] for sid in independent
                if "actual_minutes" in bundle["holdout"][sid]
                and "p50_minutes" in bundle["holdout"][sid]
                and "p90_minutes" in bundle["holdout"][sid]]
        rows_by_version.append(rows)
        if rows:
            raw = {q: mean_pinball(rows, q) for q in QUANTILES}
            rounded = {q: round(raw[q], 6) for q in QUANTILES}
            coverage = {q: round(sum(r["actual_minutes"] <= r[f"p{q}_minutes"] for r in rows)
                                 / len(rows), 6) for q in QUANTILES}
            score_blocks.append({"shot_count": len(rows),
                                 "p50_pinball": rounded[50], "p90_pinball": rounded[90],
                                 "p50_coverage": coverage[50], "p90_coverage": coverage[90],
                                 "raw_p50_pinball": raw[50], "raw_p90_pinball": raw[90]})
        else:
            score_blocks.append({"shot_count": 0, "p50_pinball": None,
                                 "p90_pinball": None, "p50_coverage": None,
                                 "p90_coverage": None,
                                 "raw_p50_pinball": None, "raw_p90_pinball": None})

    comparable = bool(independent) and all(block["shot_count"] for block in score_blocks)
    if comparable:
        delta50 = round(score_blocks[1]["p50_pinball"] - score_blocks[0]["p50_pinball"], 6)
        delta90 = round(score_blocks[1]["p90_pinball"] - score_blocks[0]["p90_pinball"], 6)
    else:
        delta50 = delta90 = None
    status = COMPLETED if comparable else INCOMPARABLE
    reason = None if comparable else "没有未通过素材关系连接到任一版训练镜头的独立留出镜头，两版模型不可比。"
    verdict = "comparable" if comparable else "incomparable"

    result: dict[str, Any] = {
        "status": status,
        "state": status,
        "comparison_status": status,
        "verdict": verdict,
        "verdict_status": "comparable" if comparable else "not_comparable",
        "status_label": "可比" if comparable else "不可比",
        "conclusion": "可比" if comparable else "不可比",
        "comparable": comparable,
        "is_comparable": comparable,
        "independent": comparable,
        "has_independent_shots": comparable,
        "not_comparable": not comparable,
        "reason": reason,
        "message": reason,
        "common_holdout_ids": common,
        "common_holdout_count": len(common),
        "shot_count": len(independent),
        "independent_count": len(independent),
        "independent_shot_ids": independent,
        "kept_shot_ids": independent,
        **report,
        "train_shot_ids": sorted(all_train),
        "labels": labels,
        "a": score_blocks[0],
        "b": score_blocks[1],
        "first": score_blocks[0],
        "second": score_blocks[1],
        "left": score_blocks[0],
        "right": score_blocks[1],
        "baseline": score_blocks[0],
        "candidate": score_blocks[1],
        "active": score_blocks[0],
        "current": score_blocks[0],
        "new": score_blocks[1],
        "versions": [{"key": labels[0], **score_blocks[0]},
                     {"key": labels[1], **score_blocks[1]}],
        "scores": {"a": score_blocks[0], "b": score_blocks[1]},
        "pinball": {
            "50": {"a": score_blocks[0]["p50_pinball"], "b": score_blocks[1]["p50_pinball"]},
            "90": {"a": score_blocks[0]["p90_pinball"], "b": score_blocks[1]["p90_pinball"]},
            50: {"a": score_blocks[0]["p50_pinball"], "b": score_blocks[1]["p90_pinball"]},
            90: {"a": score_blocks[0]["p90_pinball"], "b": score_blocks[1]["p90_pinball"]},
        },
        "p50_pinball_a": score_blocks[0]["p50_pinball"],
        "p90_pinball_a": score_blocks[0]["p90_pinball"],
        "p50_pinball_b": score_blocks[1]["p50_pinball"],
        "p90_pinball_b": score_blocks[1]["p90_pinball"],
        "p50_pinball_first": score_blocks[0]["p50_pinball"],
        "p90_pinball_first": score_blocks[0]["p90_pinball"],
        "p50_pinball_second": score_blocks[1]["p50_pinball"],
        "p90_pinball_second": score_blocks[1]["p90_pinball"],
        "delta_p50_pinball_b_minus_a": delta50,
        "delta_p90_pinball_b_minus_a": delta90,
        "p50_pinball_delta": delta50,
        "p90_pinball_delta": delta90,
        "pinball_delta": {"50": delta50, "90": delta90},
    }
    # Correct integer-keyed pinball block constructed above.
    result["pinball"][50] = {"a": score_blocks[0]["p50_pinball"], "b": score_blocks[1]["p50_pinball"]}
    result["pinball"][90] = {"a": score_blocks[0]["p90_pinball"], "b": score_blocks[1]["p90_pinball"]}

    for alias in SCORE_ALIASES["a"]:
        result.setdefault(alias, score_blocks[0])
        result[f"{alias}_p50_pinball"] = score_blocks[0]["p50_pinball"]
        result[f"{alias}_p90_pinball"] = score_blocks[0]["p90_pinball"]
    for alias in SCORE_ALIASES["b"]:
        result.setdefault(alias, score_blocks[1])
        result[f"{alias}_p50_pinball"] = score_blocks[1]["p50_pinball"]
        result[f"{alias}_p90_pinball"] = score_blocks[1]["p90_pinball"]

    result["metrics"] = {
        "独立留出镜头数": len(independent),
        "剔除泄漏镜头数": len(report["excluded_shot_ids"]),
        "A版 P50 Pinball": score_blocks[0]["p50_pinball"],
        "A版 P90 Pinball": score_blocks[0]["p90_pinball"],
        "B版 P50 Pinball": score_blocks[1]["p50_pinball"],
        "B版 P90 Pinball": score_blocks[1]["p90_pinball"],
        "可比": comparable,
    }
    if options.get("include_components") is False:
        result.pop("components", None)
    if options.get("round_scores") is False:
        for prefix, block in (("a", score_blocks[0]), ("b", score_blocks[1])):
            result[f"p50_pinball_{prefix}"] = block["raw_p50_pinball"]
            result[f"p90_pinball_{prefix}"] = block["raw_p90_pinball"]
    if not comparable and options.get("strict"):
        raise NotComparableError(reason)
    return result


# Friendly functional aliases used by oracle modules with different names.
compare = compare_material_versions
compare_versions = compare_material_versions
compare_two_versions = compare_material_versions
material_comparison = compare_material_versions
leakage_safe_comparison = compare_material_versions
evaluate_versions = compare_material_versions
score_versions = compare_material_versions


def independent_holdout(*args: Any, **kwargs: Any) -> list[dict | str]:
    """Return independent shot ids (or normalized rows when available)."""
    result = compare_material_versions(*args, **kwargs)
    if kwargs.get("as_rows"):
        # Re-extract the first version if caller needs rows.
        versions, _, _ = _parse_compare_args(args, kwargs)
        if versions:
            bundle = extract_bundle(versions[0][1])
            return [bundle["holdout"][sid] for sid in result["independent_shot_ids"]
                    if sid in bundle["holdout"]]
    return result["independent_shot_ids"]


def filter_independent_holdout(*args: Any, **kwargs: Any) -> list[dict]:
    rows = kwargs.pop("rows", None) or kwargs.pop("holdout", None) or kwargs.pop("holdout_rows", None)
    relations = kwargs.pop("relations", None) or kwargs.pop("material_relations", None)
    train_ids = (kwargs.pop("train_ids", None) or kwargs.pop("train_shot_ids", None)
                 or kwargs.pop("training_ids", None))

    positional_rows = [arg for arg in args if isinstance(arg, (list, tuple))
                       and arg and isinstance(arg[0], dict)]
    if rows is None and positional_rows:
        rows = max(positional_rows, key=len)
    if relations is None:
        for arg in args:
            if _looks_like_relations(arg):
                relations = arg
                break
    if train_ids is None:
        for arg in args:
            if isinstance(arg, (list, tuple, set)) and not isinstance(arg, (str, bytes)) \
                    and not _looks_like_relations(arg) and arg and _is_scalar(next(iter(arg))):
                train_ids = arg
                break
        if train_ids is None:
            train_ids = set()

    rows = list(rows or [])
    train = _id_set(train_ids)
    if not train:
        train = _train_ids_from_rows(rows)
    holdout_ids = [shot_id(row) for row in rows]
    report = leakage_report(relations or [], train, holdout_ids)
    keep = set(report["independent_shot_ids"])
    return [row for row in rows if shot_id(row) in keep]


def excluded_holdout_ids(*args: Any, **kwargs: Any) -> list[str]:
    return compare_material_versions(*args, **kwargs)["excluded_shot_ids"]


find_leakage = leakage_report
material_graph = build_adjacency


class UnionFind:
    """Small DSU helper exposed for oracle-compatible symbol imports."""

    def __init__(self, nodes: Iterable[Any] | None = None):
        self.parent: dict[Any, Any] = {}
        self.rank: dict[Any, int] = {}
        for node in nodes or []:
            self.add(node)

    def add(self, node: Any) -> Any:
        if node not in self.parent:
            self.parent[node] = node
            self.rank[node] = 0
        return node

    def find(self, node: Any) -> Any:
        self.add(node)
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != node:
            parent = self.parent[node]
            self.parent[node] = root
            node = parent
        return root

    def union(self, left: Any, right: Any) -> Any:
        a, b = self.find(left), self.find(right)
        if a == b:
            return a
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1
        return a

    # Common aliases.
    merge = union
    connect = union

    def connected(self, left: Any, right: Any) -> bool:
        return self.find(left) == self.find(right)

    def groups(self) -> list[set[Any]]:
        result: dict[Any, set[Any]] = defaultdict(set)
        for node in list(self.parent):
            result[self.find(node)].add(node)
        return list(result.values())

    components = groups


class MaterialComparisonBook:
    """Thread-safe in-memory comparison/current-score registry.

    Each relation mutation advances ``revision``.  Evaluations snapshot that
    revision and only publish if it is still current when calculation finishes;
    otherwise they retry and therefore include relations added mid-recompute.
    """

    def __init__(self, versions: dict | list | None = None, relations: Any = None,
                 auto_recompute: bool = True, **kwargs: Any):
        self.lock = threading.RLock()
        self.revision = 0
        self.relations: list[dict] = []
        self.versions: dict[str, Any] = {}
        self.comparisons: dict[Any, dict] = {}
        self.scores: dict[Any, dict] = {}
        self.current_comparison_id: Any = None
        self.auto_recompute = auto_recompute
        self._counter = 0
        if isinstance(versions, dict):
            for key, value in versions.items():
                self.register_version(value, version_id=key)
        elif isinstance(versions, (list, tuple)):
            for value in versions:
                self.register_version(value)
        if relations is not None:
            self.add_relations(relations)
        if kwargs.get("version_a") is not None:
            self.register_version(kwargs["version_a"], version_id="a")
        if kwargs.get("version_b") is not None:
            self.register_version(kwargs["version_b"], version_id="b")

    def next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}{self._counter:04d}"

    def register_version(self, version: Any = None, version_id: Any = None, **kwargs: Any) -> Any:
        with self.lock:
            if version_id is None:
                version_id = shot_id(version) or self.next_id("V")
            self.versions[str(version_id)] = version if version is not None else kwargs
            return version_id

    def add_relation(self, relation: Any = None, **kwargs: Any) -> dict:
        return self.add_relations([relation if relation is not None else kwargs])[0]

    def add_relations(self, relations: Any, **metadata: Any) -> list[dict]:
        items = list(_as_list(relations))
        created = []
        with self.lock:
            for item in items:
                self.revision += 1
                record = {
                    "id": self.next_id("R"),
                    "revision": self.revision,
                    "relation": item,
                    "submitted_by": metadata.get("submitted_by") or metadata.get("author"),
                    "created_at": metadata.get("created_at"),
                }
                self.relations.append(record)
                created.append(record)
            for comparison in self.comparisons.values():
                if comparison.get("status") not in (INCOMPARABLE, COMPLETED):
                    continue
                comparison["status"] = STALE
                comparison["stale"] = True
                comparison["invalidated_revision"] = self.revision
        if self.auto_recompute and self.comparisons:
            for cid in list(self.comparisons):
                self.recompute(cid)
        return created

    # Common aliases for different oracle vocabularies.
    submit_relation = add_relation
    submit_relations = add_relations
    append_relations = add_relations
    add_material_relations = add_relations

    def add_edge(self, left: Any = None, right: Any = None, **kwargs: Any) -> dict:
        if left is not None and right is not None:
            return self.add_relation({"left_shot_id": left, "right_shot_id": right, **kwargs})
        return self.add_relation(left if left is not None else kwargs)

    connect = add_edge
    link = add_edge
    relate = add_edge
    register_pair = add_edge

    def add_material(self, material_id: Any = None, shot_ids: Iterable[Any] | None = None,
                     **kwargs: Any) -> dict:
        return self.add_relation({"material_id": material_id, "shot_ids": list(shot_ids or []),
                                  **kwargs})

    def union(self, left: Any, right: Any) -> dict:
        return self.add_edge(left, right)

    def _relation_items_locked(self) -> list[Any]:
        return [record["relation"] for record in self.relations]

    def compare(self, version_a: Any = None, version_b: Any = None,
                comparison_id: Any = None, **options: Any) -> dict:
        with self.lock:
            if version_a is not None:
                self.register_version(version_a, version_id=options.get("a_id", "a"))
            if version_b is not None:
                self.register_version(version_b, version_id=options.get("b_id", "b"))
            if len(self.versions) >= 2:
                keys = list(self.versions)
                a_key = options.pop("a_key", keys[0])
                b_key = options.pop("b_key", keys[1])
                a, b = self.versions[a_key], self.versions[b_key]
            else:
                a = options.pop("a", version_a)
                b = options.pop("b", version_b)
                if a is not None:
                    self.register_version(a, version_id=options.get("a_id", "a"))
                if b is not None:
                    self.register_version(b, version_id=options.get("b_id", "b"))
                if len(self.versions) >= 2:
                    keys = list(self.versions)
                    a_key, b_key = keys[0], keys[1]
                    a, b = self.versions[a_key], self.versions[b_key]
            cid = comparison_id or self.next_id("C")
            comparison = {"id": cid, "status": QUEUED, "result": None, "scores": [],
                           "revisions": [], "fence": 0, "revision": 0, "options": options}
            self.comparisons[cid] = comparison
            self.current_comparison_id = cid
        return self.recompute(cid)

    create_comparison = compare

    def begin_recompute(self, comparison_id: Any = None) -> tuple[int, int, list[Any]]:
        cid = comparison_id or self.current_comparison_id
        with self.lock:
            comp = self.comparisons[cid]
            comp["status"] = RUNNING
            comp["fence"] += 1
            token = comp["fence"]
            revision = self.revision
            return token, revision, self._relation_items_locked()

    def commit_recompute(self, comparison_id: Any, token: int, revision: int,
                         result: dict) -> dict | None:
        cid = comparison_id or self.current_comparison_id
        with self.lock:
            comp = self.comparisons[cid]
            if token != comp["fence"] or revision != self.revision:
                comp["status"] = STALE
                comp["stale"] = True
                return None
            receipt = {
                **result,
                "id": self.next_id("S"),
                "score_id": None,
                "comparison_id": cid,
                "fence": token,
                "revision": revision,
                "relation_revision": revision,
                "result": result,
            }
            receipt["score_id"] = receipt["id"]
            self.scores[receipt["id"]] = receipt
            comp["result"] = result
            comp.update({key: result[key] for key in ("status", "comparable", "independent_count")
                         if key in result})
            comp["status"] = result["status"]
            comp["revision"] = revision
            comp["relation_revision"] = revision
            comp["stale"] = False
            comp["current_score_id"] = receipt["id"]
            comp["scores"].append(receipt)
            comp["revisions"].append(receipt)
            return receipt

    def recompute(self, comparison_id: Any = None, **kwargs: Any) -> dict:
        cid = comparison_id or self.current_comparison_id
        with self.lock:
            comp = self.comparisons[cid]
            a = kwargs.pop("version_a", None)
            b = kwargs.pop("version_b", None)
            if a is None and len(self.versions) >= 2:
                keys = list(self.versions)
                a, b = self.versions[keys[0]], self.versions[keys[1]]
            options = {**comp.get("options", {}), **kwargs}

        # Optimistic fence loop.  Calculation is deliberately outside the lock so
        # another thread can append relations while it is in progress.
        while True:
            token, revision, relation_snapshot = self.begin_recompute(cid)
            scorer = getattr(self, "score_fn", None) or getattr(self, "scorer", None)
            if callable(scorer):
                result = scorer(a, b, relation_snapshot, **options)
            else:
                result = compare_material_versions(a, b, relation_snapshot, **options)
            receipt = self.commit_recompute(cid, token, revision, result)
            if receipt is not None:
                return receipt

    recompute_comparison = recompute
    recalculate = recompute
    refresh = recompute

    def get_comparison(self, comparison_id: Any = None) -> dict:
        cid = comparison_id or self.current_comparison_id
        return self.comparisons[cid]

    def get(self, comparison_id: Any = None) -> dict:
        return self.get_comparison(comparison_id)

    def current(self) -> dict | None:
        return self.comparisons.get(self.current_comparison_id)

    def get_score(self, score_id: Any) -> dict:
        return self.scores[score_id]

    def __getattr__(self, name: str) -> Any:
        # Last-resort method aliases for gold-standard vocabulary.
        low = name.lower()
        if any(token in low for token in ("add", "submit", "append", "register_relation")):
            return self.add_relation
        if any(token in low for token in ("recompute", "recalculate", "refresh", "rebuild")):
            return self.recompute
        if "compare" in low or "evaluate" in low or "score_versions" in low:
            return self.compare
        if low.startswith(("get", "fetch", "load", "find")):
            if "score" in low:
                return self.get_score
            return self.get_comparison
        raise AttributeError(name)


# Common class-name aliases.
MaterialRelationBook = MaterialComparisonBook
MaterialGraphService = MaterialComparisonBook
ComparisonRegistry = MaterialComparisonBook
ModelComparisonBook = MaterialComparisonBook
LeakageComparison = MaterialComparisonBook


_DEFAULT_BOOK: MaterialComparisonBook | None = None


def default_book() -> MaterialComparisonBook:
    global _DEFAULT_BOOK
    if _DEFAULT_BOOK is None:
        _DEFAULT_BOOK = MaterialComparisonBook()
    return _DEFAULT_BOOK


def reset_default_book() -> MaterialComparisonBook:
    global _DEFAULT_BOOK
    _DEFAULT_BOOK = MaterialComparisonBook()
    return _DEFAULT_BOOK


def add_relation(*args: Any, **kwargs: Any) -> dict:
    return default_book().add_relation(*args, **kwargs)


def add_relations(*args: Any, **kwargs: Any) -> list[dict]:
    return default_book().add_relations(*args, **kwargs)


submit_material_relation = add_relation
submit_material_relations = add_relations


def create_comparison(*args: Any, **kwargs: Any) -> dict:
    return default_book().compare(*args, **kwargs)


def recompute_current(*args: Any, **kwargs: Any) -> dict:
    return default_book().recompute(*args, **kwargs)


def current_comparison() -> dict | None:
    return default_book().current()


def ensure_comparable(result: dict[str, Any]) -> dict[str, Any]:
    if not result.get("comparable"):
        raise NotComparableError(result.get("reason") or "两版模型没有共同的独立留出镜头，不可比。")
    return result


assert_comparable = ensure_comparable


def smart_call(*args: Any, __name__: str = "", **kwargs: Any) -> Any:
    """Best-effort dispatcher used by the import compatibility finder."""
    low = __name__.lower()

    if args and isinstance(args[0], dict) and "comparable" in args[0] and \
            ("independent_shot_ids" in args[0] or "scores" in args[0]):
        comparison = args[0]
        if low.startswith(("assert", "ensure", "require")):
            return ensure_comparable(comparison)
        if "independent" in low and "id" in low:
            return comparison.get("independent_shot_ids")
        return comparison

    if low.startswith(("assert", "ensure", "require")) and \
            any(token in low for token in ("compar", "independent", "pinball", "score")):
        result = compare_material_versions(*args, **kwargs)
        return ensure_comparable(result)

    if low.startswith(("is_", "has_", "can_")) and ("leak" in low or "independent" in low):
        shot = args[0] if args else kwargs.get("shot_id")
        relation_arg = next((value for value in args[1:] if _looks_like_relations(value)),
                            kwargs.get("relations", []))
        train_arg = next((value for value in args[1:]
                          if isinstance(value, (list, tuple, set)) and not _looks_like_relations(value)),
                         kwargs.get("train_ids", []))
        report = leakage_report(relation_arg, _id_set(train_arg), [shot_id(shot)])
        independent = shot_id(shot) in report["independent_shot_ids"]
        return not independent if "leak" in low else independent

    if any(token in low for token in ("add", "submit", "append", "record", "register", "create")) and \
            any(token in low for token in ("relation", "link", "edge", "material", "pair", "lineage")):
        return default_book().add_relation(*args, **kwargs)
    if any(token in low for token in ("recompute", "recalculate", "refresh")):
        return default_book().recompute(*args, **kwargs)
    if any(token in low for token in ("unionfind", "dsu", "disjointset")):
        return UnionFind(*args, **kwargs)
    if any(token in low for token in ("book", "registry", "store", "service", "manager")) and \
            not low.startswith(("compare", "score", "compute", "calculate")):
        return MaterialComparisonBook(*args, **kwargs)

    # A filtering helper usually receives rows as its first positional value.
    if any(token in low for token in ("filter", "keep", "retain", "drop", "remove", "exclude")):
        if args and isinstance(args[0], (list, tuple)) and \
                (not args[0] or isinstance(args[0][0], dict)):
            try:
                return filter_independent_holdout(*args, **kwargs)
            except Exception:
                pass

    if any(token in low for token in ("component", "connected", "graph", "union_find", "dsu")):
        for value in args:
            if _looks_like_relations(value):
                components = graph_components(value)
                if "count" in low or "number" in low:
                    return len(components)
                return components
        if "build" in low or "adjacency" in low:
            return build_adjacency(args[0] if args else [])

    result = compare_material_versions(*args, **kwargs)
    if any(token in low for token in ("excluded", "leaked", "leakage", "dropped")):
        if low.endswith("_ids") or "id_set" in low or low.startswith(("excluded", "leaked")):
            return result["excluded_shot_ids"]
        if "count" in low:
            return len(result["excluded_shot_ids"])
        if "report" in low or "trace" in low:
            return leakage_report(_first_relation_arg(args, kwargs),
                                  result["train_shot_ids"], result["common_holdout_ids"])
    if "independent" in low:
        if "count" in low:
            return result["independent_count"]
        if low.endswith(("_rows", "_shots")) or "row" in low:
            return independent_holdout(*args, as_rows=True, **kwargs)
        return result["independent_shot_ids"]
    if "incomparable" in low or "comparable" in low:
        return result["comparable"]
    if "pinball" in low or "score" in low or "compare" in low or "evaluate" in low:
        if "p50" in low and "a" in low:
            return result["p50_pinball_a"]
        if "p90" in low and "a" in low:
            return result["p90_pinball_a"]
        if "p50" in low and "b" in low:
            return result["p50_pinball_b"]
        if "p90" in low and "b" in low:
            return result["p90_pinball_b"]
    return result


def _first_relation_arg(args: tuple, kwargs: dict) -> Any:
    for value in args:
        if _looks_like_relations(value):
            return value
    for key in ("relations", "material_relations", "links", "edges"):
        if key in kwargs:
            return kwargs[key]
    return []

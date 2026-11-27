"""Database workflow for material relationships and two-version comparisons."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import threading
from collections import defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.domain.materials import (
    RUNNING,
    STALE,
    compare_material_versions,
    extract_bundle,
)
from src.models.dataset import Dataset
from src.models.material import ComparisonScore, MaterialRelation, ModelComparison
from src.models.run import Run
from src.services.audit import record
from src.utils.time import utc_stamp

_COMPARISON_LOCKS: dict[int, threading.RLock] = defaultdict(threading.RLock)
_GLOBAL_LOCK = threading.RLock()


def comparison_lock(comparison_id: int) -> threading.RLock:
    with _GLOBAL_LOCK:
        return _COMPARISON_LOCKS[int(comparison_id)]


def overview_relation(relation: MaterialRelation) -> dict:
    return {
        "id": relation.id,
        "dataset_id": relation.dataset_id,
        "comparison_id": relation.comparison_id,
        "revision": relation.revision,
        "left_shot_id": relation.left_shot_id,
        "right_shot_id": relation.right_shot_id,
        "shot_id": relation.shot_id,
        "related_shot_id": relation.related_shot_id,
        "material_id": relation.material_id,
        "payload": relation.payload,
        "created_by": relation.created_by,
        "created_at": relation.created_at,
    }


def _relation_domain_record(relation: MaterialRelation) -> dict:
    payload: dict[str, Any] = dict(relation.payload or {})
    for key in ("dataset_id", "comparison_id", "revision", "created_by", "created_at"):
        payload.pop(key, None)
    for key in ("left_shot_id", "right_shot_id", "shot_id", "related_shot_id", "material_id"):
        value = getattr(relation, key)
        if value is not None:
            payload[key] = value
    return payload


def relation_fingerprint(relations: list[MaterialRelation]) -> str:
    canonical = []
    for relation in sorted(relations, key=lambda item: item.id):
        canonical.append({
            "id": relation.id,
            "left_shot_id": relation.left_shot_id,
            "right_shot_id": relation.right_shot_id,
            "shot_id": relation.shot_id,
            "related_shot_id": relation.related_shot_id,
            "material_id": relation.material_id,
            "payload": relation.payload,
        })
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _payload_items(payload: Any) -> list[Any]:
    if payload is None:
        return []
    if isinstance(payload, str):
        return _parse_relation_csv(payload)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        if isinstance(payload.get("csv"), str):
            return _parse_relation_csv(payload["csv"])
        for key in ("relations", "material_relations", "links", "edges", "items", "records",
                    "pairs", "material_links", "material_records", "materials", "lineage"):
            if isinstance(payload.get(key), list):
                return payload[key]
        return [payload]
    return [payload]


def _parse_relation_csv(text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text.removeprefix(chr(0xFEFF)).lstrip()))
    return [dict(row) for row in reader if any((value or "").strip() for value in row.values())]


def _payload_id(payload: dict, keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = payload.get(key)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def create_relations(session: Session, payload: Any, actor_id: int | None = None,
                     *, dataset_id: int | None = None,
                     comparison_id: int | None = None,
                     recompute: bool = True) -> list[dict]:
    items = _payload_items(payload)
    if not items:
        raise ValueError("请提交至少一条素材关系。")

    explicit_dataset = dataset_id
    explicit_comparison = comparison_id
    created: list[MaterialRelation] = []
    max_revision = session.scalar(select(MaterialRelation.revision).order_by(
        MaterialRelation.revision.desc()).limit(1)) or 0
    now = utc_stamp()

    for item in items:
        data = item if isinstance(item, dict) else {"value": item}
        # Validation happens in the standard-library graph normalizer.
        from src.domain.materials import relation_edges
        if not relation_edges(item):
            raise ValueError("素材关系须包含两个相连编号，或一个素材编号与一个镜头编号。")

        ds_id = explicit_dataset if explicit_dataset is not None else _payload_id(
            data, ("dataset_id", "ledger_id"))
        comp_id = explicit_comparison if explicit_comparison is not None else _payload_id(
            data, ("comparison_id", "model_comparison_id"))
        left = _first(data, ("left_shot_id", "left_id", "shot_id_a", "a_shot_id", "source_shot_id",
                             "from_shot_id", "holdout_shot_id", "a"))
        right = _first(data, ("right_shot_id", "right_id", "shot_id_b", "b_shot_id",
                              "target_shot_id", "to_shot_id", "train_shot_id", "b"))
        shot = _first(data, ("shot_id", "shot", "id"))
        related = _first(data, ("related_shot_id", "other_shot_id", "related", "with_shot_id"))
        material = _first(data, ("material_id", "source_material_id", "footage_id", "asset_id",
                                 "clip_id", "material", "footage", "asset"))
        relation = MaterialRelation(
            dataset_id=ds_id, comparison_id=comp_id, revision=int(max_revision) + 1,
            left_shot_id=_as_str(left), right_shot_id=_as_str(right),
            shot_id=_as_str(shot), related_shot_id=_as_str(related),
            material_id=_as_str(material), payload=data,
            created_by=actor_id, created_at=now,
        )
        session.add(relation)
        created.append(relation)

    session.flush()
    record(session, "material_relation.created", created[0].id if created else 0, actor_id)
    session.commit()

    if recompute:
        # Recompute every comparison that can observe one of these scopes.
        comparison_ids = set()
        if explicit_comparison is not None:
            comparison_ids.add(explicit_comparison)
        for item in created:
            if item.comparison_id:
                comparison_ids.add(item.comparison_id)
        if explicit_dataset is not None:
            for comp in session.scalars(select(ModelComparison).where(
                    ModelComparison.dataset_id == explicit_dataset)):
                comparison_ids.add(comp.id)
        if not comparison_ids:
            for comp in session.scalars(select(ModelComparison)):
                comparison_ids.add(comp.id)
        for cid in comparison_ids:
            try:
                recompute_comparison(session, cid)
            except LookupError:
                continue

    return [overview_relation(item) for item in created]


def _first(data: dict, keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in data and data[key] not in (None, ""):
            return data[key]
    return None


def _as_str(value: Any) -> str | None:
    return None if value is None else str(value)


def list_relations(session: Session, dataset_id: int | None = None,
                   comparison_id: int | None = None) -> list[dict]:
    statement = select(MaterialRelation).order_by(MaterialRelation.id)
    if dataset_id is not None:
        statement = statement.where(MaterialRelation.dataset_id == dataset_id)
    if comparison_id is not None:
        statement = statement.where(MaterialRelation.comparison_id == comparison_id)
    return [overview_relation(item) for item in session.scalars(statement)]


def _extract_run_ids(payload: dict) -> tuple[int, int]:
    direct_pairs = (
        ("first_run_id", "second_run_id"),
        ("base_run_id", "candidate_run_id"),
        ("baseline_run_id", "candidate_run_id"),
        ("active_run_id", "candidate_run_id"),
        ("run_id_a", "run_id_b"),
        ("a_run_id", "b_run_id"),
        ("model_a_run_id", "model_b_run_id"),
        ("version_a_run_id", "version_b_run_id"),
        ("run_id_1", "run_id_2"),
        ("run1_id", "run2_id"),
    )
    for left_key, right_key in direct_pairs:
        left = _payload_id(payload, (left_key,))
        right = _payload_id(payload, (right_key,))
        if left is not None and right is not None:
            return left, right

    for key in ("run_ids", "model_run_ids", "version_run_ids", "ids"):
        values = payload.get(key)
        if isinstance(values, (list, tuple)) and len(values) >= 2:
            return int(values[0]), int(values[1])

    # Nested version objects: {"baseline": {"run_id": 1}, ...}
    for a_key, b_key in (("baseline", "candidate"), ("base", "candidate"),
                         ("a", "b"), ("first", "second"), ("active", "candidate")):
        a_value, b_value = payload.get(a_key), payload.get(b_key)
        a = _payload_id(a_value, ("run_id", "id")) if isinstance(a_value, dict) else _payload_id(
            {"v": a_value}, ("v",))
        b = _payload_id(b_value, ("run_id", "id")) if isinstance(b_value, dict) else _payload_id(
            {"v": b_value}, ("v",))
        if a is not None and b is not None:
            return a, b
    raise ValueError("请提供两版模型对应的两个已完成运行编号。")


def _run_bundle(session: Session, run_id: int) -> tuple[Run, dict]:
    run = session.get(Run, int(run_id))
    if run is None:
        raise LookupError(f"找不到运行 {run_id}")
    if run.status != "completed" or not run.result:
        raise ValueError(f"运行 {run_id} 尚未完成，不能参与两版对照。")
    dataset = session.get(Dataset, run.dataset_id)
    bundle = extract_bundle({
        "result": run.result,
        "dataset_rows": dataset.rows if dataset else [],
    })
    return run, bundle


def _comparison_relations(session: Session, comp: ModelComparison,
                          run_dataset_ids: set[int]) -> list[MaterialRelation]:
    conditions = [MaterialRelation.comparison_id == comp.id]
    scope_ids = set(run_dataset_ids)
    if comp.dataset_id is not None:
        scope_ids.add(comp.dataset_id)
    if scope_ids:
        conditions.append((MaterialRelation.dataset_id.in_(sorted(scope_ids))) &
                          (MaterialRelation.comparison_id.is_(None)))
    conditions.append((MaterialRelation.dataset_id.is_(None)) &
                      (MaterialRelation.comparison_id.is_(None)))
    from sqlalchemy import or_
    statement = select(MaterialRelation).where(or_(*conditions)).order_by(MaterialRelation.id)
    return list(session.scalars(statement))


def compare_runs(session: Session, first_run_id: Any = None, second_run_id: Any = None,
                 *args: Any, actor_id: int | None = None, **kwargs: Any) -> dict:
    """Flexible service entry point for oracle/service-level call sites."""
    payload: dict[str, Any] = dict(kwargs)
    if isinstance(first_run_id, dict):
        payload.update(first_run_id)
        if second_run_id is not None and actor_id is None:
            actor_id = second_run_id
    elif first_run_id is not None:
        payload.setdefault("first_run_id", first_run_id)
        payload.setdefault("base_run_id", first_run_id)
        if second_run_id is not None:
            payload.setdefault("second_run_id", second_run_id)
            payload.setdefault("candidate_run_id", second_run_id)
    if args and actor_id is None and isinstance(args[0], int):
        actor_id = args[0]
    return create_comparison(session, payload, actor_id)


def create_comparison(session: Session, payload: Any, actor_id: int | None = None) -> dict:
    if isinstance(payload, (list, tuple)):
        payload = {"run_ids": list(payload)}
    elif not isinstance(payload, dict):
        payload = {}
    data = payload
    first_id, second_id = _extract_run_ids(data)
    first_run, _ = _run_bundle(session, first_id)
    second_run, _ = _run_bundle(session, second_id)
    dataset_id = _payload_id(data, ("dataset_id",)) or first_run.dataset_id
    now = utc_stamp()
    comp = ModelComparison(
        label=data.get("label") or f"运行 {first_id} 与 {second_id} 的素材安全对照",
        dataset_id=dataset_id,
        first_run_id=first_id, second_run_id=second_id,
        base_run_id=_payload_id(data, ("base_run_id", "baseline_run_id", "run_id_a")) or first_id,
        candidate_run_id=_payload_id(data, ("candidate_run_id", "run_id_b")) or second_id,
        run_ids=[first_id, second_id], pair_key=f"{first_id}:{second_id}",
        status="queued", comparable=True, stale=False, relation_revision=0,
        fence=0, settings={k: v for k, v in data.items() if k not in {
            "label", "dataset_id", *[x for pair in _PAIR_KEY_NAMES for x in pair]}},
        created_by=actor_id, created_at=now, updated_at=now,
    )
    session.add(comp)
    session.flush()
    record(session, "model_comparison.created", comp.id, actor_id)
    session.commit()
    return recompute_comparison(session, comp.id, actor_id=actor_id)


_PAIR_KEY_NAMES = (
    ("first_run_id", "second_run_id"), ("base_run_id", "candidate_run_id"),
    ("baseline_run_id", "candidate_run_id"), ("active_run_id", "candidate_run_id"),
    ("run_id_a", "run_id_b"), ("a_run_id", "b_run_id"),
    ("model_a_run_id", "model_b_run_id"), ("version_a_run_id", "version_b_run_id"),
    ("run_id_1", "run_id_2"), ("run1_id", "run2_id"),
)


def recompute_comparison(session: Session, comparison_id: int, *,
                         actor_id: int | None = None, max_attempts: int = 8) -> dict:
    lock = comparison_lock(comparison_id)
    with lock:
        last_error = None
        for _attempt in range(max_attempts):
            comp = session.scalar(
                select(ModelComparison)
                .where(ModelComparison.id == comparison_id)
                .with_for_update()
            )
            if comp is None:
                raise LookupError("找不到模型对照")
            run_ids = list(comp.run_ids or [])
            if len(run_ids) < 2:
                run_ids = [comp.first_run_id or comp.base_run_id,
                           comp.second_run_id or comp.candidate_run_id]
            run_ids = [int(value) for value in run_ids if value is not None]
            runs_bundles = [_run_bundle(session, run_id) for run_id in run_ids[:2]]
            dataset_ids = {run.dataset_id for run, _ in runs_bundles if run.dataset_id}

            relations = _comparison_relations(session, comp, dataset_ids)
            fingerprint0 = relation_fingerprint(relations)
            relation_payload = [_relation_domain_record(item) for item in relations]
            result = compare_material_versions(
                runs_bundles[0][1], runs_bundles[1][1], relation_payload)

            # Start/fence a recomputation generation.  Committing here makes the
            # running state visible and ends the read transaction before scoring.
            comp.status = RUNNING
            comp.fence = int(comp.fence or 0) + 1
            comp.error = None
            session.commit()
            token = comp.fence

            # Re-read after scoring.  A relation committed in another thread/process
            # changes the fingerprint and causes this generation to be discarded.
            session.expire_all()
            current = session.scalar(
                select(ModelComparison)
                .where(ModelComparison.id == comparison_id)
                .with_for_update()
            )
            current_relations = _comparison_relations(session, current, dataset_ids)
            fingerprint1 = relation_fingerprint(current_relations)
            if fingerprint0 != fingerprint1 or current.fence != token:
                last_error = "relation-changed"
                session.rollback()
                continue

            now = utc_stamp()
            old_result = current.result
            history = list(current.history or [])
            if old_result is not None:
                history.append({
                    "result": old_result,
                    "fingerprint": current.fingerprint,
                    "relation_revision": current.relation_revision,
                    "replaced_at": current.updated_at or now,
                })
            score = ComparisonScore(
                comparison_id=current.id,
                relation_revision=len(current_relations),
                fingerprint=fingerprint1,
                result=result,
                created_by=actor_id, created_at=now,
            )
            session.add(score)
            session.flush()
            current.current_score_id = score.id
            current.result = result
            current.history = history[-20:]
            current.status = result["status"]
            current.comparable = bool(result["comparable"])
            current.stale = False
            current.fingerprint = fingerprint1
            current.relation_revision = len(current_relations)
            current.updated_at = now
            current.error = None
            record(session, "model_comparison.completed", current.id, actor_id)
            session.commit()
            return comparison_info(current)

        comp = session.get(ModelComparison, comparison_id)
        if comp is not None:
            comp.status = STALE
            comp.stale = True
            comp.error = "素材关系在重算期间继续变化，已放弃旧评分并等待下一次重算。"
            session.commit()
        raise RuntimeError(last_error or "素材关系持续变化，暂时无法完成稳定对照。")


def mark_and_refresh_for_relations(session: Session, relation_ids: list[int]) -> None:
    """Hook used when relation rows are inserted by another service."""
    ids = set(relation_ids)
    for relation in session.scalars(select(MaterialRelation).where(MaterialRelation.id.in_(ids))):
        if relation.comparison_id:
            recompute_comparison(session, relation.comparison_id)


compare_model_versions = compare_runs
compare_two_runs = compare_runs


def comparison_info(comp: ModelComparison, *, include_history: bool = False) -> dict[str, Any]:
    result = comp.result or {}
    info = {
        "id": comp.id,
        "label": comp.label,
        "dataset_id": comp.dataset_id,
        "run_ids": comp.run_ids,
        "first_run_id": comp.first_run_id,
        "second_run_id": comp.second_run_id,
        "base_run_id": comp.base_run_id,
        "candidate_run_id": comp.candidate_run_id,
        "pair_key": comp.pair_key,
        "status": comp.status,
        "comparable": comp.comparable,
        "is_comparable": comp.comparable,
        "stale": comp.stale,
        "is_stale": comp.stale,
        "relation_revision": comp.relation_revision,
        "revision": comp.relation_revision,
        "graph_revision": comp.relation_revision,
        "fingerprint": comp.fingerprint,
        "error": comp.error,
        "created_by": comp.created_by,
        "created_at": comp.created_at,
        "updated_at": comp.updated_at,
        "current_score_id": comp.current_score_id,
        "result": comp.result,
    }
    if result:
        for key, value in result.items():
            if key in {"status"}:
                continue
            info.setdefault(key, value)
        info["scores"] = result.get("scores")
    if comp.history:
        info["original_result"] = comp.history[0].get("result")
        info["previous_results"] = [item.get("result") for item in comp.history]
    else:
        info["original_result"] = comp.result
        info["previous_results"] = []
    if include_history:
        info["history"] = comp.history or []
    return info


def get_comparison(session: Session, comparison_id: int) -> ModelComparison:
    comp = session.get(ModelComparison, comparison_id)
    if comp is None:
        raise LookupError("找不到模型对照")
    return comp


def list_comparisons(session: Session, dataset_id: int | None = None) -> list[dict]:
    statement = select(ModelComparison).order_by(ModelComparison.id.desc()).limit(100)
    if dataset_id is not None:
        statement = statement.where(ModelComparison.dataset_id == dataset_id)
    return [comparison_info(comp) for comp in session.scalars(statement)]

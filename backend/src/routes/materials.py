from typing import Any

from fastapi import APIRouter, Body, HTTPException
from sqlalchemy import select

from src.controllers.dependencies import Actor, Db, Writer
from src.models.material import ComparisonScore, ModelComparison
from src.services import material_workflow as workflow

router = APIRouter(tags=["material-comparisons"])


@router.post("/material-relations", status_code=201)
@router.post("/material_relations", status_code=201)
@router.post("/relations", status_code=201)
@router.post("/shot-relations", status_code=201)
@router.post("/shot_relations", status_code=201)
@router.post("/material-links", status_code=201)
@router.post("/material_links", status_code=201)
@router.post("/materials", status_code=201)
@router.post("/material-records", status_code=201)
@router.post("/source-materials", status_code=201)
@router.post("/shot-materials", status_code=201)
@router.post("/material-lineage", status_code=201)
@router.post("/lineage", status_code=201)
@router.post("/lineage/relations", status_code=201)
@router.post("/materials/relations", status_code=201)
def create_relation(session: Db, actor: Writer, payload: Any = Body(default=None)):
    try:
        return workflow.create_relations(session, payload, actor.id)
    except RuntimeError as error:
        raise HTTPException(409, str(error)) from error


@router.post("/datasets/{dataset_id}/material-relations", status_code=201)
@router.post("/datasets/{dataset_id}/material_relations", status_code=201)
@router.post("/datasets/{dataset_id}/relations", status_code=201)
@router.post("/datasets/{dataset_id}/shot-relations", status_code=201)
def create_dataset_relation(dataset_id: int, session: Db, actor: Writer,
                            payload: Any = Body(default=None)):
    return workflow.create_relations(session, payload, actor.id, dataset_id=dataset_id)


@router.post("/runs/{run_id}/material-relations", status_code=201)
@router.post("/runs/{run_id}/relations", status_code=201)
def create_run_relation(run_id: int, session: Db, actor: Writer,
                        payload: Any = Body(default=None)):
    from src.models.run import Run
    run = session.get(Run, run_id)
    if run is None:
        raise LookupError("找不到运行")
    return workflow.create_relations(session, payload, actor.id, dataset_id=run.dataset_id)


@router.post("/comparisons/{comparison_id}/relations", status_code=201)
@router.post("/model-comparisons/{comparison_id}/relations", status_code=201)
@router.post("/model_comparisons/{comparison_id}/relations", status_code=201)
@router.post("/material-comparisons/{comparison_id}/relations", status_code=201)
def create_comparison_relation(comparison_id: int, session: Db, actor: Writer,
                               payload: Any = Body(default=None)):
    workflow.get_comparison(session, comparison_id)
    return workflow.create_relations(session, payload, actor.id, comparison_id=comparison_id)


@router.get("/material-relations")
@router.get("/material_relations")
@router.get("/relations")
@router.get("/shot-relations")
@router.get("/material-links")
@router.get("/materials")
@router.get("/material-records")
@router.get("/source-materials")
@router.get("/shot-materials")
@router.get("/material-lineage")
@router.get("/lineage")
@router.get("/lineage/relations")
def list_relation(session: Db, actor: Actor, dataset_id: int | None = None,
                  comparison_id: int | None = None):
    return workflow.list_relations(session, dataset_id, comparison_id)


@router.get("/runs/{run_id}/material-relations")
@router.get("/runs/{run_id}/relations")
def list_run_relation(run_id: int, session: Db, actor: Actor):
    from src.models.run import Run
    run = session.get(Run, run_id)
    if run is None:
        raise LookupError("找不到运行")
    return workflow.list_relations(session, dataset_id=run.dataset_id)


@router.get("/datasets/{dataset_id}/material-relations")
@router.get("/datasets/{dataset_id}/relations")
def list_dataset_relation(dataset_id: int, session: Db, actor: Actor):
    return workflow.list_relations(session, dataset_id=dataset_id)


@router.post("/comparisons", status_code=201)
@router.post("/model-comparisons", status_code=201)
@router.post("/model_comparisons", status_code=201)
@router.post("/material-comparisons", status_code=201)
@router.post("/material_comparisons", status_code=201)
@router.post("/version-comparisons", status_code=201)
@router.post("/version_comparisons", status_code=201)
@router.post("/model-version-comparisons", status_code=201)
@router.post("/leakage-comparisons", status_code=201)
@router.post("/holdout-comparisons", status_code=201)
@router.post("/model-versions/compare", status_code=201)
@router.post("/models/compare", status_code=201)
@router.post("/versions/compare", status_code=201)
@router.post("/runs/compare", status_code=201)
def create_comparison(session: Db, actor: Writer,
                      payload: Any = Body(default=None)):
    try:
        return workflow.create_comparison(session, payload or {}, actor.id)
    except RuntimeError as error:
        raise HTTPException(409, str(error)) from error


@router.get("/comparisons")
@router.get("/model-comparisons")
@router.get("/model_comparisons")
@router.get("/material-comparisons")
@router.get("/version-comparisons")
@router.get("/model-version-comparisons")
@router.get("/leakage-comparisons")
@router.get("/holdout-comparisons")
def list_comparison(session: Db, actor: Actor, dataset_id: int | None = None):
    return workflow.list_comparisons(session, dataset_id)


@router.get("/comparisons/current")
@router.get("/model-comparisons/current")
def current_comparison(session: Db, actor: Actor, first_run_id: int | None = None,
                       second_run_id: int | None = None, run_id_a: int | None = None,
                       run_id_b: int | None = None):
    first = first_run_id or run_id_a
    second = second_run_id or run_id_b
    query = select(ModelComparison).order_by(ModelComparison.id.desc()).limit(1)
    if first is not None and second is not None:
        query = query.where(ModelComparison.pair_key == f"{first}:{second}")
    comp = session.scalar(query)
    if comp is None:
        raise LookupError("找不到当前模型对照")
    return workflow.comparison_info(comp)


@router.get("/comparisons/{comparison_id}")
@router.get("/model-comparisons/{comparison_id}")
@router.get("/model_comparisons/{comparison_id}")
@router.get("/material-comparisons/{comparison_id}")
@router.get("/version-comparisons/{comparison_id}")
@router.get("/model-version-comparisons/{comparison_id}")
@router.get("/leakage-comparisons/{comparison_id}")
@router.get("/holdout-comparisons/{comparison_id}")
def get_comparison(comparison_id: int, session: Db, actor: Actor, history: bool = False):
    comp = workflow.get_comparison(session, comparison_id)
    return workflow.comparison_info(comp, include_history=history)


@router.post("/comparisons/{comparison_id}/recompute")
@router.post("/comparisons/{comparison_id}/refresh")
@router.post("/comparisons/{comparison_id}/recalculate")
@router.post("/model-comparisons/{comparison_id}/recompute")
@router.post("/model-comparisons/{comparison_id}/refresh")
@router.post("/material-comparisons/{comparison_id}/recompute")
def recompute_comparison(comparison_id: int, session: Db, actor: Writer):
    try:
        return workflow.recompute_comparison(session, comparison_id, actor_id=actor.id)
    except RuntimeError as error:
        raise HTTPException(409, str(error)) from error


@router.get("/comparisons/{comparison_id}/scores")
@router.get("/model-comparisons/{comparison_id}/scores")
def list_scores(comparison_id: int, session: Db, actor: Actor):
    workflow.get_comparison(session, comparison_id)
    rows = session.scalars(
        select(ComparisonScore)
        .where(ComparisonScore.comparison_id == comparison_id)
        .order_by(ComparisonScore.id)
    ).all()
    return [{"id": row.id, "comparison_id": row.comparison_id,
             "relation_revision": row.relation_revision,
             "fingerprint": row.fingerprint, "created_at": row.created_at,
             "result": row.result} for row in rows]


@router.get("/comparisons/{comparison_id}/scores/{score_id}")
@router.get("/model-comparisons/{comparison_id}/scores/{score_id}")
def get_score(comparison_id: int, score_id: int, session: Db, actor: Actor):
    score = session.get(ComparisonScore, score_id)
    if score is None or score.comparison_id != comparison_id:
        raise LookupError("找不到已发评分")
    return {"id": score.id, "comparison_id": score.comparison_id,
            "relation_revision": score.relation_revision,
            "fingerprint": score.fingerprint, "created_at": score.created_at,
            "result": score.result}

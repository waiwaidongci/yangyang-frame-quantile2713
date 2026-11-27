from sqlalchemy import JSON, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class MaterialRelation(Base):
    """An undirected shot-shot edge or shot-material membership record."""

    __tablename__ = "material_relations"

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int | None] = mapped_column(ForeignKey("datasets.id"), nullable=True, index=True)
    comparison_id: Mapped[int | None] = mapped_column(ForeignKey("model_comparisons.id"), nullable=True, index=True)
    revision: Mapped[int] = mapped_column(Integer, default=0, index=True)

    left_shot_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    right_shot_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    shot_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    related_shot_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    material_id: Mapped[str | None] = mapped_column(String(96), nullable=True, index=True)

    payload: Mapped[dict | list | None] = mapped_column(JSON, nullable=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("accounts.id"), nullable=True)
    created_at: Mapped[str] = mapped_column(String(32))


class ModelComparison(Base):
    """Current material-safe comparison between two completed model runs."""

    __tablename__ = "model_comparisons"

    id: Mapped[int] = mapped_column(primary_key=True)
    label: Mapped[str | None] = mapped_column(String(140), nullable=True)
    dataset_id: Mapped[int | None] = mapped_column(ForeignKey("datasets.id"), nullable=True, index=True)
    base_run_id: Mapped[int | None] = mapped_column(ForeignKey("analysis_runs.id"), nullable=True, index=True)
    candidate_run_id: Mapped[int | None] = mapped_column(ForeignKey("analysis_runs.id"), nullable=True, index=True)
    first_run_id: Mapped[int | None] = mapped_column(ForeignKey("analysis_runs.id"), nullable=True, index=True)
    second_run_id: Mapped[int | None] = mapped_column(ForeignKey("analysis_runs.id"), nullable=True, index=True)
    run_ids: Mapped[list] = mapped_column(JSON, default=list)
    pair_key: Mapped[str] = mapped_column(String(160), index=True)

    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    comparable: Mapped[bool] = mapped_column(default=True)
    stale: Mapped[bool] = mapped_column(default=False, index=True)
    relation_revision: Mapped[int] = mapped_column(Integer, default=0)
    fence: Mapped[int] = mapped_column(Integer, default=0)
    fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)

    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    history: Mapped[list] = mapped_column(JSON, default=list)
    current_score_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    settings: Mapped[dict] = mapped_column(JSON, default=dict)

    created_by: Mapped[int | None] = mapped_column(ForeignKey("accounts.id"), nullable=True)
    created_at: Mapped[str] = mapped_column(String(32))
    updated_at: Mapped[str | None] = mapped_column(String(32), nullable=True)


class ComparisonScore(Base):
    """Immutable issued score receipt; late relations never overwrite rows."""

    __tablename__ = "comparison_scores"

    id: Mapped[int] = mapped_column(primary_key=True)
    comparison_id: Mapped[int] = mapped_column(ForeignKey("model_comparisons.id"), index=True)
    relation_revision: Mapped[int] = mapped_column(Integer, default=0, index=True)
    fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    result: Mapped[dict] = mapped_column(JSON)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("accounts.id"), nullable=True)
    created_at: Mapped[str] = mapped_column(String(32))

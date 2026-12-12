import os
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    URL,
    create_engine,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    sessionmaker,
)

# Resolve the NUHI project root independently of the current directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"

if not ENV_FILE.is_file() and not (os.getenv("NUHI_DATABASE_URL") or os.getenv("DATABASE_URL")):
    raise RuntimeError(f"NUHI environment file not found: {ENV_FILE}")

# Root .env supplies local defaults; process environment values take precedence.
if ENV_FILE.is_file():
    load_dotenv(ENV_FILE, override=False)

# NUHI_DATABASE_URL / DATABASE_URL overrides the Postgres default. This is
# used for local end-to-end validation against a throwaway SQLite file;
# production deployments keep the .env-driven PostgreSQL configuration.
_env_database_url = os.getenv("NUHI_DATABASE_URL") or os.getenv("DATABASE_URL")

required_variables = (
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_PORT",
)

missing_variables = [
    name for name in required_variables
    if not os.getenv(name)
]

if not _env_database_url and missing_variables:
    raise RuntimeError(
        "Missing database configuration: "
        + ", ".join(missing_variables)
    )

if _env_database_url:
    DATABASE_URL = _env_database_url
else:
    DATABASE_URL = URL.create(
        drivername="postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host="127.0.0.1",
        port=int(os.environ["POSTGRES_PORT"]),
        database=os.environ["POSTGRES_DB"],
    )

class Base(DeclarativeBase):
    pass


class PipelineRun(Base):
    __tablename__ = "pipeline_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pipeline_name: Mapped[str] = mapped_column(String(120), nullable=False)
    origin_date: Mapped[Any] = mapped_column(Date, nullable=False)
    forecast_date: Mapped[Any] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    city_count: Mapped[int] = mapped_column(Integer, nullable=False)
    total_units: Mapped[int] = mapped_column(Integer, nullable=False)
    model_metadata: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    forecasts: Mapped[list["CityForecast"]] = relationship(
        back_populates="pipeline_run",
        cascade="all, delete-orphan",
    )
    allocation: Mapped["AllocationDecision | None"] = relationship(
        back_populates="pipeline_run",
        cascade="all, delete-orphan",
        uselist=False,
    )


class CityForecast(Base):
    __tablename__ = "city_forecasts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pipeline_run_id: Mapped[int] = mapped_column(
        ForeignKey("pipeline_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    city_key: Mapped[str] = mapped_column(String(80), nullable=False)
    predicted_mean: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_max: Mapped[float] = mapped_column(Float, nullable=False)
    forecast_risk: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_threshold: Mapped[float | None] = mapped_column(Float, nullable=True)

    pipeline_run: Mapped["PipelineRun"] = relationship(
        back_populates="forecasts"
    )


class AllocationDecision(Base):
    __tablename__ = "allocation_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pipeline_run_id: Mapped[int] = mapped_column(
        ForeignKey("pipeline_runs.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    total_units: Mapped[int] = mapped_column(Integer, nullable=False)
    high_risk_city_count: Mapped[int] = mapped_column(Integer, nullable=False)
    unserved_high_risk_count: Mapped[int] = mapped_column(Integer, nullable=False)
    fairness_penalty: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    pipeline_run: Mapped["PipelineRun"] = relationship(
        back_populates="allocation"
    )
    city_allocations: Mapped[list["CityAllocation"]] = relationship(
        back_populates="decision",
        cascade="all, delete-orphan",
    )


class CityAllocation(Base):
    __tablename__ = "city_allocations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    allocation_decision_id: Mapped[int] = mapped_column(
        ForeignKey("allocation_decisions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    city_key: Mapped[str] = mapped_column(String(80), nullable=False)
    allocated_units: Mapped[int] = mapped_column(Integer, nullable=False)
    forecast_risk: Mapped[float] = mapped_column(Float, nullable=False)

    decision: Mapped["AllocationDecision"] = relationship(
        back_populates="city_allocations"
    )


class JevEvaluation(Base):
    __tablename__ = "jev_evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pipeline_run_id: Mapped[int] = mapped_column(
        ForeignKey("pipeline_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_id: Mapped[str] = mapped_column(String(80), nullable=False)
    api_version: Mapped[str] = mapped_column(String(20), nullable=False)
    evaluation_mode: Mapped[str] = mapped_column(String(30), nullable=False)
    request_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    response_timestamp: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    request_payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    structured_output: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    per_question_judgments: Mapped[dict | None] = mapped_column(
        JSON, nullable=True
    )
    verification_summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    api_status: Mapped[str] = mapped_column(String(40), nullable=False)
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    failure_details: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class ForecastVerification(Base):
    """Post-hoc observed-vs-forecast verification for a persisted pipeline run."""

    __tablename__ = "forecast_verifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pipeline_run_id: Mapped[int] = mapped_column(
        ForeignKey("pipeline_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    city_key: Mapped[str] = mapped_column(String(80), nullable=False)
    target_date: Mapped[Any] = mapped_column(Date, nullable=False)
    predicted_mean: Mapped[float] = mapped_column(Float, nullable=False)
    actual_mean: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_max: Mapped[float] = mapped_column(Float, nullable=False)
    actual_max: Mapped[float] = mapped_column(Float, nullable=False)
    error_mean: Mapped[float] = mapped_column(Float, nullable=False)  # predicted - actual
    error_max: Mapped[float] = mapped_column(Float, nullable=False)  # predicted - actual
    lgb_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    lgb_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    lstm_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    lstm_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    heatwave_prob: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(120), nullable=False, default="open-meteo-archive-era5")
    verified_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


if isinstance(DATABASE_URL, str) and DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
    )
else:
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


def initialize_database() -> None:
    Base.metadata.create_all(bind=engine)


def check_database() -> bool:
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return True


def save_pipeline_result(
    *,
    origin_date,
    forecast_date,
    forecasts: list[dict],
    allocation: dict,
    model_metadata: dict,
) -> int:
    allocation_rows = allocation["allocation"]
    total_units = int(allocation["total_units"])

    if len(forecasts) != 14 or len(allocation_rows) != 14:
        raise ValueError("Expected exactly 14 forecasts and 14 allocations.")

    forecast_cities = {item["city_key"] for item in forecasts}
    allocation_cities = {item["city_key"] for item in allocation_rows}

    if forecast_cities != allocation_cities:
        raise ValueError("Forecast and allocation city sets do not match.")

    if len(forecast_cities) != 14:
        raise ValueError("Duplicate or missing city records detected.")

    if sum(int(item["allocated_units"]) for item in allocation_rows) != total_units:
        raise ValueError("City allocation total does not match total_units.")

    if total_units != int(allocation["budget_units"]):
        raise ValueError("Allocation does not use the full monitoring budget.")

    allocation_by_city = {
        item["city_key"]: item for item in allocation_rows
    }

    with SessionLocal.begin() as session:
        run = PipelineRun(
            pipeline_name="historical_forecasting_and_rl_allocation",
            origin_date=origin_date,
            forecast_date=forecast_date,
            status="success",
            city_count=len(forecasts),
            total_units=total_units,
            model_metadata=model_metadata,
        )
        session.add(run)
        session.flush()

        for item in forecasts:
            city_allocation = allocation_by_city[item["city_key"]]

            session.add(
                CityForecast(
                    pipeline_run_id=run.id,
                    city_key=item["city_key"],
                    predicted_mean=float(item["predicted_mean"]),
                    predicted_max=float(item["predicted_max"]),
                    forecast_risk=float(city_allocation["forecast_risk"]),
                    risk_threshold=float(
                        city_allocation["training_p90_threshold"]
                    ),
                )
            )

        decision = AllocationDecision(
            pipeline_run_id=run.id,
            total_units=total_units,
            high_risk_city_count=int(allocation["high_risk_cities"]),
            unserved_high_risk_count=int(allocation["high_risk_unserved"]),
            fairness_penalty=float(allocation["fairness_penalty"]),
        )
        session.add(decision)
        session.flush()

        for item in allocation_rows:
            session.add(
                CityAllocation(
                    allocation_decision_id=decision.id,
                    city_key=item["city_key"],
                    allocated_units=int(item["allocated_units"]),
                    forecast_risk=float(item["forecast_risk"]),
                )
            )

        session.flush()
        run_id = run.id

    return run_id


def save_jev_evaluation(*, pipeline_run_id: int, evaluation: dict) -> int:
    def parse_timestamp(value):
        return datetime.fromisoformat(value) if value else None

    JevEvaluation.__table__.create(bind=engine, checkfirst=True)

    with SessionLocal.begin() as session:
        record = JevEvaluation(
            pipeline_run_id=pipeline_run_id,
            model_id=evaluation["model_id"],
            api_version=evaluation["api_version"],
            evaluation_mode=evaluation["evaluation_mode"],
            request_timestamp=parse_timestamp(evaluation["request_timestamp"]),
            response_timestamp=parse_timestamp(evaluation["response_timestamp"]),
            request_payload=evaluation["request_payload"],
            structured_output=evaluation["structured_output"],
            per_question_judgments=evaluation["per_question_judgments"],
            verification_summary=evaluation["verification_summary"],
            api_status=evaluation["api_status"],
            http_status=evaluation["http_status"],
            failure_details=evaluation["failure_details"],
        )
        session.add(record)
        session.flush()
        return record.id


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pipeline_run_id: Mapped[int] = mapped_column(
        ForeignKey("pipeline_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    mode: Mapped[str] = mapped_column(String(30), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    jev_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    llm_mode: Mapped[str] = mapped_column(String(30), nullable=False)
    model_used: Mapped[str | None] = mapped_column(String(120), nullable=True)
    narrative: Mapped[str | None] = mapped_column(Text, nullable=True)
    grounding_pass: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    numeric_faithfulness_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fallback_triggered: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ungrounded_numbers: Mapped[list | None] = mapped_column(JSON, nullable=True)
    what_if_scenario: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    what_if_result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    gate_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    audit_payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


def load_pipeline_run_bundle(pipeline_run_id: int) -> dict | None:
    with SessionLocal() as session:
        run = (
            session.query(PipelineRun)
            .filter(PipelineRun.id == pipeline_run_id)
            .first()
        )
        if run is None:
            return None

        forecasts = (
            session.query(CityForecast)
            .filter(CityForecast.pipeline_run_id == pipeline_run_id)
            .order_by(CityForecast.city_key)
            .all()
        )
        decision = (
            session.query(AllocationDecision)
            .filter(AllocationDecision.pipeline_run_id == pipeline_run_id)
            .first()
        )
        allocations = []
        if decision is not None:
            allocations = (
                session.query(CityAllocation)
                .filter(CityAllocation.allocation_decision_id == decision.id)
                .order_by(CityAllocation.city_key)
                .all()
            )
        latest_jev = (
            session.query(JevEvaluation)
            .filter(JevEvaluation.pipeline_run_id == pipeline_run_id)
            .order_by(JevEvaluation.id.desc())
            .first()
        )

        return {
            "pipeline_run_id": run.id,
            "origin_date": run.origin_date.isoformat(),
            "forecast_date": run.forecast_date.isoformat(),
            "city_count": run.city_count,
            "total_units": run.total_units,
            "forecasts": [
                {
                    "city_key": item.city_key,
                    "predicted_mean": item.predicted_mean,
                    "predicted_max": item.predicted_max,
                    "forecast_risk": item.forecast_risk,
                    "risk_threshold": item.risk_threshold,
                }
                for item in forecasts
            ],
            "allocation": (
                {
                    "total_units": decision.total_units,
                    "high_risk_city_count": decision.high_risk_city_count,
                    "unserved_high_risk_count": decision.unserved_high_risk_count,
                    "fairness_penalty": decision.fairness_penalty,
                    "city_allocations": [
                        {
                            "city_key": item.city_key,
                            "allocated_units": item.allocated_units,
                            "forecast_risk": item.forecast_risk,
                        }
                        for item in allocations
                    ],
                }
                if decision is not None
                else None
            ),
            "jev_evaluation": (
                {
                    "id": latest_jev.id,
                    "api_status": latest_jev.api_status,
                    "http_status": latest_jev.http_status,
                    "model_id": latest_jev.model_id,
                    "evaluation_mode": latest_jev.evaluation_mode,
                    "verification_summary": latest_jev.verification_summary,
                    "structured_output": latest_jev.structured_output,
                    "per_question_judgments": latest_jev.per_question_judgments,
                    "failure_details": latest_jev.failure_details,
                }
                if latest_jev is not None
                else None
            ),
        }


def save_agent_run(
    *,
    pipeline_run_id: int,
    result: dict,
    scenario: dict | None = None,
) -> int:
    AgentRun.__table__.create(bind=engine, checkfirst=True)

    with SessionLocal.begin() as session:
        record = AgentRun(
            pipeline_run_id=pipeline_run_id,
            mode=str(result.get("mode") or ("what_if" if scenario else "briefing")),
            status=str(result.get("status", "unknown")),
            jev_verified=bool(result.get("jev_verified", False)),
            llm_mode=str(result.get("llm_mode", "offline")),
            model_used=result.get("model_used"),
            narrative=result.get("narrative"),
            grounding_pass=bool(result.get("grounding_pass", False)),
            numeric_faithfulness_score=result.get("numeric_faithfulness_score"),
            retry_count=int(result.get("retry_count") or 0),
            fallback_triggered=bool(result.get("fallback_triggered", False)),
            ungrounded_numbers=result.get("ungrounded_numbers"),
            what_if_scenario=scenario,
            what_if_result=result.get("what_if_result"),
            gate_error=result.get("gate_error"),
            audit_payload=result,
        )
        session.add(record)
        session.flush()
        return record.id


def list_agent_runs(*, pipeline_run_id: int, limit: int = 20) -> list[dict]:
    AgentRun.__table__.create(bind=engine, checkfirst=True)

    with SessionLocal() as session:
        rows = (
            session.query(AgentRun)
            .filter(AgentRun.pipeline_run_id == pipeline_run_id)
            .order_by(AgentRun.created_at.desc(), AgentRun.id.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": row.id,
                "pipeline_run_id": row.pipeline_run_id,
                "mode": row.mode,
                "status": row.status,
                "jev_verified": row.jev_verified,
                "llm_mode": row.llm_mode,
                "model_used": row.model_used,
                "narrative": row.narrative,
                "grounding_pass": row.grounding_pass,
                "numeric_faithfulness_score": row.numeric_faithfulness_score,
                "retry_count": row.retry_count,
                "fallback_triggered": row.fallback_triggered,
                "ungrounded_numbers": row.ungrounded_numbers,
                "what_if_scenario": row.what_if_scenario,
                "what_if_result": row.what_if_result,
                "gate_error": row.gate_error,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ]

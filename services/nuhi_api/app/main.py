
from datetime import date, datetime, timedelta, timezone
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .model_service import forecast_service
from .feature_service import feature_service
from .allocation_service import allocation_service, EXPECTED_CITIES
from .jev_service import build_evaluation_state, build_questions, jev_service
from .database import (
    save_pipeline_result,
    SessionLocal,
    PipelineRun,
    CityForecast,
    AllocationDecision,
    CityAllocation,
    JevEvaluation,
    save_jev_evaluation,
)
from sqlalchemy import text
from fastapi import Query


from .live_forecast import router as live_forecast_router
from .verification_service import bias_summary, get_verification, verify_pipeline_run

app = FastAPI(
    title="Nigeria Urban Heat Intelligence API",
    description=(
        "Forecasting and reinforcement-learning allocation service "
        "for the NUHI research and urban heat monitoring platform."
    ),
    version="0.3.0",
)

# Demo deployment allows cross-origin calls (e.g. Vercel frontend -> Render
# backend). Restrict origins before any sensitive production use.
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast_date: date
    city_key: str
    features: dict[str, Any]


class HistoricalForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city_key: str = Field(
        description="City slug, e.g. lagos, ibadan, ile_ife."
    )
    origin_date: date = Field(
        description="Latest available daily observation date."
    )


class ForecastResponse(BaseModel):
    forecast_date: date
    city_key: str
    forecast_mean_temperature: float
    forecast_max_temperature: float
    units: str = "degrees Celsius"


class CityAllocationForecast(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city_key: str
    predicted_mean: float = Field(allow_inf_nan=False)
    predicted_max: float = Field(allow_inf_nan=False)


class AllocationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecasts: list[CityAllocationForecast] = Field(
        min_length=14,
        max_length=14,
        description="One next-day forecast for each of the 14 NUHI cities.",
    )
    previous_allocation: list[int] | None = Field(
        default=None,
        min_length=14,
        max_length=14,
        description=(
            "Previous day's allocation in EXPECTED_CITIES order. "
            "Omit for the first allocation in a sequence."
        ),
    )


@app.on_event("startup")
def load_services():
    forecast_service.load()
    feature_service.load()
    allocation_service.load()


@app.get("/")
def root():
    return {
        "service": "NUHI Forecasting and Allocation API",
        "version": "0.3.0",
        "docs": "/docs",
    }


@app.get("/health/live")
def health_live():
    return {"status": "alive"}


@app.get("/health/ready")
def health_ready():
    forecasting_ready = (
        forecast_service.ready and feature_service.ready
    )
    allocation_ready = allocation_service.model is not None

    if not forecasting_ready or not allocation_ready:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "forecasting_models": forecast_service.metadata(),
                "historical_data": feature_service.metadata(),
                "allocation_model_loaded": allocation_ready,
            },
        )

    return {
        "status": "ready",
        "forecasting_models": forecast_service.metadata(),
        "historical_data": feature_service.metadata(),
        "allocation": {
            "model": "ppo_heat_monitoring_fairness_aware.zip",
            "cities": 14,
            "observation_size": 70,
            "budget_units_per_day": 7,
        },
    }


@app.get("/api/v1/models")
def list_models():
    return {
        "models": forecast_service.metadata(),
        "ready": forecast_service.ready,
    }


@app.post("/api/v1/forecast", response_model=ForecastResponse)
def forecast(request: ForecastRequest):
    if not forecast_service.ready:
        raise HTTPException(
            status_code=503,
            detail="Forecasting models are not ready. Check /health/ready.",
        )

    features = dict(request.features)

    if (
        "city_key" in features
        and features["city_key"] != request.city_key
    ):
        raise HTTPException(
            status_code=422,
            detail="city_key in the request and feature vector do not match.",
        )

    features["city_key"] = request.city_key

    try:
        result = forecast_service.predict(features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Forecast inference failed: {exc}",
        ) from exc

    return ForecastResponse(
        forecast_date=request.forecast_date,
        city_key=request.city_key,
        forecast_mean_temperature=result["mean_temperature"],
        forecast_max_temperature=result["max_temperature"],
    )


@app.post(
    "/api/v1/forecast/historical",
    response_model=ForecastResponse,
)
def historical_forecast(request: HistoricalForecastRequest):
    if not forecast_service.ready:
        raise HTTPException(
            status_code=503,
            detail="Forecasting models are not ready.",
        )

    if not feature_service.ready:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "Historical feature dataset is not ready.",
                "details": feature_service.metadata(),
            },
        )

    target_date = request.origin_date + timedelta(days=1)

    try:
        mean_features = forecast_service.models[
            "mean_temperature"
        ].feature_name()

        max_features = forecast_service.models[
            "max_temperature"
        ].feature_name()

        if mean_features != max_features:
            raise RuntimeError(
                "Mean and maximum models have different feature schemas."
            )

        features = feature_service.build_features(
            city_key=request.city_key,
            origin_date=request.origin_date,
            expected_features=mean_features,
        )

        result = forecast_service.predict(features)

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Historical forecast failed: {exc}",
        ) from exc

    return ForecastResponse(
        forecast_date=target_date,
        city_key=request.city_key,
        forecast_mean_temperature=result["mean_temperature"],
        forecast_max_temperature=result["max_temperature"],
    )


@app.get("/api/v1/data/historical/status")
def historical_data_status():
    return feature_service.metadata()


class HistoricalPipelineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    origin_date: date = Field(
        description=(
            "Historical observation date used to forecast the following day."
        )
    )

    previous_allocation: list[int] | None = Field(
        default=None,
        min_length=14,
        max_length=14,
        description=(
            "Previous day's 14-city allocation in EXPECTED_CITIES order."
        ),
    )


@app.post("/api/v1/pipeline/historical/daily")
def historical_daily_pipeline(request: HistoricalPipelineRequest):
    """
    Execute the complete historical NUHI forecasting-to-allocation pipeline
    and persist its results in PostgreSQL.
    """

    if not forecast_service.ready or not feature_service.ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "Forecasting models or historical feature data "
                "are not ready."
            ),
        )

    if allocation_service.model is None:
        raise HTTPException(
            status_code=503,
            detail="PPO allocation model is not loaded.",
        )

    if request.previous_allocation is not None:
        if any(value < 0 for value in request.previous_allocation):
            raise HTTPException(
                status_code=422,
                detail="Previous allocation cannot contain negative values.",
            )

        if sum(request.previous_allocation) != 7:
            raise HTTPException(
                status_code=422,
                detail="Previous allocation must total exactly seven units.",
            )

    origin_date = request.origin_date
    target_date = origin_date + timedelta(days=1)

    try:
        mean_features = forecast_service.models[
            "mean_temperature"
        ].feature_name()

        max_features = forecast_service.models[
            "max_temperature"
        ].feature_name()

        if mean_features != max_features:
            raise RuntimeError(
                "Mean and maximum models have different feature schemas."
            )

        forecasts = []

        # Generate next-day forecasts for all 14 NUHI cities.
        for city in EXPECTED_CITIES:
            features = feature_service.build_features(
                city_key=city,
                origin_date=origin_date,
                expected_features=mean_features,
            )

            prediction = forecast_service.predict(features)

            forecasts.append({
                "city_key": city,
                "predicted_mean": float(
                    prediction["mean_temperature"]
                ),
                "predicted_max": float(
                    prediction["max_temperature"]
                ),
            })

        # Allocate the seven monitoring units using the trained PPO policy.
        allocation_result = allocation_service.optimize(
            forecasts=forecasts,
            previous=request.previous_allocation,
        )

        if allocation_result["total_units"] != 7:
            raise RuntimeError(
                "PPO allocation violated the seven-unit budget."
            )

        # Record the model configuration used for this pipeline run.
        model_metadata = {
            "forecasting_models": {
                "mean": "lightgbm_no_oni_mean",
                "maximum": "lightgbm_no_oni_max",
            },
            "allocation_model": "ppo_heat_monitoring_fairness_aware",
            "forecast_feature_count": len(mean_features),
            "allocation_observation_size": 70,
        }

        # Persist the forecasts and allocation decision in PostgreSQL.
        # The database function handles the transaction.
        database_run_id = save_pipeline_result(
            origin_date=origin_date,
            forecast_date=target_date,
            forecasts=forecasts,
            allocation=allocation_result,
            model_metadata=model_metadata,
        )

        jev_state = None
        jev_questions = {}
        try:
            jev_state = build_evaluation_state(
                forecast_date=target_date,
                allocation=allocation_result,
                previous_allocation=request.previous_allocation,
            )
            jev_questions = build_questions(jev_state)
            jev_evaluation = jev_service.evaluate(jev_state)
        except Exception:
            jev_evaluation = {
                "evaluation_mode": "shadow",
                "model_id": "jev-1.14.0",
                "api_version": "v1",
                "request_timestamp": datetime.now(timezone.utc).isoformat(),
                "response_timestamp": None,
                "request_payload": {
                    "model": "jev-1.14.0",
                    "state": jev_state,
                    "questions": jev_questions,
                },
                "structured_output": None,
                "per_question_judgments": None,
                "verification_summary": {
                    "ppo_allocation_unchanged": True,
                },
                "api_status": "evaluation_error",
                "http_status": None,
                "failure_details": (
                    "Jev evaluation failed before a structured response was "
                    "available."
                ),
            }

        try:
            jev_evaluation_id = save_jev_evaluation(
                pipeline_run_id=database_run_id,
                evaluation=jev_evaluation,
            )
            jev_evaluation_status = jev_evaluation["api_status"]
        except Exception:
            jev_evaluation_id = None
            jev_evaluation_status = "persistence_error"

        return {
            "status": "success",
            "pipeline": "historical_forecasting_and_rl_allocation",
            "origin_date": origin_date,
            "forecast_date": target_date,
            "forecasting_models": model_metadata["forecasting_models"],
            "allocation_model": model_metadata["allocation_model"],
            "cities_processed": len(forecasts),
            "forecasts": forecasts,
            "allocation": allocation_result,
            "database_run_id": database_run_id,
            "jev_evaluation": {
                "mode": "shadow",
                "status": jev_evaluation_status,
                "evaluation_id": jev_evaluation_id,
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Historical pipeline failed: {exc}",
        ) from exc


@app.get("/api/v1/allocation/health")
def allocation_health():
    loaded = allocation_service.model is not None

    return {
        "status": "ready" if loaded else "not_ready",
        "model": "ppo_heat_monitoring_fairness_aware.zip",
        "cities": EXPECTED_CITIES,
        "observation_size": 70,
        "budget_units_per_day": 7,
    }


@app.post("/api/v1/allocation/optimize")
def optimize_allocation(request: AllocationRequest):
    if allocation_service.model is None:
        raise HTTPException(
            status_code=503,
            detail="PPO allocation model is not loaded.",
        )

    forecasts = [
        item.model_dump()
        for item in request.forecasts
    ]

    try:
        result = allocation_service.optimize(
            forecasts=forecasts,
            previous=request.previous_allocation,
        )
        return result

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Allocation inference failed: {exc}",
        ) from exc

# === NUHI DATABASE RETRIEVAL ENDPOINTS ===

def validate_city_key(city_key: str) -> str:
    if city_key not in EXPECTED_CITIES:
        raise HTTPException(
            status_code=404,
            detail={
                "message": "Unknown city_key.",
                "provided": city_key,
                "supported_cities": EXPECTED_CITIES,
            },
        )
    return city_key


def serialize_datetime(value):
    return value.isoformat() if value is not None else None


@app.get("/api/v1/pipeline/runs")
def list_pipeline_runs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    with SessionLocal() as db:
        runs = (
            db.query(PipelineRun)
            .order_by(PipelineRun.created_at.desc(), PipelineRun.id.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )

        return {
            "count": len(runs),
            "limit": limit,
            "offset": offset,
            "runs": [
                {
                    "id": run.id,
                    "pipeline_name": run.pipeline_name,
                    "origin_date": run.origin_date.isoformat(),
                    "forecast_date": run.forecast_date.isoformat(),
                    "status": run.status,
                    "city_count": run.city_count,
                    "total_units": run.total_units,
                    "model_metadata": run.model_metadata,
                    "created_at": serialize_datetime(run.created_at),
                }
                for run in runs
            ],
        }


@app.get("/api/v1/pipeline/runs/{run_id}")
def get_pipeline_run(run_id: int):
    with SessionLocal() as db:
        run = db.query(PipelineRun).filter(PipelineRun.id == run_id).first()

        if run is None:
            raise HTTPException(
                status_code=404,
                detail=f"Pipeline run {run_id} was not found.",
            )

        forecasts = (
            db.query(CityForecast)
            .filter(CityForecast.pipeline_run_id == run_id)
            .order_by(CityForecast.city_key)
            .all()
        )

        decision = (
            db.query(AllocationDecision)
            .filter(AllocationDecision.pipeline_run_id == run_id)
            .first()
        )

        allocations = []
        if decision is not None:
            allocations = (
                db.query(CityAllocation)
                .filter(
                    CityAllocation.allocation_decision_id == decision.id
                )
                .order_by(CityAllocation.city_key)
                .all()
            )

        jev_evaluations = (
            db.query(JevEvaluation)
            .filter(JevEvaluation.pipeline_run_id == run_id)
            .order_by(JevEvaluation.id)
            .all()
        )

        return {
            "run": {
                "id": run.id,
                "pipeline_name": run.pipeline_name,
                "origin_date": run.origin_date.isoformat(),
                "forecast_date": run.forecast_date.isoformat(),
                "status": run.status,
                "city_count": run.city_count,
                "total_units": run.total_units,
                "model_metadata": run.model_metadata,
                "created_at": serialize_datetime(run.created_at),
            },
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
            "allocation_decision": (
                {
                    "id": decision.id,
                    "total_units": decision.total_units,
                    "high_risk_city_count": decision.high_risk_city_count,
                    "unserved_high_risk_count": decision.unserved_high_risk_count,
                    "fairness_penalty": decision.fairness_penalty,
                    "created_at": serialize_datetime(decision.created_at),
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
            "jev_evaluations": [
                {
                    "id": item.id,
                    "mode": item.evaluation_mode,
                    "model_id": item.model_id,
                    "api_version": item.api_version,
                    "request_timestamp": serialize_datetime(
                        item.request_timestamp
                    ),
                    "response_timestamp": serialize_datetime(
                        item.response_timestamp
                    ),
                    "request_payload": item.request_payload,
                    "structured_output": item.structured_output,
                    "per_question_judgments": item.per_question_judgments,
                    "verification_summary": item.verification_summary,
                    "api_status": item.api_status,
                    "http_status": item.http_status,
                    "failure_details": item.failure_details,
                }
                for item in jev_evaluations
            ],
        }


@app.get("/api/v1/forecasts/history/{city_key}")
def get_city_forecast_history(
    city_key: str,
    limit: int = Query(default=30, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    validate_city_key(city_key)

    with SessionLocal() as db:
        rows = (
            db.query(CityForecast, PipelineRun)
            .join(
                PipelineRun,
                CityForecast.pipeline_run_id == PipelineRun.id,
            )
            .filter(CityForecast.city_key == city_key)
            .order_by(
                PipelineRun.forecast_date.desc(),
                PipelineRun.id.desc(),
            )
            .offset(offset)
            .limit(limit)
            .all()
        )

        return {
            "city_key": city_key,
            "count": len(rows),
            "limit": limit,
            "offset": offset,
            "history": [
                {
                    "pipeline_run_id": run.id,
                    "origin_date": run.origin_date.isoformat(),
                    "forecast_date": run.forecast_date.isoformat(),
                    "predicted_mean": forecast.predicted_mean,
                    "predicted_max": forecast.predicted_max,
                    "forecast_risk": forecast.forecast_risk,
                    "risk_threshold": forecast.risk_threshold,
                    "created_at": serialize_datetime(run.created_at),
                }
                for forecast, run in rows
            ],
        }


@app.get("/api/v1/allocation/history/{city_key}")
def get_city_allocation_history(
    city_key: str,
    limit: int = Query(default=30, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    validate_city_key(city_key)

    with SessionLocal() as db:
        rows = (
            db.query(CityAllocation, AllocationDecision, PipelineRun)
            .join(
                AllocationDecision,
                CityAllocation.allocation_decision_id == AllocationDecision.id,
            )
            .join(
                PipelineRun,
                AllocationDecision.pipeline_run_id == PipelineRun.id,
            )
            .filter(CityAllocation.city_key == city_key)
            .order_by(
                PipelineRun.forecast_date.desc(),
                PipelineRun.id.desc(),
            )
            .offset(offset)
            .limit(limit)
            .all()
        )

        return {
            "city_key": city_key,
            "count": len(rows),
            "limit": limit,
            "offset": offset,
            "history": [
                {
                    "pipeline_run_id": run.id,
                    "origin_date": run.origin_date.isoformat(),
                    "forecast_date": run.forecast_date.isoformat(),
                    "total_units": decision.total_units,
                    "allocated_units": allocation.allocated_units,
                    "forecast_risk": allocation.forecast_risk,
                    "high_risk_city_count": decision.high_risk_city_count,
                    "unserved_high_risk_count": decision.unserved_high_risk_count,
                    "fairness_penalty": decision.fairness_penalty,
                    "created_at": serialize_datetime(run.created_at),
                }
                for allocation, decision, run in rows
            ],
        }


@app.get("/api/v1/database/health")
def database_health():
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))

        return {
            "status": "connected",
            "database_ready": True,
        }

    except Exception:
        return {
            "status": "disconnected",
            "database_ready": False,
        }


# === NUHI FORECAST VERIFICATION ENDPOINTS ===

@app.post("/api/v1/verification/{pipeline_run_id}")
def verify_run(pipeline_run_id: int):
    """Fetch observed ERA5 actuals for a persisted run's target date and store errors."""
    try:
        with SessionLocal() as db:
            return verify_pipeline_run(db, pipeline_run_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=f"Forecast verification failed: {exc}") from exc


@app.get("/api/v1/verification/{pipeline_run_id}")
def get_run_verification(pipeline_run_id: int):
    try:
        with SessionLocal() as db:
            return get_verification(db, pipeline_run_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/verification/bias/summary")
def verification_bias_summary():
    with SessionLocal() as db:
        return bias_summary(db)


# === NUHI GOVERNED AGENT ENDPOINTS ===
import os
from typing import Literal
from .agent_service import AgentRunRequest, AgentService, WhatIfScenario
from .database import (
    load_pipeline_run_bundle,
    save_agent_run,
    list_agent_runs,
)


def _deterministic_budget_allocator(
    forecasts: list[dict],
    total_units: int,
) -> dict:
    budget = max(0, int(total_units))
    scored = []
    for item in forecasts:
        pred_max = float(item["predicted_max"])
        threshold = item.get("risk_threshold")
        base_risk = float(item.get("forecast_risk") or 0.0)
        if threshold is not None:
            excess = pred_max - float(threshold)
            risk = max(0.0, min(1.0, 0.5 + excess / 10.0)) if excess >= 0 else max(0.0, min(0.49, base_risk))
            is_high = pred_max >= float(threshold)
        else:
            risk = base_risk
            is_high = risk >= 0.5
        scored.append((item["city_key"], round(risk, 4), is_high, pred_max))

    scored.sort(key=lambda row: (-int(row[2]), -row[1], -row[3], row[0]))
    alloc = {row[0]: 0 for row in scored}

    remaining = budget
    # Pass 1: prioritize 1 unit to each high-risk city for fairness
    for city_key, _, is_high, _ in scored:
        if remaining <= 0 or not is_high:
            break
        alloc[city_key] += 1
        remaining -= 1

    # Pass 2: distribute remaining units round-robin by highest risk
    idx = 0
    while remaining > 0 and scored:
        city_key = scored[idx % len(scored)][0]
        alloc[city_key] += 1
        remaining -= 1
        idx += 1

    high_risk_count = sum(1 for _, _, is_high, _ in scored if is_high)
    unserved_high_risk = sum(
        1 for city_key, _, is_high, _ in scored if is_high and alloc[city_key] == 0
    )

    return {
        "total_units": budget,
        "high_risk_city_count": high_risk_count,
        "unserved_high_risk_count": unserved_high_risk,
        "fairness_penalty": float(unserved_high_risk),
        "optimizer_used": "deterministic_budget_reallocator",
        "city_allocations": [
            {
                "city_key": city_key,
                "allocated_units": alloc[city_key],
                "forecast_risk": risk,
            }
            for city_key, risk, _, _ in sorted(scored, key=lambda r: r[0])
        ],
    }


def _run_what_if_optimizer(
    forecasts: list[dict],
    total_units: int | None,
) -> dict:
    budget = 7 if total_units is None else int(total_units)
    city_set = {item["city_key"] for item in forecasts}

    if (
        budget == 7
        and allocation_service.model is not None
        and len(forecasts) == 14
        and city_set == set(EXPECTED_CITIES)
    ):
        ppo_inputs = [
            {
                "city_key": item["city_key"],
                "predicted_mean": float(item["predicted_mean"]),
                "predicted_max": float(item["predicted_max"]),
            }
            for item in forecasts
        ]
        res = allocation_service.optimize(forecasts=ppo_inputs, previous=None)
        return {
            "total_units": int(res["total_units"]),
            "high_risk_city_count": int(res["high_risk_cities"]),
            "unserved_high_risk_count": int(res["high_risk_unserved"]),
            "fairness_penalty": float(res["fairness_penalty"]),
            "optimizer_used": "ppo_heat_monitoring_fairness_aware",
            "city_allocations": [
                {
                    "city_key": row["city_key"],
                    "allocated_units": int(row["allocated_units"]),
                    "forecast_risk": float(row["forecast_risk"]),
                }
                for row in res["allocation"]
            ],
        }

    return _deterministic_budget_allocator(forecasts, budget)


agent_service = AgentService(
    run_loader=load_pipeline_run_bundle,
    what_if_optimizer=_run_what_if_optimizer,
)


def _resolve_llm_mode(requested: str) -> str:
    if requested == "auto":
        return "groq" if os.getenv("GROQ_API_KEY") else "offline"
    return requested


class AgentBriefingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: int = Field(ge=1)
    llm_mode: Literal["auto", "offline", "groq"] = "auto"
    max_retries: int = Field(default=2, ge=0, le=3)
    persist: bool = True


class AgentWhatIfRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: int = Field(ge=1)
    total_units: int | None = Field(default=None, ge=0, le=50)
    city_temp_deltas: dict[str, float] = Field(default_factory=dict)
    llm_mode: Literal["auto", "offline", "groq"] = "auto"
    max_retries: int = Field(default=2, ge=0, le=3)
    persist: bool = True


@app.post("/api/v1/agent/briefing")
def run_agent_briefing(request: AgentBriefingRequest):
    if agent_service.run_loader(request.pipeline_run_id) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Pipeline run {request.pipeline_run_id} was not found.",
        )

    result = agent_service.run(
        AgentRunRequest(
            pipeline_run_id=request.pipeline_run_id,
            mode="briefing",
            llm_mode=_resolve_llm_mode(request.llm_mode),
            max_retries=request.max_retries,
        )
    )

    agent_run_id = None
    persistence_status = "skipped"
    if request.persist:
        try:
            agent_run_id = save_agent_run(
                pipeline_run_id=request.pipeline_run_id,
                result=result,
                scenario=None,
            )
            persistence_status = "saved"
        except Exception:
            persistence_status = "persistence_error"

    return {
        **result,
        "agent_run_id": agent_run_id,
        "persistence_status": persistence_status,
    }


@app.post("/api/v1/agent/what-if")
def run_agent_what_if(request: AgentWhatIfRequest):
    if agent_service.run_loader(request.pipeline_run_id) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Pipeline run {request.pipeline_run_id} was not found.",
        )

    scenario = WhatIfScenario(
        total_units=request.total_units,
        city_temp_deltas=request.city_temp_deltas,
    )
    result = agent_service.run(
        AgentRunRequest(
            pipeline_run_id=request.pipeline_run_id,
            mode="what_if",
            scenario=scenario,
            llm_mode=_resolve_llm_mode(request.llm_mode),
            max_retries=request.max_retries,
        )
    )

    scenario_dict = {
        "total_units": request.total_units,
        "city_temp_deltas": request.city_temp_deltas,
    }
    agent_run_id = None
    persistence_status = "skipped"
    if request.persist:
        try:
            agent_run_id = save_agent_run(
                pipeline_run_id=request.pipeline_run_id,
                result=result,
                scenario=scenario_dict,
            )
            persistence_status = "saved"
        except Exception:
            persistence_status = "persistence_error"

    return {
        **result,
        "agent_run_id": agent_run_id,
        "persistence_status": persistence_status,
    }


@app.get("/api/v1/agent/runs/{pipeline_run_id}")
def get_agent_runs(
    pipeline_run_id: int,
    limit: int = Query(default=20, ge=1, le=100),
):
    runs = list_agent_runs(pipeline_run_id=pipeline_run_id, limit=limit)
    return {
        "pipeline_run_id": pipeline_run_id,
        "count": len(runs),
        "runs": runs,
    }


# --- Paper 2 Governed Agent Dashboard ---
from pathlib import Path as _DashboardPath
from fastapi.staticfiles import StaticFiles as _StaticFiles
_static_dir = _DashboardPath(__file__).resolve().parent / 'static'
if _static_dir.exists():
    app.mount('/dashboard', _StaticFiles(directory=str(_static_dir), html=True), name='dashboard')

app.include_router(live_forecast_router)
